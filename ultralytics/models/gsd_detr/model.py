"""GSD-DETR, equations 1–16. All box predictions are normalized cx, cy, w, h."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter


@dataclass
class Config:
    classes: int
    dim: int = 256
    heads: int = 8
    ffn: int = 2432
    encoders: int = 6
    decoders: int = 6
    queries: int = 100
    cutoff: float = 0.125
    mg_sae: bool = True
    frequency: bool = True
    geometry: bool = True
    geometry_layout: str = "figure3"
    token_stride: int = 1


def sobel(x):
    # Treat channels as independent images. Replication avoids false edges on the frame.
    b, c, h, w = x.shape
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernels = torch.stack((k, k.T))[:, None]
    padded = F.pad(x.reshape(b * c, 1, h, w), (1,) * 4, mode="replicate")
    return F.conv2d(padded, kernels).reshape(b, c, 2, h, w).unbind(2)


def position(h, w, dim, device):
    freq = 10000 ** (-torch.arange(dim // 4, device=device).float() * 4 / dim)
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    phase = torch.stack(((y + 0.5) / h, (x + 0.5) / w), -1).reshape(-1, 2, 1) * (2 * math.pi * freq)
    return torch.cat((phase.sin(), phase.cos()), -1).flatten(1)


def normalize(x):
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    return (x - lo) / (hi - lo).clamp_min(1e-6)


def feedforward(cfg):
    return nn.Sequential(nn.Linear(cfg.dim, cfg.ffn), nn.ReLU(), nn.Dropout(0.1), nn.Linear(cfg.ffn, cfg.dim))


class MGSAE(nn.Module):
    """Multiscale token self-attention with an image- and feature-conditioned FFN gate."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ffn = feedforward(cfg)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.gate = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid()) if cfg.mg_sae else None
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edges):
        # Keep SDPA available in eval too, without requesting the 8400 x 8400 attention matrix.
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v)
        attn = self.out(attended.transpose(1, 2).reshape(b, n, d))
        res = self.norm1(x + self.dropout(attn))
        ffn = self.norm2(res + self.dropout(self.ffn(res)))
        if self.gate is None:
            return ffn, None
        # Fig. 2 takes token energy from T_ffn, after the second Add & Norm.
        energy = normalize(ffn.float().relu().square().mean(-1))
        gate = self.gate(torch.stack((energy, edges), -1).to(x.dtype))
        return res + gate * (ffn - res), gate.squeeze(-1)


def highpass(x, cutoff):
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)
    mask = fy.square() + fx.square() >= cutoff**2
    return torch.fft.irfft2(torch.fft.rfft2(x) * mask, s=(h, w))


class FGADual(nn.Module):
    """Enhance decoder keys and values with per-scale frequency and geometry features."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.cutoff = cfg.cutoff
        self.base = nn.Linear(d, 2 * d)
        self.freq_kv = nn.Linear(d, 2 * d) if cfg.frequency else None
        self.geo_kv = nn.Linear(d, 2 * d) if cfg.geometry else None
        if cfg.frequency:
            self.alpha = nn.Parameter(torch.tensor(0.1))
        if cfg.geometry:
            # Fig. 3 specifies d -> 2d -> d. Project each cue separately so the concatenation
            # in Eq. (14) has width d. The paper leaves this alignment unspecified.
            if cfg.geometry_layout == "figure3":
                self.magnitude_proj = nn.Linear(d, d // 2)
                self.orientation_proj = nn.Linear(d, d // 2)
            elif cfg.geometry_layout != "concat":
                raise ValueError("geometry_layout must be 'figure3' or 'concat'")
            width = d if cfg.geometry_layout == "figure3" else 2 * d
            self.geometry = nn.Sequential(nn.Linear(width, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, shapes):
        kv = self.base(x)
        if self.freq_kv is None and self.geo_kv is None:
            return kv.chunk(2, dim=-1)
        freq, geo = [], []
        # Spatial operators must never cross a pyramid-level boundary. FFT and atan2 use FP32.
        with torch.autocast(x.device.type, enabled=False):
            for t, (h, w) in zip(x.split([h * w for h, w in shapes], dim=1), shapes):
                grid = t.transpose(1, 2).reshape(len(x), -1, h, w).float()
                if self.freq_kv is not None:
                    freq.append(highpass(grid, self.cutoff).flatten(2).transpose(1, 2))
                if self.geo_kv is None:
                    continue
                gx, gy = sobel(grid)
                power = gx.square() + gy.square()
                # At an undefined orientation use zero and suppress its singular gradient.
                flat = power < 1e-6
                angle = torch.atan2(gy.masked_fill(flat, 0), gx.masked_fill(flat, 1))
                geo.append(torch.cat(((power + 1e-8).sqrt(), angle), 1).flatten(2).transpose(1, 2))
        if freq:
            kv = kv + self.alpha * self.freq_kv(torch.cat(freq, 1).to(x.dtype))
        if geo:
            cues = torch.cat(geo, 1).to(x.dtype)
            if hasattr(self, "magnitude_proj"):  # Old checkpoints concatenate both full-width cues.
                magnitude, orientation = cues.chunk(2, -1)
                cues = torch.cat((self.magnitude_proj(magnitude), self.orientation_proj(orientation)), -1)
            kv = kv + self.beta * self.geo_kv(self.geometry(cues))
        return kv.chunk(2, dim=-1)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.self_attn = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.ffn = feedforward(cfg)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d) for _ in range(3))
        self.drop = nn.Dropout(0.1)

    def forward(self, x, query, key, value, teacher):
        q = x + query
        x = self.norm1(x + self.drop(self.self_attn(q, q, x, need_weights=False)[0]))
        out, attention = self.cross_attn(x + query, key, value, need_weights=teacher)
        x = self.norm2(x + self.drop(out))
        return self.norm3(x + self.drop(self.ffn(x))), attention


class GSDDETRNet(nn.Module):
    """RGB input in [0, 1]. Return all supervised layers and distillation loss, or final logits and boxes in eval."""

    def __init__(self, cfg: Config, backbone_weights=None, checkpoint_encoder=False):
        super().__init__()
        d = cfg.dim
        if min(cfg.encoders, cfg.decoders, cfg.classes, cfg.queries, cfg.ffn, cfg.heads, d) < 1 or d % 4 or d % cfg.heads:
            raise ValueError("Invalid layer count, class count, query count or embedding dimension")
        if not 0 < cfg.cutoff <= 0.5:
            raise ValueError("Expected a high-pass cutoff in (0, 0.5] cycles/pixel")
        if type(cfg.token_stride) is not int or cfg.token_stride < 1:
            raise ValueError("token_stride must be a positive integer")
        self.token_stride = cfg.token_stride
        backbone = resnet50(weights=None)
        if backbone_weights is not None:
            backbone.load_state_dict(torch.load(backbone_weights, map_location="cpu", weights_only=True))
        self.backbone = IntermediateLayerGetter(backbone, {"layer2": "3", "layer3": "4", "layer4": "5"})
        self.proj = nn.ModuleList(nn.Conv2d(c, d, 1) for c in (512, 1024, 2048))
        self.token_proj = nn.Linear(d, d)
        self.levels = nn.Parameter(torch.randn(3, d) * 0.02)
        self.encoder = nn.ModuleList(MGSAE(cfg) for _ in range(cfg.encoders))
        self.dual = FGADual(cfg)
        self.query = nn.Embedding(cfg.queries, d)
        self.decoder = nn.ModuleList(Decoder(cfg) for _ in range(cfg.decoders))
        self.classes = nn.Linear(d, cfg.classes + 1)
        self.boxes = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))
        self.checkpoint_encoder = checkpoint_encoder
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, images):
        features = self.backbone((images - self.mean) / self.std)
        edges = None
        if self.encoder[0].gate is not None:
            with torch.autocast(images.device.type, enabled=False):
                gx, gy = sobel(images.float().mean(1, keepdim=True))
                edges = (gx.square() + gy.square()).sqrt()
        tokens, positions, shapes, gradients = [], [], [], []
        for level, (proj, feat) in enumerate(zip(self.proj, features.values())):
            grid = proj(feat)
            stride = getattr(self, "token_stride", 1)
            if stride > 1:
                # Optional cost-controlled experiment. Keep the Sobel grid aligned on odd sizes.
                size = tuple((s + stride - 1) // stride for s in grid.shape[-2:])
                grid = F.adaptive_avg_pool2d(grid, size)
            t = grid.flatten(2).transpose(1, 2)
            h, w = grid.shape[-2:]
            shapes.append((h, w))
            pe = position(h, w, t.size(-1), t.device) + self.levels[level]
            tokens.append(t)
            positions.append(pe)
            if edges is not None:
                gradients.append(F.adaptive_max_pool2d(edges, (h, w)).flatten(1))
        x = torch.cat(tokens, 1)
        # Eq. (2): project the concatenated sequence, then add positional encoding.
        if hasattr(self, "token_proj"):  # Older full-model checkpoints lack the shared projection.
            x = self.token_proj(x)
        x = x + torch.cat(positions, 0).to(x.dtype)
        if gradients:
            edges = normalize(torch.cat(gradients, 1))
        gates = []
        for layer in self.encoder:
            if self.training and self.checkpoint_encoder:
                x, gate = checkpoint(layer, x, edges, use_reentrant=False)
            else:
                x, gate = layer(x, edges)
            if self.training and gate is not None:
                gates.append(gate)
        key, value = self.dual(x, shapes)
        query = self.query.weight.unsqueeze(0).expand(len(images), -1, -1)
        x = torch.zeros_like(query)
        predictions = []
        for i, layer in enumerate(self.decoder):
            last = i == len(self.decoder) - 1
            x, attention = layer(x, query, key, value, last and bool(gates))
            if self.training or last:
                predictions.append((self.classes(x).float(), self.boxes(x).float().sigmoid()))
        if not self.training:
            return predictions[-1]
        if not gates:
            return predictions, x.new_zeros((), dtype=torch.float32)
        teacher = normalize(attention.detach().float().mean(1))
        saliency = torch.stack([F.mse_loss(g.float(), teacher) for g in gates]).mean()
        return predictions, saliency
