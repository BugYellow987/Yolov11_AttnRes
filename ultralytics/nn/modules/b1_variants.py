# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Independent architectural extensions of the four-input B1 segmentation model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import CSAR, AttentionResiduals, FSNetShuffle, Proto26
from .conv import Conv
from .head import Segment26

__all__ = ("Segment26Guided", "FlowCSAR", "StripFSNetShuffle", "WaveletFSNetShuffle", "GatherAttentionResiduals")


class GuidedProto26(Proto26):
    """Use native P2 queries to reassemble local P3 features into a residual for the mask bases."""

    def __init__(self, ch, c_, c2, nc):
        super().__init__(ch, c_, c2, nc)
        dim = min(32, max(8, c_ // 8))
        self.query = Conv(ch[1], dim, 1, act=False)
        self.key = Conv(ch[0], dim, 1, act=False)
        self.value = Conv(ch[0], dim, 1)
        self.to_masks = Conv(dim, c2, 1, act=False)
        self.gain = nn.Parameter(torch.full((1, c2, 1, 1), 0.1))

    @staticmethod
    def _neighbors(x):
        """Return nine neighbors per P3 cell, sharing them among the four associated P2 queries."""
        b, c, h, w = x.shape
        patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3)
        return patches.reshape(b, c, 9, h * w).permute(0, 3, 1, 2)

    def forward(self, x, return_semantic=True):
        """Preserve the original decoder, including its optional dense outputs."""
        b, _, h, w = x[0].shape
        if x[1].shape[-2:] != (2 * h, 2 * w):
            raise ValueError("GuidedProto26 requires native P2 at twice the P3 resolution.")
        original = super().forward(x, return_semantic)
        masks = original[0] if isinstance(original, tuple) else original
        # Pack subpixels in pixel_shuffle order. The attention matrix is [B, HW, 4, 9].
        q = F.pixel_unshuffle(self.query(x[1]), 2).reshape(b, -1, 4, h * w).transpose(1, 3)
        k = self._neighbors(self.key(x[0]))
        v = self._neighbors(self.value(x[0]))
        weights = ((q @ k) * k.shape[2] ** -0.5).float().softmax(-1).to(v.dtype)
        detail = (weights @ v.transpose(-1, -2)).transpose(1, 3).reshape(b, -1, h, w)
        delta = self.to_masks(F.pixel_shuffle(detail, 2))
        masks = masks + self.gain.to(delta.dtype) * delta
        return (masks, original[1]) if isinstance(original, tuple) else masks


class Segment26Guided(Segment26):
    """SAPA-inspired local reassembly for B1, with unchanged detection and mask coefficients."""

    def __init__(self, nc=80, nm=32, npr=256, reg_max=16, end2end=False, ch=()):
        if len(ch) != 4:
            raise ValueError("Segment26Guided expects P3, P2, P4, P5 in that order.")
        super().__init__(nc, nm, npr, reg_max, end2end, ch)
        self.proto = GuidedProto26(ch, self.npr, self.nm, nc)


class FlowCSAR(CSAR):
    """Align coarser sources to the query before applying the original scale attention."""

    def __init__(self, ch, c2, num_heads=4, target=0, attn_ratio=0.5, shortcut=True):
        super().__init__(ch, c2, num_heads, target, attn_ratio, shortcut)
        if self.target == len(ch) - 1:
            raise ValueError("FlowCSAR needs at least one coarser source after the target.")
        dim = min(32, max(8, c2 // 8))
        self.reference = Conv(ch[self.target], dim, 1)
        self.sources = nn.ModuleList(Conv(c, dim, 1) for c in ch[self.target + 1 :])
        self.flows = nn.ModuleList(nn.Conv2d(2 * dim, 2, 3, padding=1) for _ in self.sources)
        for flow in self.flows:
            nn.init.zeros_(flow.weight)
            nn.init.zeros_(flow.bias)

    def forward(self, x):
        """Predict a bounded displacement in source pixels for each coarse-to-fine pair."""
        aligned = list(x)
        ref = self.reference(x[self.target])
        h, w = ref.shape[-2:]
        # Center coordinates for align_corners=False. Keep grid math in FP32 under AMP.
        rows = (torch.arange(h, device=ref.device, dtype=torch.float32) + 0.5) * (2 / h) - 1
        cols = (torch.arange(w, device=ref.device, dtype=torch.float32) + 0.5) * (2 / w) - 1
        yy, xx = torch.meshgrid(rows, cols, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1)
        for i, (project, flow) in enumerate(zip(self.sources, self.flows), start=self.target + 1):
            source = x[i]
            coarse = F.interpolate(project(source), (h, w), mode="bilinear", align_corners=False)
            dx, dy = flow(torch.cat((ref, coarse), dim=1)).float().tanh().unbind(1)
            shift = torch.stack((dx * (2 / source.shape[-1]), dy * (2 / source.shape[-2])), dim=-1)
            aligned[i] = F.grid_sample(
                source.float(), grid + shift, mode="bilinear", padding_mode="border", align_corners=False
            ).to(source.dtype)
        return super().forward(aligned)


class StripFSNetShuffle(FSNetShuffle):
    """Modulate shuffled features using long horizontal and vertical context."""

    def __init__(self, ch, c2, target=0, groups=2, k=3, refine=True):
        super().__init__(ch, c2, target, groups, k, refine)
        dim = max(8, c2 // 4)
        self.reduce = Conv(c2, dim, 1)
        self.rows = nn.Conv2d(dim, dim, (3, 1), padding=(1, 0), groups=dim)
        self.cols = nn.Conv2d(dim, dim, (1, 3), padding=(0, 1), groups=dim)
        self.gate = nn.Conv2d(dim, c2, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        """Start at identity and allow suppression as well as enhancement."""
        y = super().forward(x)
        z = self.reduce(y)
        context = self.rows(z.mean(3, keepdim=True)) + self.cols(z.mean(2, keepdim=True))
        return y * (2 * self.gate(F.silu(context)).sigmoid())


class WaveletFSNetShuffle(FSNetShuffle):
    """Add a two-level Haar residual to shallow FSNet features without external wavelet packages."""

    def __init__(self, ch, c2, target=0, groups=2, k=3, refine=True):
        super().__init__(ch, c2, target, groups, k, refine)
        # Orthonormal LL, LH, HL, HH filters. Each input channel owns one group of four.
        haar = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) * 0.5
        self.register_buffer("haar", haar.reshape(4, 1, 2, 2).repeat(c2, 1, 1, 1), persistent=False)
        self.bands = nn.ModuleList(nn.Conv2d(4 * c2, 4 * c2, 3, padding=1, groups=4 * c2, bias=False) for _ in range(2))
        self.gain = nn.Parameter(torch.full((1, c2, 1, 1), 0.1))

    def _transform(self, x, level):
        """Recurse on the unfiltered low band, then synthesize in reverse order."""
        b, c, h, w = x.shape
        padded = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        coeff = F.conv2d(padded, self.haar, stride=2, groups=c)
        filtered = self.bands[level](coeff)
        if level + 1 < len(self.bands):
            low = self._transform(coeff[:, ::4], level + 1)
            bands = filtered.reshape(b, c, 4, *low.shape[-2:])
            filtered = torch.cat((bands[:, :, :1] + low.unsqueeze(2), bands[:, :, 1:]), 2).flatten(1, 2)
        return F.conv_transpose2d(filtered, self.haar, stride=2, groups=c)[..., :h, :w]

    def forward(self, x):
        """Keep the existing spatial convolution and add the reconstructed frequency response."""
        y = super().forward(x)
        return y + self.gain.to(y.dtype) * self._transform(y, 0)


class GatherAttentionResiduals(AttentionResiduals):
    """Complement attention over layer history with A²-style spatial gathering and redistribution."""

    def __init__(self, c1, c2, n=1, e=0.5, k=3, slots=8):
        super().__init__(c1, c2, n, e, k)
        dim = min(64, max(16, c2 // 4))
        self.values = Conv(c2, dim, 1, act=False)
        self.gather = nn.Conv2d(c2, slots, 1, bias=False)
        self.distribute = nn.Conv2d(c2, slots, 1)
        self.expand = Conv(dim, c2, 1, act=False)
        self.gain = nn.Parameter(torch.full((1, c2, 1, 1), 0.1))

    def forward(self, x):
        """Build a small per-image memory without constructing an HW by HW attention matrix."""
        y = super().forward(x)
        values = self.values(y).flatten(2)
        gather = self.gather(y).flatten(2).float().softmax(-1).to(values.dtype)
        distribute = self.distribute(y).flatten(2).float().softmax(1).to(values.dtype)
        memory = values @ gather.transpose(1, 2)
        context = (memory @ distribute).reshape(y.shape[0], -1, *y.shape[-2:])
        return y + self.gain.to(y.dtype) * self.expand(context)
