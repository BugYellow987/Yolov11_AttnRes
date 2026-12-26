# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""YOLO11-pretrained paths with learnable IIM, shuffle, CSAR and MSAT refinements."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .block import C3k2AttnRes, CSAR, FSNetShuffle, MSATMultiLabel, Proto, Proto26MultiLabel
from .conv import Conv, IlluminationInvariantConv
from .head import Segment26MultiLabel


__all__ = (
    "IIMStemPretrained",
    "C3k2AttnResShuffle",
    "FSNetShufflePretrained",
    "CSARPretrained",
    "MSATMultiLabelPretrained",
    "Segment26MultiLabelPretrained",
)


class IIMStemPretrained(Conv):
    """Keep the complete RGB Conv at its original parameter paths and add a gated YOLA IIM branch."""

    def __init__(self, c1, c2, k=3, s=2, kernel_nums=8, kernel_size=3):
        """Retain RGB output width instead of splitting it between RGB and IIM."""
        if c1 != 3:
            raise ValueError("IIMStemPretrained requires three RGB input channels.")
        super().__init__(c1, c2, k, s)
        self.iim = IlluminationInvariantConv(kernel_nums, kernel_size)
        self.iim_stem = Conv(3 * kernel_nums, c2, k, s)
        self.iim_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        """Preserve the RGB path initially while learning to add illumination-invariant evidence."""
        return super().forward(x) + self.iim_gain * self.iim_stem(self.iim(x))

    def forward_fuse(self, x):
        """Keep the IIM branch active when BaseModel.fuse replaces the Conv forward method."""
        return super().forward_fuse(x) + self.iim_gain * self.iim_stem(self.iim(x))


class FSNetShufflePretrained(FSNetShuffle):
    """Transition from a target reference to the original multi-input shuffle operation."""

    def __init__(self, ch, c2, target=0, groups=2, k=3, refine=True):
        """Require matching reference width so gain zero is a genuine identity."""
        if not ch or not 0 <= target < len(ch) or ch[target] != c2:
            raise ValueError("FSNetShufflePretrained needs a valid target with the same channel count as c2.")
        super().__init__(ch, c2, target, groups, k, refine)
        self.shuffle_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        """Gain zero preserves the target; gain one recovers the existing FSNetShuffle output."""
        xs = [x] if isinstance(x, torch.Tensor) else list(x)
        fused = super().forward(xs)
        reference = xs[self.target]
        return reference + self.shuffle_gain * (fused - reference)


class C3k2AttnResShuffle(C3k2AttnRes):
    """Retain C3k2/AttnRes parameter paths and refine its output with a gated two-source shuffle."""

    def __init__(
        self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True, init_gain=0.0
    ):
        """Use original block input and output as shuffle sources without changing output width."""
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut, init_gain)
        self.shuffle = FSNetShufflePretrained([c1, c2], c2, target=1, groups=2)

    def forward(self, x):
        """Keep the original transformed output as the pretrained reference."""
        return self.shuffle([x, super().forward(x)])

    def forward_split(self, x):
        """Apply the same shuffle refinement on the split-based execution path."""
        return self.shuffle([x, super().forward_split(x)])


class CSARPretrained(CSAR):
    """Original CSAR initialized with a zero final residual projection."""

    def __init__(self, ch, c2, num_heads=4, target=-1, attn_ratio=0.5, shortcut=True):
        """Keep Q/K/V attention intact and start from the unchanged target reference."""
        super().__init__(ch, c2, num_heads, target, attn_ratio, shortcut)
        if not isinstance(self.shortcut, nn.Identity):
            raise ValueError("CSARPretrained requires an identity shortcut with matching target/output channels.")
        nn.init.zeros_(self.proj.bn.weight)
        nn.init.zeros_(self.proj.bn.bias)


class MSATMultiLabelPretrained(MSATMultiLabel):
    """Keep state/window attention and multi-label supervision while gating the feature residual."""

    def __init__(
        self,
        ch,
        c2,
        num_classes,
        num_heads=4,
        target=-1,
        embed_channels=0,
        ffn_ratio=2.0,
        window_size=8,
        shortcut=True,
        layer_scale_init=1e-3,
    ):
        """Auxiliary logits remain trainable even while the main feature residual starts at zero."""
        super().__init__(
            ch, c2, num_classes, num_heads, target, embed_channels, ffn_ratio, window_size, shortcut, layer_scale_init
        )
        if not isinstance(self.shortcut, nn.Identity):
            raise ValueError("MSATMultiLabelPretrained requires a matching-channel identity shortcut.")
        nn.init.zeros_(self.output_scale)


class Proto26MultiLabelPretrained(Proto26MultiLabel):
    """Preserve the stock P3 Proto decoder while gradually enabling five-scale prototype fusion."""

    def __init__(self, ch=(), c_=256, c2=32, nc=80):
        """Keep decoder shapes identical to the stock YOLO11n Segment prototype."""
        if not ch or ch[0] != c_:
            raise ValueError("Pretrained prototypes require P3 channels to match the scaled prototype hidden width.")
        super().__init__(ch, c_, c2, nc)
        self.fusion_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        """Generate stock prototypes at zero gain and keep the original dense localization auxiliaries."""
        reference = x[0]
        fused = reference
        for index, refine in enumerate(self.feat_refine):
            aligned = F.interpolate(refine(x[index + 1]), size=reference.shape[-2:], mode="nearest")
            fused = fused + aligned
        refined = self.feat_fuse(fused)
        proto_input = reference + self.fusion_gain * (refined - reference)
        prototypes = Proto.forward(self, proto_input)
        if self.training:
            return prototypes, {"heatmap": self.heatmap(fused), "seedmap": self.seedmap(fused)}
        return prototypes


class Segment26MultiLabelPretrained(Segment26MultiLabel):
    """Five-scale multi-label Segment26 with a stock-compatible P3 prototype decoder."""

    def __init__(
        self,
        nc=80,
        nm=32,
        npr=256,
        multilabel_gain=0.5,
        cooccurrence_weight=2.0,
        reg_max=16,
        end2end=False,
        ch=(),
    ):
        """Retain the inherited detection/mask branches and multi-label loss contract."""
        super().__init__(nc, nm, npr, multilabel_gain, cooccurrence_weight, reg_max, end2end, ch)
        self.proto = Proto26MultiLabelPretrained(ch[: self.num_feature_levels], self.npr, self.nm, nc)
