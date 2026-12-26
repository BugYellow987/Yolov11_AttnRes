# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Pretrained backbone/head adapters for the compact two-stage six-CSAR graph."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .block import CSAR, Proto, Proto26
from .head import Segment26


__all__ = ("CSARLitePretrained", "Segment26LitePretrained")


class CSARLitePretrained(CSAR):
    """Start CSAR from its target feature, with deterministic channel reduction when needed."""

    def __init__(self, ch, c2, num_heads=4, target=-1, attn_ratio=0.5, shortcut=True):
        """Keep cross-scale attention intact and avoid a random P3 shortcut projection."""
        if not shortcut:
            raise ValueError("CSARLitePretrained requires its target shortcut.")
        super().__init__(ch, c2, num_heads, target, attn_ratio, shortcut)
        nn.init.zeros_(self.proj.bn.weight)
        nn.init.zeros_(self.proj.bn.bias)
        if not isinstance(self.shortcut, nn.Identity):
            # Original backbone P3 has 128 nano channels; the stock Segment P3
            # branch needs 64. Average channel groups rather than dropping half
            # the pretrained features or starting from a random projection.
            weight = self.shortcut.conv.weight
            with torch.no_grad():
                weight.zero_()
                for output in range(weight.shape[0]):
                    inputs = list(range(output, weight.shape[1], weight.shape[0]))
                    if not inputs:
                        inputs = [output % weight.shape[1]]
                    weight[output, inputs, 0, 0] = 1.0 / len(inputs)


class Proto26LitePretrained(Proto26):
    """Retain the stock Proto decoder and learn the four-scale Segment26 fusion separately."""

    def __init__(self, ch=(), c_=256, c2=32, nc=80):
        """Require the original P3/decoder input width and preserve all Segment26 auxiliaries."""
        if not ch or ch[0] != c_:
            raise ValueError("Pretrained prototype decoder requires P3 width to match the prototype hidden width.")
        super().__init__(ch, c_, c2, nc)
        self.fusion_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x, return_semantic=True):
        """Initialize as the original decoder on the new P3 feature, then learn multiscale fusion."""
        reference = x[0]
        fused = reference
        for index, refine in enumerate(self.feat_refine):
            fused = fused + F.interpolate(refine(x[index + 1]), size=reference.shape[-2:], mode="nearest")
        transformed = self.feat_fuse(fused)
        proto_input = reference + self.fusion_gain * (transformed - reference)
        prototypes = Proto.forward(self, proto_input)
        if self.training and return_semantic:
            return prototypes, {
                "semantic": self.semseg(fused),
                "heatmap": self.heatmap(fused),
                "seedmap": self.seedmap(fused),
            }
        return prototypes


class Segment26LitePretrained(Segment26):
    """Four-scale Segment26 with the original YOLO11-compatible prediction and mask-decoder widths."""

    def __init__(self, nc=80, nm=32, npr=256, reg_max=16, end2end=False, ch=()):
        """Keep P3/P2/P4/P5 ordering and use the normal Segment26 loss contract."""
        if end2end:
            raise ValueError("The YOLO11-compatible six-CSAR head uses end2end=False.")
        super().__init__(nc, nm, npr, reg_max, end2end, ch)
        self.proto = Proto26LitePretrained(ch, self.npr, self.nm, nc)
