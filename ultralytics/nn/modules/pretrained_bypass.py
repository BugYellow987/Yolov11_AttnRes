# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""AttnRes, FSNetShuffle and CSAR as zero-initialized bypasses around the stock YOLO11 layers.

Every module subclasses the stock layer it extends, so the original parameter names and shapes are unchanged and a
YOLO11 checkpoint loads without remapping. Each bypass is scaled by a per-channel `gamma` that starts at zero: the
network initially computes exactly what the checkpoint computes, and training decides how much of each bypass to use.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ultralytics.utils.ops import make_divisible

from .block import CSAR, SPPF, AttentionResiduals, C3k2, FSNetShuffle
from .conv import Concat, Conv
from .head import Segment

__all__ = ("C3k2AttnRes", "C3k2CSAR", "ConcatFSNetShuffle", "SPPF11", "SegmentTransfer")


def _add_bypass(base: torch.Tensor, gamma: torch.Tensor, bypass: torch.Tensor) -> torch.Tensor:
    """Add a bypass to the stock output using one learned scale per channel."""
    return base + gamma.to(base.dtype).view(1, -1, 1, 1) * bypass


class C3k2AttnRes(C3k2):
    """Stock C3k2 plus an AttentionResiduals bypass."""

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5, ratio: float = 0.25):
        """Initialize the block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of C3k2 blocks and AttentionResiduals transformations.
            c3k (bool): Whether C3k2 uses C3k blocks.
            e (float): C3k2 expansion ratio.
            ratio (float): AttentionResiduals hidden channel ratio.
        """
        super().__init__(c1, c2, n, c3k, e)
        self.attn_res = AttentionResiduals(c1, c2, n, ratio)
        self.gamma = nn.Parameter(torch.zeros(c2))  # 1-D so that Muon does not treat it as a weight matrix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the C3k2 output plus the scaled bypass."""
        return _add_bypass(super().forward(x), self.gamma, self.attn_res(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the bypass when the exporter replaces C2f.forward with forward_split."""
        return _add_bypass(super().forward_split(x), self.gamma, self.attn_res(x))


class C3k2CSAR(C3k2):
    """Stock C3k2 on the first input plus a CSAR bypass over the remaining multi-scale inputs."""

    def __init__(
        self,
        ch: list[int],
        c2: int,
        n: int = 1,
        c3k: bool = False,
        target: int = 0,
        num_heads: int = 4,
        attn_ratio: float = 0.5,
        e: float = 0.5,
    ):
        """Initialize the block.

        Args:
            ch (list[int]): Channels of the C3k2 input followed by those of the CSAR sources.
            c2 (int): Output channels.
            n (int): Number of C3k2 blocks.
            c3k (bool): Whether C3k2 uses C3k blocks.
            target (int): Index within the CSAR sources that has the output resolution.
            num_heads (int): Number of CSAR heads.
            attn_ratio (float): CSAR key/query dimension ratio.
            e (float): C3k2 expansion ratio.
        """
        super().__init__(ch[0], c2, n, c3k, e)
        # C3k2 is already the residual path, so CSAR needs no shortcut of its own.
        self.csar = CSAR(ch[1:], c2, num_heads, target, attn_ratio, shortcut=False)
        self.gamma = nn.Parameter(torch.zeros(c2))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Return the C3k2 output plus the scaled cross-scale bypass."""
        return _add_bypass(super().forward(x[0]), self.gamma, self.csar(x[1:]))

    def forward_split(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Keep the bypass when the exporter replaces C2f.forward with forward_split."""
        return _add_bypass(super().forward_split(x[0]), self.gamma, self.csar(x[1:]))


class ConcatFSNetShuffle(Concat):
    """Stock channel concatenation plus an FSNetShuffle bypass that exchanges the concatenated branches."""

    def __init__(self, ch: list[int], target: int = 0, groups: int = 2, ratio: float = 0.125):
        """Initialize the layer.

        Args:
            ch (list[int]): Channels of the concatenated inputs.
            target (int): Input index that defines the FSNetShuffle resolution.
            groups (int): Number of channel-shuffle groups.
            ratio (float): FSNetShuffle width relative to the concatenated channels.
        """
        super().__init__(1)
        c2 = sum(ch)
        c_ = make_divisible(c2 * ratio, 8)
        self.fsnet = FSNetShuffle(ch, c_, target, groups)
        self.expand = Conv(c_, c2, 1, act=False)
        self.gamma = nn.Parameter(torch.zeros(c2))

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Return the concatenation plus the scaled shuffle bypass."""
        return _add_bypass(super().forward(x), self.gamma, self.expand(self.fsnet(x)))


class SPPF11(SPPF):
    """SPPF with the SiLU after cv1 that YOLO11 checkpoints were trained with.

    The current SPPF follows YOLO26 and drops that activation. The weights still load, but the output differs.
    """

    def __init__(self, c1: int, c2: int, k: int = 5):
        """Initialize the YOLO11 variant of SPPF."""
        super().__init__(c1, c2, k)
        self.cv1.act = Conv.default_act


class SegmentTransfer(Segment):
    """Segment head that keeps the class-branch width of an 80-class COCO checkpoint.

    Detect derives that width from the class count, so a small dataset would shrink it and discard the pretrained
    class branch. Only the final classification convolutions depend on the class count here.
    """

    pretrained_nc = 80

    def __init__(self, nc: int = 80, nm: int = 32, npr: int = 256, reg_max=16, end2end=False, ch: tuple = ()):
        """Build the head at the pretrained width, then resize only the final classification convolutions."""
        super().__init__(max(nc, self.pretrained_nc), nm, npr, reg_max, end2end, ch)
        if nc != self.nc:
            self.nc = nc
            self.no = nc + self.reg_max * 4
            for branch in self.cv3:
                branch[-1] = nn.Conv2d(branch[-1].in_channels, nc, 1)
            if end2end:
                self.one2one_cv3 = copy.deepcopy(self.cv3)
