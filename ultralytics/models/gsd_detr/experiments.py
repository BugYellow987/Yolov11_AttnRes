"""Profile a GSD reconstruction or generate reproducible ablation YAMLs without training or downloading weights."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from ultralytics.utils import YAML

from .adapter import DEFAULT_CFG, GSDDetectionModel
from .model import MGSAE


def variants(base):
    """Yield within-model controls for Tables VII, IX and X, plus a fixed-exponent comparison."""
    for name, mg, freq, geo, weight in (
        ("baseline", False, False, False, "none"),
        ("mg", True, False, False, "none"),
        ("mg-freq", True, True, False, "none"),
        ("mg-geo", True, False, True, "none"),
        ("mg-dual", True, True, True, "none"),
        ("mg-dual-mal", True, True, True, "mal"),
        ("full", True, True, True, "dmp"),
    ):
        cfg = deepcopy(base)
        cfg["architecture"].update(mg_sae=mg, frequency=freq, geometry=geo)
        cfg["loss"].update(weighting=weight, alpha=1.0, beta=1.0)
        yield name, cfg
    for a, b in ((0.5, 0.5), (1, 0.5), (0.5, 1), (1.5, 1), (1, 1.5), (2, 2)):
        sweep = deepcopy(base)
        sweep["architecture"].update(mg_sae=True, frequency=True, geometry=True)
        sweep["loss"]["weighting"] = "dmp"
        sweep["loss"].update(alpha=a, beta=b)
        yield f"full-a{a}-b{b}", sweep


@torch.inference_mode()
def profile(cfg, imgsz):
    """Count dense multiply-adds using the actual inference shapes, including functional attention."""
    net = GSDDetectionModel(cfg, initialize_backbone=False).model[0].eval()
    macs = {"conv": 0, "linear": 0, "attention": 0, "sobel": 0}
    tokens = []

    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            macs["conv"] += output.numel() * module.weight[0].numel()
        elif isinstance(module, nn.Linear):
            macs["linear"] += output.numel() * module.in_features
        elif isinstance(module, MGSAE):
            _, n, d = inputs[0].shape
            tokens.append(n)
            macs["attention"] += 2 * n * n * d
        elif isinstance(module, nn.MultiheadAttention):
            # PyTorch uses functional projections, so out_proj's module hook is never run.
            _, q, d = inputs[0].shape
            k = inputs[1].shape[1]
            macs["linear"] += 2 * (q + k) * d * d
            macs["attention"] += 2 * q * k * d

    counted = (nn.Conv2d, nn.Linear, MGSAE, nn.MultiheadAttention)
    hooks = [m.register_forward_hook(count) for m in net.modules() if isinstance(m, counted)]
    try:
        logits, boxes = net(torch.zeros(1, 3, imgsz, imgsz))
        if not (torch.isfinite(logits).all() and torch.isfinite(boxes).all()):
            raise RuntimeError("Non-finite predictions")
    finally:
        for hook in hooks:
            hook.remove()
    if net.encoder[0].gate is not None:
        macs["sobel"] += 18 * imgsz**2
    if net.dual.geo_kv is not None:
        macs["sobel"] += 18 * tokens[0] * net.query.embedding_dim
    return {
        "params": sum(p.numel() for p in net.parameters()),
        "tokens": tokens[0],
        "GMAC": sum(macs.values()) / 1e9,
        "GFLOPs": 2 * sum(macs.values()) / 1e9,
        "MACs": macs,
    }


def main():
    """Profile one configuration or create new ablation files in a fresh directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ablations", type=Path, help="Write YAMLs instead of running inference")
    args = parser.parse_args()
    cfg = YAML.load(args.model)
    if args.ablations:
        args.ablations.mkdir(parents=True, exist_ok=False)
        for name, variant in variants(cfg):
            YAML.save(args.ablations / f"gsd-{name}.yaml", variant)
    else:
        print(profile(cfg, args.imgsz))


if __name__ == "__main__":
    main()
