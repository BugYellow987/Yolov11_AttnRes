# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Audit a local YOLO11n-seg checkpoint against the Attention Residuals candidate.

Run from the project root:
    python -m tools.check_yolo11_attnres_pretrained --weights /path/to/yolo11n-seg.pt
    python -m tools.check_yolo11_attnres_pretrained --weights yolo11n-seg.pt --output attnres-init.pt

The tool requires an existing local checkpoint, checks every original tensor and
initial predictions, and optionally writes a new initialization checkpoint.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO, __version__
from ultralytics.nn.modules import C3k2, C3k2AttnRes, Segment
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG_DICT, YAML


ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = ROOT / "ultralytics/cfg/models/v11_2027/yolo11n-seg-attnres.yaml"


def initialize_candidate(source: SegmentationModel, destination: SegmentationModel) -> dict[str, int]:
    """Require exact original tensor compatibility; only depth-routing parameters may be new."""
    if len(source.model) != 24 or len(destination.model) != 24:
        raise ValueError("Expected the 24-layer stock YOLO11-seg graph and its Attention Residuals candidate.")
    if type(source.model[-1]) is not Segment or type(destination.model[-1]) is not Segment:
        raise ValueError("Both graphs must retain the original Segment head.")
    if source.model[-1].nc != destination.model[-1].nc:
        raise ValueError("Audit at the source class count; dataset class adaptation happens during training.")
    for index, (src, dst) in enumerate(zip(source.model, destination.model)):
        compatible = type(src) is type(dst) or (type(src) is C3k2 and type(dst) is C3k2AttnRes)
        if not compatible or src.f != dst.f:
            raise ValueError(f"Original module or connection differs at layer {index}.")
    if type(source.model[9].cv1.act) is not type(destination.model[9].cv1.act):
        raise ValueError("SPPF cv1 activations differ; match the source activation before checking predictions.")

    source_state, destination_state = source.state_dict(), destination.state_dict()
    for key, value in source_state.items():
        if key not in destination_state or destination_state[key].shape != value.shape:
            raise ValueError(f"Original tensor is incompatible: {key}. Use the unfused nano segmentation checkpoint.")
    expected_new = set(destination_state) - set(source_state)
    if not expected_new or any(".attn_res." not in key for key in expected_new):
        raise ValueError("Only new attn_res.* parameters are allowed in the candidate.")
    result = destination.load_state_dict(source_state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != expected_new:
        raise RuntimeError(f"Unexpected transfer result: {result}")
    destination.names = dict(source.names)
    return {"copied_tensors": len(source_state), "new_tensors": len(expected_new)}


def build_candidate(source: SegmentationModel) -> tuple[SegmentationModel, dict[str, int]]:
    """Match the source SPPF activation and preserve that choice in the saved model YAML."""
    if len(source.model) != 24 or not hasattr(source.model[9], "cv1"):
        raise ValueError("Expected a stock YOLO11n-seg checkpoint.")
    activation = source.model[9].cv1.act
    if not isinstance(activation, (nn.Identity, nn.SiLU)):
        raise ValueError(f"Unsupported source SPPF activation: {type(activation).__name__}.")
    config = deepcopy(YAML.load(MODEL_CFG))
    config["scale"] = "n"
    config["nc"] = source.model[-1].nc
    config["backbone"][9][3][-1] = isinstance(activation, nn.SiLU)
    config["yaml_file"] = str(MODEL_CFG)
    destination = SegmentationModel(config, ch=3, nc=config["nc"], verbose=False)
    report = initialize_candidate(source, destination)
    return destination, report


def main() -> None:
    """Check copied values and actual predictions, then optionally save fresh training initialization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Existing unfused YOLO11n-seg .pt")
    parser.add_argument("--output", type=Path, help="Optional new initialization .pt; existing files are preserved")
    parser.add_argument("--imgsz", type=int, default=128, help="CPU synthetic-input size, a positive multiple of 32")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.imgsz < 32 or args.imgsz % 32:
        raise ValueError("--imgsz must be a positive multiple of 32.")
    if args.output and (args.output.exists() or args.output.suffix != ".pt"):
        raise ValueError("--output must be a new .pt path.")

    source = YOLO(str(args.weights), task="segment").model.cpu().float().eval()
    candidate, report = build_candidate(source)
    candidate.eval()
    copied = candidate.state_dict()
    if any(not torch.equal(value, copied[key]) for key, value in source.state_dict().items()):
        raise RuntimeError("A copied tensor differs from its source.")
    image = torch.rand(1, 3, args.imgsz, args.imgsz, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected, _ = source(image)
        actual, _ = candidate(image)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=1e-5)
    print(f"Copied all {report['copied_tensors']} source tensors; {report['new_tensors']} new attention tensors.")
    print("Original tensor values and initial box/class/mask-coefficient predictions and prototypes match.")

    if args.output:
        candidate.args = {**DEFAULT_CFG_DICT, "task": "segment", "model": str(MODEL_CFG)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": deepcopy(candidate).cpu().float(),
                "epoch": -1,
                "optimizer": None,
                "ema": None,
                "best_fitness": None,
                "train_args": candidate.args,
                "version": __version__,
            },
            args.output,
        )
        print(f"Saved float32 initialization: {args.output.resolve()}; train with resume=False.")


if __name__ == "__main__":
    main()
