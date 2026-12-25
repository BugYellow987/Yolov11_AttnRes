# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Prepare a stock YOLO11n-seg initialization with identity CSAR refinements.

Run from the repository root:
    python -m tools.prepare_yolo11_pretrained_csar --weights yolo11n-seg.pt

Train the resulting .pt with the normal segmentation trainer. This keeps the
remapped Segment weights and CSAR initialization when the trainer rebuilds for
the dataset's class count. No custom trainer or checkpoint class is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO
from ultralytics.nn.modules import CSAR, Segment
from ultralytics.nn.tasks import SegmentationModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = ROOT / "ultralytics/cfg/models/v11_2027/test02-pretrained-csar.yaml"


def initialize_candidate(source: SegmentationModel, destination: SegmentationModel) -> dict[str, int]:
    """Copy the stock graph including its relocated head, then initialize CSARs as identity.

    Both models must have the same class count at this stage. Dataset-specific
    classifier resizing is left to the normal trainer after saving initialization.
    Reject incompatible/fused sources instead of silently accepting partial loads.
    """
    if len(source.model) != 24 or type(source.model[-1]) is not Segment:
        raise ValueError("Expected an unfused stock YOLO11n-seg model with Segment at layer 23.")
    if len(destination.model) != 27 or type(destination.model[-1]) is not Segment:
        raise ValueError("Expected the test02 graph with Segment at layer 26.")
    for index in range(23):
        src, dst = source.model[index], destination.model[index]
        if type(src) is not type(dst) or src.f != dst.f:
            raise ValueError(f"Stock backbone/neck graph differs at layer {index}.")
    if source.model[-1].nc != destination.model[-1].nc:
        raise ValueError("Prepare at the source class count; the trainer will adapt to dataset nc later.")

    for index, target in zip(range(23, 26), range(3)):
        module = destination.model[index]
        if (
            type(module) is not CSAR
            or module.f != [16, 19, 22]
            or module.target != target
            or not isinstance(module.shortcut, nn.Identity)
        ):
            raise ValueError(f"Layer {index} must be a matching-channel residual CSAR for target {target}.")
    if source.model[-1].f != [16, 19, 22] or destination.model[-1].f != [23, 24, 25]:
        raise ValueError("Segment input scales must remain ordered P3, P4, P5.")

    source_state, destination_state = source.state_dict(), destination.state_dict()
    transferred = {}
    for key, value in source_state.items():
        prefix, layer, suffix = key.split(".", 2)
        mapped = f"{prefix}.{26 if int(layer) == 23 else layer}.{suffix}"
        if mapped not in destination_state or destination_state[mapped].shape != value.shape:
            raise ValueError(f"Incompatible tensor: {key} -> {mapped}; use the matching nano COCO checkpoint.")
        transferred[mapped] = value

    result = destination.load_state_dict(transferred, strict=False)
    allowed_prefixes = ("model.23.", "model.24.", "model.25.")
    if result.unexpected_keys or any(not key.startswith(allowed_prefixes) for key in result.missing_keys):
        raise RuntimeError(f"Unexpected transfer result: {result}")

    with torch.no_grad():
        for module in destination.model[23:26]:
            # CSAR returns ref + proj(...). Zeroing this final affine transform
            # preserves pretrained predictions while allowing the residual to learn.
            nn.init.zeros_(module.proj.bn.weight)
            nn.init.zeros_(module.proj.bn.bias)

    parameters = dict(destination.named_parameters())
    return {
        "source_tensors": len(source_state),
        "copied_tensors": len(transferred),
        "copied_parameters": sum(parameters[key].numel() for key in transferred if key in parameters),
        "candidate_parameters": sum(parameter.numel() for parameter in destination.parameters()),
    }


def main() -> None:
    """Create a new initialization checkpoint without carrying over training state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo11n-seg.pt", help="Stock, unfused YOLO11n-seg checkpoint")
    parser.add_argument("--output", default="yolo11n-pretrained-csar-init.pt", help="New initialization checkpoint")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new --output: {output}")
    if output.suffix != ".pt":
        raise ValueError("--output must end in .pt")

    source = YOLO(args.weights, task="segment")
    candidate = YOLO(str(MODEL_CFG), task="segment")
    report = initialize_candidate(source.model, candidate.model)
    candidate.model.names = dict(source.model.names)
    candidate.ckpt = {"epoch": -1, "optimizer": None, "ema": None, "best_fitness": None}
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate.save(str(output))
    print(f"Transferred {report['copied_tensors']}/{report['source_tensors']} source tensors, including head 23 -> 26.")
    print(f"Reused parameters: {report['copied_parameters']:,}; candidate parameters: {report['candidate_parameters']:,}.")
    print(f"Saved initialization: {output.resolve()}")
    print("Train this .pt with resume=False; dataset nc may reinitialize incompatible classifier tensors.")


if __name__ == "__main__":
    main()
