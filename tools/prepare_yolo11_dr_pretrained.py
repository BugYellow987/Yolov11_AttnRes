# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Continue every YOLO11n-seg source tensor into the five-scale IIM/CSAR/MSAT model.

Run from the project root with an existing local checkpoint:
    python -m tools.prepare_yolo11_dr_pretrained --weights yolo11n-seg.pt --output dr-pretrained-init.pt

The resulting .pt, rather than YAML + the original COCO pretrained argument,
must initialize training so the remapped five-scale segmentation head is kept.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO, __version__
from ultralytics.nn.modules import C3k2, C3k2AttnResShuffle, Conv, IIMStemPretrained, Segment
from ultralytics.nn.modules import Segment26MultiLabelPretrained
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG_DICT, YAML


ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = ROOT / "ultralytics/cfg/models/v11_2027/yolo11n-10csar-dr-msat-pretrained.yaml"
HEAD_INDEX = 54
BRANCH_MAP = {0: 0, 1: 2, 2: 3}  # P3/P4/P5 -> P3/P2/P4/P5/P6


def remap_source_key(key: str) -> str:
    """Keep stock layers 0-22 and remap each segmentation branch by its stride."""
    if not key.startswith("model.23."):
        return key
    parts = key.split(".")
    parts[1] = str(HEAD_INDEX)
    if parts[2] in {"cv2", "cv3", "cv4"}:
        parts[3] = str(BRANCH_MAP[int(parts[3])])
    return ".".join(parts)


def initialize_candidate(source: SegmentationModel, candidate: SegmentationModel) -> dict:
    """Require every original tensor to have a unique, same-shape destination."""
    if len(source.model) != 24 or type(source.model[-1]) is not Segment:
        raise ValueError("Expected an unfused stock YOLO11n-seg checkpoint with 24 graph rows.")
    if len(candidate.model) != 55 or type(candidate.model[-1]) is not Segment26MultiLabelPretrained:
        raise ValueError("Expected the 55-row pretrained IIM/10-CSAR/MSAT graph.")
    if source.model[-1].nc != candidate.model[-1].nc:
        raise ValueError("Prepare at the source class count; the trainer adapts dataset nc afterward.")
    if source.stride.tolist() != [8.0, 16.0, 32.0] or candidate.stride.tolist() != [8.0, 4.0, 16.0, 32.0, 64.0]:
        raise ValueError("Unexpected source/candidate feature strides.")
    if source.model[-1].f != [16, 19, 22] or candidate.model[-1].f != [43, 40, 46, 49, 52, 44, 41, 47, 50, 53]:
        raise ValueError("Unexpected segmentation input ordering.")
    for index, (src, dst) in enumerate(zip(source.model[:23], candidate.model[:23])):
        compatible = (
            type(src) is type(dst)
            or (index == 0 and type(src) is Conv and type(dst) is IIMStemPretrained)
            or (type(src) is C3k2 and type(dst) is C3k2AttnResShuffle)
        )
        if not compatible or src.f != dst.f:
            raise ValueError(f"Pretrained backbone/PAN graph differs at layer {index}.")
    if type(source.model[9].cv1.act) is not type(candidate.model[9].cv1.act):
        raise ValueError("The SPPF activation must match the checkpoint.")

    source_state, destination_state = source.state_dict(), candidate.state_dict()
    transferred, mapping = {}, {}
    for key, value in source_state.items():
        mapped = remap_source_key(key)
        if mapped in transferred:
            raise ValueError(f"Duplicate destination: {mapped}.")
        if mapped not in destination_state or destination_state[mapped].shape != value.shape:
            raise ValueError(f"Incompatible original tensor: {key} -> {mapped}; use the unfused nano checkpoint.")
        transferred[mapped] = value
        mapping[key] = mapped
    new_keys = set(destination_state) - set(transferred)
    loaded = candidate.load_state_dict(transferred, strict=False)
    # PyTorch may fill new BatchNorm counters automatically when loading an older
    # state dictionary, so missing_keys need not list every newly introduced buffer.
    if loaded.unexpected_keys or any(key not in new_keys for key in loaded.missing_keys):
        raise RuntimeError(f"Unexpected transfer result: {loaded}")
    copied = candidate.state_dict()
    if any(not torch.equal(value, copied[mapping[key]]) for key, value in source_state.items()):
        raise RuntimeError("A copied original tensor differs from its source.")
    candidate.names = dict(source.names)
    source_parameters = sum(parameter.numel() for parameter in source.parameters())
    total_parameters = sum(parameter.numel() for parameter in candidate.parameters())
    return {
        "source_tensors": len(source_state),
        "copied_source_tensors": len(transferred),
        "new_tensors": len(new_keys),
        "source_parameters": source_parameters,
        "candidate_parameters": total_parameters,
        "new_parameters": total_parameters - source_parameters,
        "branch_map": BRANCH_MAP,
        "mapping": mapping,
    }


def build_candidate(source: SegmentationModel) -> tuple[SegmentationModel, dict]:
    """Match class count and parameterless SPPF activation before copying the original tensors."""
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
    candidate = SegmentationModel(config, ch=3, nc=config["nc"], verbose=False)
    return candidate, initialize_candidate(source, candidate)


def inherited_predictions(outputs) -> torch.Tensor:
    """Select only the inherited P3/P4/P5 anchors, excluding newly added P2/P6 predictions."""
    (prediction, _), raw = outputs
    counts = [feature.shape[-2] * feature.shape[-1] for feature in raw["feats"]]
    if len(counts) != 5:
        raise ValueError("Expected five segmentation feature levels.")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    indices = torch.cat(
        [torch.arange(offsets[index], offsets[index + 1], device=prediction.device) for index in BRANCH_MAP.values()]
    )
    return prediction.index_select(-1, indices)


def main() -> None:
    """Validate actual inherited predictions and save portable FP32 initialization plus a transfer manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Existing local stock YOLO11n-seg .pt")
    parser.add_argument("--output", required=True, type=Path, help="New initialization .pt")
    parser.add_argument("--imgsz", type=int, default=128, help="Synthetic input height, a positive multiple of 64")
    args = parser.parse_args()
    manifest = args.output.with_suffix(".transfer.json")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.output.suffix != ".pt" or args.output.exists() or manifest.exists():
        raise ValueError("Use a new .pt output path; existing checkpoints and manifests are preserved.")
    if args.imgsz < 64 or args.imgsz % 64:
        raise ValueError("--imgsz must be a positive multiple of 64.")

    source = YOLO(str(args.weights), task="segment").model.cpu().float().eval()
    candidate, report = build_candidate(source)
    candidate.eval()
    image = torch.rand(1, 3, args.imgsz, args.imgsz + 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = source(image)
        actual = candidate(image)
    torch.testing.assert_close(inherited_predictions(actual), expected[0][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual[0][1], expected[0][1], rtol=1e-4, atol=1e-5)
    finite_logits = all(torch.isfinite(x).all() for x in actual[1]["multilabel_logits"])
    if not torch.isfinite(actual[0][0]).all() or not finite_logits:
        raise RuntimeError("Non-finite candidate outputs.")
    report["inherited_predictions_match"] = True
    report["prototype_matches"] = True
    report["stride"] = candidate.stride.tolist()
    report["validation_input"] = list(image.shape)
    report["new_levels"] = ["P2", "P6"]

    candidate.args = {
        **DEFAULT_CFG_DICT,
        "task": "segment",
        "model": str(MODEL_CFG),
        "overlap_mask": False,
        "mask_ratio": 4,
    }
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
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Copied {report['copied_source_tensors']}/{report['source_tensors']} source tensors with exact values.")
    print(f"Parameters: {report['source_parameters']:,} -> {report['candidate_parameters']:,}.")
    print("Inherited P3/P4/P5 predictions and prototypes match. P2/P6 are newly initialized predictions.")
    print(f"Initialization: {args.output.resolve()}")
    print(f"Transfer manifest: {manifest.resolve()}")
    print("Train this initialization .pt with overlap_mask=False and resume=False.")
    print("Do not override it with pretrained=yolo11n-seg.pt, which would lose the head remapping.")


if __name__ == "__main__":
    main()
