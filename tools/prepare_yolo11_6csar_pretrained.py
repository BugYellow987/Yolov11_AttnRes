# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Map the YOLO11n backbone and segmentation head into the compact six-CSAR architecture.

    python -m tools.prepare_yolo11_6csar_pretrained --weights yolo11n-seg.pt --output six-csar-init.pt

The original FPN/PAN is absent from this graph. Its unmatched parameters are
reported explicitly rather than copied into unrelated attention tensors.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO, __version__
from ultralytics.nn.modules import C3k2, C3k2AttnRes, Segment, Segment26LitePretrained
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG_DICT, YAML


ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = ROOT / "ultralytics/cfg/models/v11_2027/yolo11n-6csar-pretrained.yaml"
BODY_MAP = {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 7, 6: 8, 7: 10, 8: 11, 9: 13, 10: 14}
BRANCH_MAP = {0: 0, 1: 2, 2: 3}
REMOVED_PAN = {13, 16, 17, 19, 20, 22}


def remap_source_key(key: str) -> str | None:
    """Map only semantically corresponding backbone/head paths; removed PAN tensors have no target."""
    prefix, layer_text, suffix = key.split(".", 2)
    layer = int(layer_text)
    if prefix != "model":
        raise ValueError(f"Unsupported source tensor: {key}.")
    if layer in BODY_MAP:
        return f"model.{BODY_MAP[layer]}.{suffix}"
    if layer in REMOVED_PAN:
        return None
    if layer == 23:
        parts = suffix.split(".")
        if parts[0] in {"cv2", "cv3", "cv4"}:
            parts[1] = str(BRANCH_MAP[int(parts[1])])
        return "model.21." + ".".join(parts)
    raise ValueError(f"Source tensor is outside the stock backbone, PAN, or Segment head: {key}.")


def initialize_candidate(source: SegmentationModel, candidate: SegmentationModel) -> dict:
    """Require every retained tensor to match exactly and disclose every unused PAN tensor."""
    if len(source.model) != 24 or type(source.model[-1]) is not Segment:
        raise ValueError("Expected an unfused stock YOLO11n-seg checkpoint.")
    if len(candidate.model) != 22 or type(candidate.model[-1]) is not Segment26LitePretrained:
        raise ValueError("Expected the compact 22-row six-CSAR graph.")
    if source.model[-1].nc != candidate.model[-1].nc:
        raise ValueError("Prepare at the source class count before adapting to dataset nc.")
    if candidate.stride.tolist() != [8.0, 4.0, 16.0, 32.0] or candidate.model[-1].f != [18, 2, 19, 20]:
        raise ValueError("The compact head must retain P3/P2/P4/P5 ordering.")
    for original, target in BODY_MAP.items():
        src, dst = source.model[original], candidate.model[target]
        if not (type(src) is type(dst) or (type(src) is C3k2 and type(dst) is C3k2AttnRes)):
            raise ValueError(f"Incompatible backbone module {original} -> {target}.")
    if type(source.model[9].cv1.act) is not type(candidate.model[13].cv1.act):
        raise ValueError("The SPPF activation must match the source checkpoint.")

    destination = candidate.state_dict()
    transferred, mapping, unused = {}, {}, {}
    for key, value in source.state_dict().items():
        target = remap_source_key(key)
        if target is None:
            unused[key] = {"shape": list(value.shape), "reason": "original FPN/PAN removed from requested graph"}
            continue
        if target in transferred or target not in destination or destination[target].shape != value.shape:
            raise ValueError(f"Incompatible or duplicate mapping: {key} -> {target}.")
        transferred[target] = value
        mapping[key] = target
    new_keys = set(destination) - set(transferred)
    result = candidate.load_state_dict(transferred, strict=False)
    if result.unexpected_keys or any(key not in new_keys for key in result.missing_keys):
        raise RuntimeError(f"Unexpected transfer result: {result}")
    copied = candidate.state_dict()
    retained_values = ((key, value) for key, value in source.state_dict().items() if key in mapping)
    if any(not torch.equal(value, copied[mapping[key]]) for key, value in retained_values):
        raise RuntimeError("A retained source tensor was not copied exactly.")
    candidate.names = dict(source.names)
    source_parameters = dict(source.named_parameters())
    reused = sum(value.numel() for key, value in source_parameters.items() if key in mapping)
    total = sum(value.numel() for value in source_parameters.values())
    return {
        "source_tensors": len(source.state_dict()),
        "copied_source_tensors": len(mapping),
        "unused_pan_tensors": len(unused),
        "all_retained_backbone_and_head_tensors_copied": True,
        "source_parameters": total,
        "reused_source_parameters": reused,
        "unused_pan_parameters": total - reused,
        "reused_source_parameter_fraction": reused / total,
        "candidate_parameters": sum(parameter.numel() for parameter in candidate.parameters()),
        "mapping": mapping,
        "unused": unused,
    }


def build_candidate(source: SegmentationModel) -> tuple[SegmentationModel, dict]:
    """Preserve source nc and SPPF activation before constructing the compact candidate."""
    if len(source.model) != 24 or not hasattr(source.model[9], "cv1"):
        raise ValueError("Expected a stock YOLO11n-seg model.")
    activation = source.model[9].cv1.act
    if not isinstance(activation, (nn.Identity, nn.SiLU)):
        raise ValueError("Only stock Identity/SiLU SPPF activations are supported.")
    config = deepcopy(YAML.load(MODEL_CFG))
    config["scale"] = "n"
    config["nc"] = source.model[-1].nc
    config["backbone"][13][3][-1] = isinstance(activation, nn.SiLU)
    config["yaml_file"] = str(MODEL_CFG)
    candidate = SegmentationModel(config, ch=3, nc=config["nc"], verbose=False)
    return candidate, initialize_candidate(source, candidate)


def inherited_predictions(outputs) -> torch.Tensor:
    """Select the mapped head's P3/P4/P5 anchors, leaving out the new P2 branch."""
    (prediction, _), raw = outputs
    counts = [feature.shape[-2] * feature.shape[-1] for feature in raw["feats"]]
    if len(counts) != 4:
        raise ValueError("Expected P3/P2/P4/P5 features.")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    indices = torch.cat(
        [torch.arange(offsets[index], offsets[index + 1], device=prediction.device) for index in BRANCH_MAP.values()]
    )
    return prediction.index_select(-1, indices)


def validate_continuation(source, candidate, image) -> dict:
    """Check original backbone features and head behavior on identical new neck features."""
    before, after, handles = {}, {}, []

    def capture(storage, key):
        def hook(module, inputs, output):
            storage[key] = output
        return hook

    for original, target in BODY_MAP.items():
        handles.append(source.model[original].register_forward_hook(capture(before, original)))
        handles.append(candidate.model[target].register_forward_hook(capture(after, original)))
    try:
        with torch.no_grad():
            source(image)
            actual = candidate(image)
        for original in BODY_MAP:
            torch.testing.assert_close(after[original], before[original], rtol=1e-4, atol=1e-5)
    finally:
        for handle in handles:
            handle.remove()
    retained_features = [actual[1]["feats"][index] for index in BRANCH_MAP.values()]
    with torch.no_grad():
        expected_head = source.model[-1](retained_features)
    torch.testing.assert_close(inherited_predictions(actual), expected_head[0][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual[0][1], expected_head[0][1], rtol=1e-4, atol=1e-5)
    if not torch.isfinite(actual[0][0]).all() or not torch.isfinite(actual[0][1]).all():
        raise RuntimeError("Non-finite model outputs.")
    return {
        "backbone_features_match": True,
        "mapped_head_and_proto_match_on_identical_features": True,
        "full_model_equivalence_claimed": False,
        "validation_input": list(image.shape),
        "stride": candidate.stride.tolist(),
    }


def main():
    """Save fresh initialization and a complete copied/unused tensor manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=128)
    args = parser.parse_args()
    manifest = args.output.with_suffix(".transfer.json")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.output.suffix != ".pt" or args.output.exists() or manifest.exists():
        raise ValueError("Choose a new .pt output path; existing files will not be overwritten.")
    if args.imgsz < 32 or args.imgsz % 32:
        raise ValueError("--imgsz must be a positive multiple of 32.")
    source = YOLO(str(args.weights), task="segment").model.cpu().float().eval()
    candidate, report = build_candidate(source)
    candidate.eval()
    image = torch.rand(1, 3, args.imgsz, args.imgsz + 64, generator=torch.Generator().manual_seed(0))
    report.update(validate_continuation(source, candidate, image))
    candidate.args = {
        **DEFAULT_CFG_DICT, "task": "segment", "model": str(MODEL_CFG), "overlap_mask": False, "mask_ratio": 4
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": deepcopy(candidate).cpu().float(), "epoch": -1, "optimizer": None, "ema": None,
            "best_fitness": None, "train_args": candidate.args, "version": __version__,
        },
        args.output,
    )
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Copied {report['copied_source_tensors']}/{report['source_tensors']} source tensors.")
    print(f"All retained backbone/head tensors copied; {report['unused_pan_tensors']} removed PAN tensors unused.")
    print(f"Reused {report['reused_source_parameters']:,}/{report['source_parameters']:,} source parameters.")
    print(f"Candidate parameters: {report['candidate_parameters']:,}.")
    print("Backbone features match; mapped head/decoder match on identical features. Full-model outputs differ.")
    print(f"Initialization: {args.output.resolve()}")
    print(f"Manifest: {manifest.resolve()}")
    print("Train this .pt with resume=False; do not replace it with pretrained=yolo11n-seg.pt.")


if __name__ == "__main__":
    main()
