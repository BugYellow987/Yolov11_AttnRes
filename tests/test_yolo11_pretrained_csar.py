# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Verify head remapping and preservation of pretrained behavior without downloading weights."""

from pathlib import Path

import pytest
import torch

from tools.prepare_yolo11_pretrained_csar import MODEL_CFG, initialize_candidate
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import YAML


ROOT = Path(__file__).resolve().parents[1]
STOCK_CFG = ROOT / "ultralytics/cfg/models/11/yolo11-seg.yaml"


def test_candidate_preserves_stock_backbone_and_neck():
    stock, candidate = YAML.load(STOCK_CFG), YAML.load(MODEL_CFG)
    assert candidate["backbone"] == stock["backbone"]
    assert candidate["head"][:12] == stock["head"][:12]
    assert candidate["head"][-1] == [[23, 24, 25], 1, "Segment", ["nc", 32, 256]]


def test_transfer_preserves_predictions_and_residuals_can_learn():
    source = SegmentationModel(STOCK_CFG, nc=8, verbose=False).eval()
    destination = SegmentationModel(MODEL_CFG, nc=8, verbose=False).eval()
    report = initialize_candidate(source, destination)
    assert report["copied_tensors"] == report["source_tensors"]
    for key, value in source.model[-1].state_dict().items():
        assert torch.equal(value, destination.model[-1].state_dict()[key])

    image = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        expected, _ = source(image)
        actual, _ = destination(image)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    assert destination.stride.tolist() == [8.0, 16.0, 32.0]

    for module in destination.model[23:26]:
        channels = [projection.conv.in_channels for projection in module.k]
        features = [torch.randn(2, channel, 8 // (2**index), 8 // (2**index)) for index, channel in enumerate(channels)]
        refined = module(features)
        torch.testing.assert_close(refined, features[module.target])
        refined.square().mean().backward()
        assert module.proj.bn.weight.grad is not None
        assert torch.isfinite(module.proj.bn.weight.grad).all()
        assert module.proj.bn.weight.grad.abs().sum() > 0


def test_standard_rebuild_preserves_remapped_head_and_identity_scales():
    source = SegmentationModel(STOCK_CFG, nc=80, verbose=False)
    prepared = SegmentationModel(MODEL_CFG, nc=80, verbose=False)
    initialize_candidate(source, prepared)
    # Mirrors SegmentationTrainer.get_model(weights=prepared) after dataset nc override.
    training = SegmentationModel(MODEL_CFG, nc=8, verbose=False)
    training.load(prepared, verbose=False)
    for branch in ("cv2", "cv4", "proto"):
        expected = getattr(prepared.model[-1], branch).state_dict()
        actual = getattr(training.model[-1], branch).state_dict()
        assert expected.keys() == actual.keys()
        assert all(torch.equal(actual[key], value) for key, value in expected.items())
    for module in training.model[23:26]:
        assert torch.count_nonzero(module.proj.bn.weight) == 0
        assert torch.count_nonzero(module.proj.bn.bias) == 0


def test_transfer_rejects_incompatible_source():
    source = SegmentationModel(STOCK_CFG, nc=80, verbose=False)
    destination = SegmentationModel(MODEL_CFG, nc=8, verbose=False)
    with pytest.raises(ValueError, match="class count"):
        initialize_candidate(source, destination)
