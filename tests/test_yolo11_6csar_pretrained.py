# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Test maximal meaningful transfer into the requested compact six-CSAR graph."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from tools.prepare_yolo11_6csar_pretrained import BODY_MAP, MODEL_CFG, REMOVED_PAN
from tools.prepare_yolo11_6csar_pretrained import build_candidate, remap_source_key, validate_continuation
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import C3k2, CSARLitePretrained, FSNetShufflePretrained, MSAT, Segment26LitePretrained
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.torch_utils import ModelEMA


ROOT = Path(__file__).resolve().parents[1]
STOCK_CFG = ROOT / "ultralytics/cfg/models/11/yolo11-seg.yaml"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def source_model():
    return SegmentationModel(STOCK_CFG, nc=8, verbose=False).eval()


def batch_with_overlap():
    masks = torch.zeros(2, 32, 32)
    masks[0, 6:23, 5:21] = 1
    masks[1, 12:29, 12:27] = 1
    semantic = torch.zeros(1, 32, 32, dtype=torch.long)
    semantic[0][masks[0].bool()] = 2
    semantic[0][masks[1].bool()] = 5
    return {
        "img": torch.rand(1, 3, 128, 128), "batch_idx": torch.tensor([0.0, 0.0]),
        "cls": torch.tensor([[2.0], [5.0]]),
        "bboxes": torch.tensor([[.40625, .453125, .5, .53125], [.609375, .640625, .46875, .53125]]),
        "masks": masks, "sem_masks": semantic,
        "heatmaps": torch.zeros(1, 8, 32, 32), "seedmaps": torch.zeros(1, 8, 32, 32),
    }


def test_supplied_topology_is_retained_without_pan_or_msat(source_model):
    model, report = build_candidate(source_model)
    assert len(model.model) == 22
    csar = [module for module in model.model if type(module) is CSARLitePretrained]
    assert len(csar) == 6
    assert [module.f for module in csar] == [[3, 6, 9, 14]] * 3 + [[3, 15, 16, 17]] * 3
    assert [module.target for module in csar] == [1, 2, 3, 1, 2, 3]
    assert sum(type(module) is FSNetShufflePretrained for module in model.model) == 4
    assert not any(type(module) is C3k2 or isinstance(module, nn.Upsample) for module in model.model)
    assert not any(isinstance(module, MSAT) for module in model.modules())
    assert type(model.model[-1]) is Segment26LitePretrained
    assert model.model[-1].f == [18, 2, 19, 20]
    assert model.stride.tolist() == [8.0, 4.0, 16.0, 32.0]
    assert model.model[-1].legacy is False
    assert report["candidate_parameters"] < 5_000_000


def test_retained_tensors_are_complete_and_unused_pan_is_reported(source_model):
    model, report = build_candidate(source_model)
    assert report["copied_source_tensors"] + report["unused_pan_tensors"] == report["source_tensors"]
    assert 0.5 < report["reused_source_parameter_fraction"] < 1
    for key, value in source_model.state_dict().items():
        mapped = remap_source_key(key)
        if mapped is None:
            assert int(key.split(".")[1]) in REMOVED_PAN and key in report["unused"]
        else:
            assert key in report["mapping"]
            assert torch.equal(value, model.state_dict()[mapped])
    assert set(report["mapping"]).isdisjoint(report["unused"])


@pytest.mark.parametrize("shape", [(128, 128), (128, 192)])
def test_backbone_features_and_head_decoder_transfer(source_model, shape):
    model, _ = build_candidate(source_model)
    model.eval()
    report = validate_continuation(source_model, model, torch.rand(1, 3, *shape))
    assert report["backbone_features_match"]
    assert report["mapped_head_and_proto_match_on_identical_features"]
    assert not report["full_model_equivalence_claimed"]


def test_p3_channel_reduction_is_balanced_and_new_attention_starts_at_zero():
    module = CSARLitePretrained([64, 128, 128, 256], 64, target=1).eval()
    weights = module.shortcut.conv.weight[:, :, 0, 0]
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(64))
    assert (weights.sum(dim=0) > 0).all()
    features = [torch.rand(2, channels, side, side) for channels, side in [(64, 32), (128, 16), (128, 8), (256, 4)]]
    with torch.no_grad():
        torch.testing.assert_close(module(features), module.shortcut(features[1]), rtol=0, atol=0)
        module.proj.bn.weight.fill_(0.1)
    module(features).square().mean().backward()
    assert module.q.conv.weight.grad.abs().sum() > 0


def test_matching_width_csar_uses_an_identity_shortcut():
    module = CSARLitePretrained([8, 16, 32], 16, target=1).eval()
    features = [torch.rand(2, channels, side, side) for channels, side in [(8, 16), (16, 8), (32, 4)]]
    assert isinstance(module.shortcut, nn.Identity)
    with torch.no_grad():
        torch.testing.assert_close(module(features), features[1], rtol=0, atol=0)


def test_p2_head_is_preserved_and_prototype_stride_is_four(source_model):
    model, _ = build_candidate(source_model)
    model.eval()
    with torch.no_grad():
        (prediction, proto), raw = model(torch.rand(1, 3, 128, 192))
    assert [tuple(feature.shape[-2:]) for feature in raw["feats"]] == [(16, 24), (32, 48), (8, 12), (4, 6)]
    assert proto.shape == (1, 32, 32, 48)
    assert prediction.shape[-1] == 16 * 24 + 32 * 48 + 8 * 12 + 4 * 6
    assert "multilabel_logits" not in raw


def test_segment26_training_auxiliaries_and_two_steps_learn(source_model):
    model, _ = build_candidate(source_model)
    model.args = get_cfg(overrides={"overlap_mask": False})
    model.train()
    batch = batch_with_overlap()
    assert type(model.init_criterion()) is v8SegmentationLoss
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        predictions = model(batch["img"])
        assert set(predictions["proto"][1]) == {"semantic", "heatmap", "seedmap"}
        loss, items = model.loss(batch, predictions)
        assert loss.shape == (7,) and torch.isfinite(loss).all()
        assert (items[4:] > 0).all()
        loss.sum().backward()
        optimizer.step()
    refinements = [module for module in model.model if type(module) is CSARLitePretrained]
    assert any(module.q.conv.weight.grad.abs().sum() > 0 for module in refinements)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    ema = ModelEMA(model)
    deepcopy(model)
    with torch.no_grad():
        validation = ema.ema(batch["img"])
        loss, _ = ema.ema.loss(batch, validation)
    assert torch.isfinite(loss).all()


def test_nc80_to_nc8_rebuild_preserves_backbone_box_masks_and_decoder():
    source = SegmentationModel(STOCK_CFG, nc=80, verbose=False)
    prepared, _ = build_candidate(source)
    rebuilt = SegmentationModel(deepcopy(prepared.yaml), nc=8, verbose=False)
    rebuilt.load(prepared, verbose=False)
    for key, value in source.state_dict().items():
        if int(key.split(".")[1]) in BODY_MAP:
            assert torch.equal(value, rebuilt.state_dict()[remap_source_key(key)])
    for branch in ("cv2", "cv4"):
        original, copied = getattr(prepared.model[-1], branch), getattr(rebuilt.model[-1], branch)
        assert all(torch.equal(value, copied.state_dict()[key]) for key, value in original.state_dict().items())
    for branch in ("cv1", "cv2", "cv3", "upsample"):
        original, copied = getattr(prepared.model[-1].proto, branch), getattr(rebuilt.model[-1].proto, branch)
        assert all(torch.equal(value, copied.state_dict()[key]) for key, value in original.state_dict().items())


def test_active_fusion_survives_save_reload_and_conv_bn_fuse(source_model, tmp_path):
    model, _ = build_candidate(source_model)
    model.eval()
    with torch.no_grad():
        for module in model.model:
            if type(module) is FSNetShufflePretrained:
                module.shuffle_gain.fill_(0.1)
            elif type(module) is CSARLitePretrained:
                module.proj.bn.weight.fill_(0.1)
        model.model[-1].proto.fusion_gain.fill_(0.1)
    image = torch.rand(1, 3, 128, 192)
    with torch.no_grad():
        expected = model(image)
    path = tmp_path / "six-csar.pt"
    torch.save(model, path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    fused = deepcopy(restored).fuse(verbose=False)
    with torch.no_grad():
        actual = restored(image)
        optimized = fused(image)
    torch.testing.assert_close(actual[0][0], expected[0][0])
    torch.testing.assert_close(actual[0][1], expected[0][1])
    torch.testing.assert_close(optimized[0][0], expected[0][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(optimized[0][1], expected[0][1], rtol=1e-4, atol=1e-4)


def test_shortcut_is_required_for_transfer_initialization():
    with pytest.raises(ValueError, match="shortcut"):
        CSARLitePretrained([8, 8], 8, shortcut=False)
