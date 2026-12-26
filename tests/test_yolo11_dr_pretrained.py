# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Verify complete YOLO11 weight continuation and trainable five-scale damage refinements."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tools.prepare_yolo11_dr_pretrained import BRANCH_MAP, MODEL_CFG, build_candidate, inherited_predictions
from tools.prepare_yolo11_dr_pretrained import initialize_candidate, remap_source_key
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import C3k2, Conv, FSNetShuffle
from ultralytics.nn.modules import C3k2AttnResShuffle, CSARPretrained, FSNetShufflePretrained, IIMStemPretrained
from ultralytics.nn.modules import MSATMultiLabelPretrained, Segment26MultiLabelPretrained
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import YAML
from ultralytics.utils.loss import v8MultiLabelSegmentationLoss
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


def overlapping_batch():
    masks = torch.zeros(2, 32, 32)
    masks[0, 6:23, 5:21] = 1
    masks[1, 12:29, 12:27] = 1
    return {
        "img": torch.rand(1, 3, 128, 128),
        "batch_idx": torch.tensor([0.0, 0.0]),
        "cls": torch.tensor([[2.0], [5.0]]),
        "bboxes": torch.tensor([[0.40625, 0.453125, 0.5, 0.53125], [0.609375, 0.640625, 0.46875, 0.53125]]),
        "masks": masks,
        "heatmaps": torch.zeros(1, 8, 32, 32),
        "seedmaps": torch.zeros(1, 8, 32, 32),
    }


def test_graph_keeps_stock_pan_and_all_original_damage_mechanisms(source_model):
    model, report = build_candidate(source_model)
    assert len(model.model) == 55
    assert sum(type(module) is C3k2AttnResShuffle for module in model.modules()) == 4
    assert sum(type(module) is CSARPretrained for module in model.modules()) == 10
    assert sum(type(module) is FSNetShufflePretrained for module in model.modules()) == 9
    assert sum(type(module) is MSATMultiLabelPretrained for module in model.modules()) == 5
    assert type(model.model[0]) is IIMStemPretrained
    assert type(model.model[-1]) is Segment26MultiLabelPretrained
    assert model.model[-1].legacy is False
    assert model.stride.tolist() == [8.0, 4.0, 16.0, 32.0, 64.0]
    assert report["copied_source_tensors"] == len(source_model.state_dict())
    assert len(set(report["mapping"].values())) == len(report["mapping"])
    for key, value in source_model.state_dict().items():
        assert torch.equal(value, model.state_dict()[remap_source_key(key)])
    for index in (13, 16, 17, 19, 20, 22):
        assert type(model.model[index]) is type(source_model.model[index])


@pytest.mark.parametrize("size", [(128, 128), (128, 192)])
def test_inherited_predictions_and_prototypes_are_preserved(source_model, size):
    candidate, _ = build_candidate(source_model)
    candidate.eval()
    image = torch.rand(1, 3, *size)
    with torch.no_grad():
        expected = source_model(image)
        actual = candidate(image)
    torch.testing.assert_close(inherited_predictions(actual), expected[0][0], rtol=0, atol=0)
    torch.testing.assert_close(actual[0][1], expected[0][1], rtol=0, atol=0)
    assert actual[0][0].shape[-1] > expected[0][0].shape[-1]
    assert [tuple(logits.shape[-2:]) for logits in actual[1]["multilabel_logits"]] == [
        (size[0] // stride, size[1] // stride) for stride in (8, 4, 16, 32, 64)
    ]


def test_head_mapping_is_by_stride_not_positional_index():
    assert BRANCH_MAP == {0: 0, 1: 2, 2: 3}
    assert remap_source_key("model.23.cv2.1.0.conv.weight") == "model.54.cv2.2.0.conv.weight"
    assert remap_source_key("model.23.cv4.2.2.bias") == "model.54.cv4.3.2.bias"
    assert remap_source_key("model.23.proto.cv1.conv.weight") == "model.54.proto.cv1.conv.weight"
    assert remap_source_key("model.13.cv1.conv.weight") == "model.13.cv1.conv.weight"


def test_rgb_stem_keeps_full_width_and_black_input_is_finite():
    original = Conv(3, 16, 3, 2).eval()
    stem = IIMStemPretrained(3, 16).eval()
    stem.load_state_dict(original.state_dict(), strict=False)
    image = torch.rand(2, 3, 31, 35)
    with torch.no_grad():
        torch.testing.assert_close(stem(image), original(image), rtol=0, atol=0)
        assert torch.isfinite(stem(torch.zeros_like(image))).all()
        stem.iim_gain.fill_(0.2)
        assert not torch.equal(stem(image), original(image))
    assert stem.conv.out_channels == 16


@pytest.mark.parametrize("c3k", [False, True])
def test_block_keeps_all_c3k2_tensors_without_compressing_channels(c3k):
    original = C3k2(32, 64, n=2, c3k=c3k).eval()
    block = C3k2AttnResShuffle(32, 64, n=2, c3k=c3k).eval()
    block.load_state_dict(original.state_dict(), strict=False)
    for key, value in original.state_dict().items():
        assert torch.equal(value, block.state_dict()[key])
    image = torch.rand(2, 32, 12, 16)
    with torch.no_grad():
        torch.testing.assert_close(block(image), original(image), rtol=0, atol=0)
        torch.testing.assert_close(block.forward_split(image), block(image), rtol=0, atol=0)


def test_shuffle_transition_retains_its_original_fusion():
    module = FSNetShufflePretrained([8, 16], 16, target=1).eval()
    original = FSNetShuffle([8, 16], 16, target=1).eval()
    original.load_state_dict({key: value for key, value in module.state_dict().items() if key != "shuffle_gain"})
    features = [torch.randn(2, 8, 16, 20), torch.randn(2, 16, 8, 10)]
    with torch.no_grad():
        torch.testing.assert_close(module(features), features[1], rtol=0, atol=0)
        module.shuffle_gain.fill_(1)
        torch.testing.assert_close(module(features), original(features))


def test_msat_auxiliary_heads_can_learn_with_identity_feature_output():
    module = MSATMultiLabelPretrained([8, 8, 8], 8, 3, num_heads=2, target=1, window_size=4).eval()
    features = [torch.randn(2, 8, side, side) for side in (16, 8, 4)]
    feature, logits = module(features)
    torch.testing.assert_close(feature, features[1], rtol=0, atol=0)
    (feature.square().mean() + logits.square().mean()).backward()
    assert module.multi_label_head.class_queries.grad.abs().sum() > 0
    assert torch.isfinite(module.state_layer.qkv.weight.grad).all()
    assert module.output_scale.grad is not None


def test_two_training_steps_open_new_paths_and_preserve_multi_hot_targets(source_model):
    model, _ = build_candidate(source_model)
    model.args = get_cfg(overrides={"overlap_mask": False})
    model.train()
    batch = overlapping_batch()
    criterion = model.init_criterion()
    assert isinstance(criterion, v8MultiLabelSegmentationLoss)
    target = criterion.build_multilabel_target(batch, 1, (32, 32), torch.float32)
    assert target[0, 2, 15, 15] == 1 and target[0, 5, 15, 15] == 1
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss, items = model.loss(batch)
        assert torch.isfinite(loss).all() and items[4] > 0
        loss.sum().backward()
        assert model.model[0].iim_gain.grad is not None
        optimizer.step()
    csar_modules = [module for module in model.modules() if type(module) is CSARPretrained]
    msat_modules = [module for module in model.modules() if type(module) is MSATMultiLabelPretrained]
    assert any(module.q.conv.weight.grad.abs().sum() > 0 for module in csar_modules)
    assert all(module.multi_label_head.class_queries.grad.abs().sum() > 0 for module in msat_modules)
    assert model.model[0].iim.weight.grad is not None and torch.isfinite(model.model[0].iim.weight.grad).all()
    assert model.model[-1].proto.fusion_gain.grad is not None
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    ema = ModelEMA(model)
    deepcopy(model)
    with torch.no_grad():
        predictions = ema.ema(batch["img"])
        validation_loss, _ = ema.ema.loss(batch, predictions)
    assert torch.isfinite(validation_loss).all()


def test_overlap_requirement_is_retained():
    model = SegmentationModel(MODEL_CFG, nc=8, verbose=False)
    model.args = get_cfg(overrides={"overlap_mask": True})
    with pytest.raises(ValueError, match="overlap_mask=False"):
        model.init_criterion()


def test_normal_class_count_rebuild_keeps_backbone_and_mask_decoder():
    source = SegmentationModel(STOCK_CFG, nc=80, verbose=False)
    prepared, report = build_candidate(source)
    rebuilt = SegmentationModel(deepcopy(prepared.yaml), nc=8, verbose=False)
    rebuilt.load(prepared, verbose=False)
    for key, value in source.state_dict().items():
        if not key.startswith("model.23."):
            assert torch.equal(value, rebuilt.state_dict()[key])
    for branch in ("cv2", "cv4"):
        expected = getattr(prepared.model[-1], branch).state_dict()
        actual = getattr(rebuilt.model[-1], branch).state_dict()
        assert all(torch.equal(value, actual[key]) for key, value in expected.items())
    for branch in ("cv1", "cv2", "cv3", "upsample"):
        expected = getattr(prepared.model[-1].proto, branch).state_dict()
        actual = getattr(rebuilt.model[-1].proto, branch).state_dict()
        assert all(torch.equal(value, actual[key]) for key, value in expected.items())
    assert report["copied_source_tensors"] == report["source_tensors"]
    assert rebuilt.model[0].iim_gain.item() == 0
    assert rebuilt.model[-1].proto.fusion_gain.item() == 0


def test_serialization_and_fusion_preserve_active_new_branches(source_model, tmp_path):
    model, _ = build_candidate(source_model)
    model.eval()
    with torch.no_grad():
        model.model[0].iim_gain.fill_(0.2)
        for module in model.modules():
            if type(module) is FSNetShufflePretrained:
                module.shuffle_gain.fill_(0.1)
            elif type(module) is CSARPretrained:
                module.proj.bn.weight.fill_(0.1)
            elif type(module) is MSATMultiLabelPretrained:
                module.output_scale.fill_(0.1)
        model.model[-1].proto.fusion_gain.fill_(0.1)
    image = torch.rand(1, 3, 128, 192)
    with torch.no_grad():
        expected = model(image)
    saved = tmp_path / "dr-model.pt"
    torch.save(model, saved)
    restored = torch.load(saved, map_location="cpu", weights_only=False)
    with torch.no_grad():
        actual = restored(image)
    torch.testing.assert_close(actual[0][0], expected[0][0])
    torch.testing.assert_close(actual[0][1], expected[0][1])
    fused = deepcopy(model).fuse(verbose=False)
    with torch.no_grad():
        actual = fused(image)
    torch.testing.assert_close(actual[0][0], expected[0][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual[0][1], expected[0][1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("factory", [
    lambda: FSNetShufflePretrained([8, 16], 8, target=1),
    lambda: CSARPretrained([8, 16], 8, target=1),
    lambda: MSATMultiLabelPretrained([8, 16], 8, 3, target=1),
])
def test_nonidentity_shortcuts_are_rejected(factory):
    with pytest.raises(ValueError):
        factory()


def test_original_0911_model_graph_is_kept_separate():
    original = YAML.load(ROOT / "ultralytics/cfg/models/11_myself/yolo11-10csar-dr-msat-0911.yaml")
    rows = original["backbone"] + original["head"]
    assert len(rows) == 47
    assert rows[0][2] == "IIMStem"
    assert rows[-1][2] == "Segment26MultiLabel"
    assert all("Pretrained" not in row[2] for row in rows)
