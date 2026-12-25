# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Check pretrained compatibility, depth routing, and normal trainer/checkpoint behavior."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from tools.check_yolo11_attnres_pretrained import MODEL_CFG, build_candidate, initialize_candidate
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import C3k2, C3k2AttnRes, SPPF
from ultralytics.nn.modules.block import _PretrainedAttentionResiduals2d
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import ModelEMA


ROOT = Path(__file__).resolve().parents[1]
STOCK_CFG = ROOT / "ultralytics/cfg/models/11/yolo11-seg.yaml"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    """Keep small CPU model tests inexpensive and restore the caller's thread count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def stock_config(nc=8, cv1_act=True):
    """Represent the original YOLO11 SPPF activation explicitly in the local parser."""
    config = deepcopy(YAML.load(STOCK_CFG))
    config["scale"] = "n"
    config["nc"] = nc
    config["backbone"][9][3] = [1024, 5, 3, False, cv1_act]
    return config


@pytest.mark.parametrize("c3k,n,e", [(False, 1, 0.25), (False, 3, 0.5), (True, 1, 0.5), (True, 2, 0.5)])
@pytest.mark.parametrize("training", [False, True])
def test_original_tensors_and_initial_function_are_preserved(c3k, n, e, training):
    source = C3k2(32, 64, n=n, c3k=c3k, e=e)
    candidate = C3k2AttnRes(32, 64, n=n, c3k=c3k, e=e)
    expected_state = source.state_dict()
    copied = candidate.load_state_dict(expected_state, strict=False)
    assert copied.missing_keys and all(key.startswith("attn_res.") for key in copied.missing_keys)
    assert not copied.unexpected_keys
    for key, value in expected_state.items():
        assert value.shape == candidate.state_dict()[key].shape
        assert torch.equal(value, candidate.state_dict()[key])
    source.train(training)
    candidate.train(training)
    image = torch.randn(2, 32, 12, 16)
    with torch.no_grad():
        torch.testing.assert_close(candidate(image), source(image), rtol=0, atol=0)
    # BN statistics must also follow the same computation in training mode.
    for key, value in source.state_dict().items():
        assert torch.equal(value, candidate.state_dict()[key])
    candidate.eval()
    with torch.no_grad():
        torch.testing.assert_close(candidate.forward_split(image), candidate(image), rtol=0, atol=0)


@pytest.mark.parametrize("c3k", [False, True])
def test_gains_then_queries_can_learn(c3k):
    model = C3k2AttnRes(32, 64, n=2, c3k=c3k).eval()
    image = torch.randn(2, 32, 8, 10)
    routers = [module for module in model.modules() if isinstance(module, _PretrainedAttentionResiduals2d)]
    model(image).square().mean().backward()
    assert all(router.gain.grad is not None and torch.isfinite(router.gain.grad) for router in routers)
    assert any(router.gain.grad.abs() > 0 for router in routers)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for router in routers:
            router.gain.fill_(0.1)
    model(image).square().mean().backward()
    assert all(router.query.grad is not None and torch.isfinite(router.query.grad).all() for router in routers)
    assert any(router.query.grad.abs().sum() > 0 for router in routers)


def test_depth_router_uses_raw_updates_and_normalized_attention():
    router = _PretrainedAttentionResiduals2d(2)
    sources = [torch.full((1, 2, 2, 3), value) for value in (1.0, 2.0, 6.0)]
    original = sum(sources)
    torch.testing.assert_close(router(original, sources), original, rtol=0, atol=0)
    with torch.no_grad():
        router.gain.fill_(1)
    # Zero query gives their mean, not a second sum of cumulative residual states.
    torch.testing.assert_close(router(original, sources), original / 3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_depth_router_low_precision_statistics_are_finite(dtype):
    router = _PretrainedAttentionResiduals2d(4, init_gain=0.1).to(dtype=dtype)
    sources = [torch.full((1, 4, 3, 5), value, dtype=dtype, requires_grad=True) for value in (1000.0, -500.0)]
    output = router(sources[0] + sources[1], sources)
    assert output.dtype == dtype and torch.isfinite(output).all()
    # Keep the true gradient representable in FP16; an unscaled squared loss at
    # this magnitude can overflow half-precision parameter gradients by itself.
    output.float().mean().backward()
    assert all(source.grad is not None and torch.isfinite(source.grad).all() for source in sources)
    assert torch.isfinite(router.query.grad).all()


@pytest.mark.parametrize("c3k", [False, True])
def test_no_shortcut_path_stays_unchanged_without_unused_attention(c3k):
    source = C3k2(32, 64, n=2, c3k=c3k, shortcut=False).eval()
    candidate = C3k2AttnRes(32, 64, n=2, c3k=c3k, shortcut=False).eval()
    candidate.load_state_dict(source.state_dict(), strict=True)
    image = torch.rand(1, 32, 8, 10)
    with torch.no_grad():
        torch.testing.assert_close(candidate(image), source(image), rtol=0, atol=0)


def test_parser_preserves_yolo11_classifier_even_if_every_c3k2_is_replaced():
    source = SegmentationModel(stock_config(), verbose=False)
    config = stock_config()
    for row in config["backbone"] + config["head"]:
        if row[2] == "C3k2":
            row[2] = "C3k2AttnRes"
    candidate = SegmentationModel(config, verbose=False)
    for key, value in source.state_dict().items():
        assert key in candidate.state_dict() and candidate.state_dict()[key].shape == value.shape
    assert candidate.model[-1].legacy is False
    assert candidate.stride.tolist() == [8.0, 16.0, 32.0]


@pytest.mark.parametrize("cv1_act", [False, True])
def test_full_model_transfer_matches_predictions_and_prototypes(cv1_act):
    source = SegmentationModel(stock_config(cv1_act=cv1_act), verbose=False).eval()
    candidate, report = build_candidate(source)
    candidate.eval()
    assert report["copied_tensors"] == len(source.state_dict())
    assert report["new_tensors"] > 0
    assert candidate.yaml["backbone"][9][3][-1] is cv1_act
    image = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        expected, _ = source(image)
        actual, _ = candidate(image)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_training_backward_ema_and_serialization(tmp_path):
    model = SegmentationModel(MODEL_CFG, nc=3, verbose=False)
    model.args = get_cfg(overrides={"overlap_mask": False})
    masks = torch.zeros(2, 16, 16)
    masks[0, 3:10, 2:9] = 1
    masks[1, 7:14, 7:14] = 1
    batch = {
        "img": torch.rand(1, 3, 64, 64),
        "batch_idx": torch.tensor([0.0, 0.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.35, 0.40, 0.45, 0.45], [0.65, 0.65, 0.45, 0.45]]),
        "masks": masks,
    }
    loss, _ = model.loss(batch)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert all(parameter.grad is not None for name, parameter in model.named_parameters() if ".attn_res." in name)
    ModelEMA(model)
    copied = deepcopy(model).eval()
    path = tmp_path / "attnres.pt"
    torch.save(copied, path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        expected, _ = copied(batch["img"])
        actual, _ = restored(batch["img"])
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def test_dataset_class_rebuild_keeps_original_box_and_mask_weights():
    source = SegmentationModel(stock_config(nc=80), verbose=False)
    prepared, _ = build_candidate(source)
    rebuilt = SegmentationModel(deepcopy(prepared.yaml), nc=8, verbose=False)
    rebuilt.load(prepared, verbose=False)
    for branch in ("cv2", "cv4", "proto"):
        expected = getattr(prepared.model[-1], branch).state_dict()
        actual = getattr(rebuilt.model[-1], branch).state_dict()
        assert all(torch.equal(value, actual[key]) for key, value in expected.items())
    assert all(parameter.item() == 0 for name, parameter in rebuilt.named_parameters() if name.endswith(".gain"))


def test_sppf_activation_is_opt_in_and_other_models_keep_their_default():
    assert isinstance(SPPF(32, 32).cv1.act, nn.Identity)
    assert isinstance(SPPF(32, 32, cv1_act=True).cv1.act, nn.SiLU)


def test_attention_option_rejects_a_different_transform_graph():
    with pytest.raises(ValueError, match="attn=False"):
        C3k2AttnRes(32, 64, attn=True)


def test_old_attention_residuals_arguments_are_not_silently_misinterpreted():
    with pytest.raises(ValueError, match="c3k must be False or True"):
        C3k2AttnRes(32, 64, c3k=0.25)


def test_audit_rejects_mismatched_class_count():
    source = SegmentationModel(stock_config(nc=80), verbose=False)
    candidate = SegmentationModel(MODEL_CFG, nc=8, verbose=False)
    with pytest.raises(ValueError, match="class count"):
        initialize_candidate(source, candidate)
