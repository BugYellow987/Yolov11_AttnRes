"""Expose GSD-DETR through this repository's existing detection dataset and NMS-free output interfaces."""

from copy import copy
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from ultralytics.data import YOLODataset
from ultralytics.models.rtdetr import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.nn.tasks import BaseModel, yaml_model_load
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.torch_utils import unwrap_model

from .loss import criterion
from .model import Config, GSDDETRNet
from .val import GSDValidator, paper_metrics

DEFAULT_CFG = Path(__file__).resolve().parents[2] / "cfg/models/rt-detr/gsd-detr-r50.yaml"

# Table II and section III-A. The paper specifies MixUp, but not its probability.
TRAIN_DEFAULTS = {
    "epochs": 120,
    "batch": 32,
    "nbs": 32,
    "imgsz": 640,
    "optimizer": "AdamW",
    "lr0": 2e-4,
    "weight_decay": 1e-4,
    "mosaic": 1.0,
    "mixup": 0.1,
    "warmup_bias_lr": 0.0,
}


def format_detections(logits, boxes):
    """Pack normalized [cx, cy, w, h, score, class] in descending score order, without NMS."""
    scores, labels = logits.softmax(-1)[..., :-1].max(-1, keepdim=True)
    detections = torch.cat((boxes, scores, labels.to(boxes.dtype)), dim=-1)
    return detections.gather(1, scores.argsort(dim=1, descending=True).expand_as(detections))


class GSDDetectionModel(BaseModel):
    """Connect the GSD network and the Hungarian criterion to Ultralytics batches."""

    def __init__(self, cfg=DEFAULT_CFG, ch=3, nc=None, verbose=False, initialize_backbone=True):
        super().__init__()
        if ch != 3:
            raise ValueError("GSD-DETR expects RGB input")
        self.yaml = dict(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        self.nc = self.yaml["nc"] if nc is None else nc
        self.yaml.update(nc=self.nc, channels=ch)
        self.names = {i: str(i) for i in range(self.nc)}
        self.stride = torch.tensor([8, 16, 32])
        config = Config(classes=self.nc, **self.yaml["architecture"])
        weights = self.yaml.get("backbone_weights") if initialize_backbone else None
        self.model = nn.Sequential(GSDDETRNet(config, weights, self.yaml.get("checkpoint_encoder", False)))
        self.criterion = self.init_criterion()

    def init_criterion(self):
        return criterion

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        output = self.model(x)
        if self.training:
            return output
        return format_detections(*output), output

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:  # strip_optimizer clears it in saved checkpoints.
            self.criterion = self.init_criterion()
        images = batch["img"]
        if preds is None:
            preds = self.predict(images)
        if not self.training:
            # Validation computes detection loss only on the final layer, without a teacher.
            preds = ([preds[1]], images.new_zeros((), dtype=torch.float32))
        rows = torch.cat((batch["cls"].reshape(-1, 1), batch["bboxes"]), dim=1).to(images.device).float()
        indices = batch["batch_idx"].reshape(-1).to(images.device)
        targets = [rows[indices == i] for i in range(len(images))]
        with torch.autocast(images.device.type, enabled=False):
            return self.criterion(preds, targets, totals=batch.get("gsd_totals"), **self.yaml.get("loss", {}))


class GSDDataset(RTDETRDataset):
    """Keep RT-DETR's square image loading and crop both Mosaic and MixUp inputs to imgsz."""

    def build_transforms(self, hyp=None):
        if self.augment:
            # The standard affine transform sets the target canvas before MixUp combines samples.
            return YOLODataset.build_transforms(self, hyp)
        return super().build_transforms(hyp)


def split_batch(batch, size, queries, device):
    """Split a CPU detection batch, preserving global denominators even with empty or crowded images."""
    n = len(batch["img"])
    index = batch["batch_idx"].long().reshape(-1)
    pairs = torch.bincount(index, minlength=n).clamp_max(queries).sum().item()
    totals = (n, pairs)
    if dist.is_initialized():
        counts = torch.tensor(totals, device=device)
        dist.all_reduce(counts)
        totals = tuple(counts.tolist())
    for start in range(0, n, size):
        end = min(n, start + size)
        selected = (index >= start) & (index < end)
        yield {
            "img": batch["img"][start:end],
            "batch_idx": index[selected] - start,
            "cls": batch["cls"][selected],
            "bboxes": batch["bboxes"][selected],
            "gsd_totals": totals,
        }


class GSDTrainer(RTDETRTrainer):
    """Bind the existing dataset/validator to GSD-DETR's model and four loss components."""

    dataset_class = GSDDataset

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        if cfg is None:
            cfg = {**DEFAULT_CFG_DICT, **TRAIN_DEFAULTS}
        super().__init__(cfg, overrides or {}, _callbacks)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Collate one optimizer update on CPU. Only a physical microbatch is transferred at a time."""
        if mode == "train":
            batch_size = max(batch_size, self.args.nbs // max(1, self.world_size))
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def _train_batch(self, batch):
        """Backpropagate each contribution separately and clip/step once per logical batch."""
        self.accumulate = 1  # The loader already groups the update, including during warmup.
        size = self.batch_size // max(1, self.world_size)
        if len(batch["img"]) <= size and self.world_size <= 1:
            return super()._train_batch(batch)
        queries = unwrap_model(self.model).model[0].query.num_embeddings
        total, items = 0.0, 0.0
        for part in split_batch(batch, size, queries, self.device):
            _, loss, components = super()._train_batch(part)
            total = total + loss.detach()
            items = items + components
        if self.world_size > 1:
            dist.all_reduce(items)
        return batch, total, items

    def build_optimizer(self, model, name="AdamW", lr=2e-4, momentum=0.9, decay=1e-4, iterations=1e5):
        """Use the logical batch for decay and give ResNet half the base LR before scheduler setup."""
        if hasattr(self, "batch_size"):
            # BaseTrainer scales by round(nbs / batch) * batch, which can differ from our loader size.
            decay = self.args.weight_decay * max(self.batch_size, self.args.nbs) / self.args.nbs
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        backbone = set(unwrap_model(model).model[0].backbone.parameters())
        for group in list(optimizer.param_groups):
            params = [p for p in group["params"] if p in backbone]
            if not params:
                continue
            group["params"] = [p for p in group["params"] if p not in backbone]
            optimizer.add_param_group({**group, "params": params, "lr": group["lr"] * 0.5})
        return optimizer

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Preserve the original geometry and FFN when rebuilding an older checkpoint for training."""
        if isinstance(cfg, dict) and weights is not None and isinstance(weights, GSDDetectionModel):
            old = weights.model[0]
            arch = dict(cfg["architecture"])
            arch.setdefault("geometry_layout", "figure3" if hasattr(old.dual, "magnitude_proj") else "concat")
            arch.setdefault("ffn", old.encoder[0].ffn[0].out_features)
            cfg = {**cfg, "architecture": arch}
        model = GSDDetectionModel(
            cfg or DEFAULT_CFG, ch=self.data["channels"], nc=self.data["nc"], initialize_backbone=weights is None
        )
        if weights is not None:
            model.load(weights, verbose=verbose)
        return model

    def get_validator(self):
        weighting = unwrap_model(self.model).yaml.get("loss", {}).get("weighting", "dmp")
        cls_name = "cls_loss" if weighting == "none" else f"{weighting}_loss"
        self.loss_names = cls_name, "l1_loss", "giou_loss", "saliency_loss"
        return GSDValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def save_metrics(self, metrics):
        """Keep CSV columns stable when validation is skipped or a pre-metrics run is resumed."""
        if not hasattr(self, "_gsd_columns"):
            if self.csv.exists():
                with self.csv.open(encoding="utf-8") as stream:
                    self._gsd_columns = next(stream).rstrip().split(",")[2:]
            else:
                self._gsd_columns = list(metrics)
                self._gsd_columns.extend(k for k in paper_metrics([], self.data["names"]) if k not in metrics)
        super().save_metrics({key: metrics.get(key, -1.0) for key in self._gsd_columns})


class GSDDETR(RTDETR):
    """Ultralytics entry point. Only data handling and result formatting are shared with RT-DETR."""

    def __init__(self, model=DEFAULT_CFG):
        super().__init__(str(model))

    @property
    def task_map(self):
        mapping = super().task_map
        mapping["detect"].update(model=GSDDetectionModel, trainer=GSDTrainer, validator=GSDValidator)
        return mapping
