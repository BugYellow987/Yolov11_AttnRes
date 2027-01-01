"""Native-image bounding-box AP for custom GSD datasets with non-crowd YOLO labels."""

import numpy as np
import torch
import torch.distributed as dist

from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.metrics import DetMetrics

# COCO bbox convention: inclusive endpoints, 100 detections per class and image.
AREAS = {"all": (0, 1e10), "small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, 1e10)}
IOU = np.linspace(0.5, 0.95, 10)


def _area(boxes):
    return np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)


def _matches(pred, gt, limits):
    """Return per-threshold TP (1), FP (0), or ignored (-1) in descending score order."""
    low, high = limits
    area, target_area = _area(pred), _area(gt)
    ignored = (target_area < low) | (target_area > high)
    outside = (area < low) | (area > high)
    result = np.broadcast_to(-outside.astype(np.int8)[:, None], (len(pred), len(IOU))).copy()
    lt = np.maximum(pred[:, None, :2], gt[None, :, :2])
    rb = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(rb - lt, 0).prod(-1)
    ious = intersection / np.maximum(area[:, None] + target_area - intersection, 1e-12)
    used = np.zeros((len(IOU), len(gt)), dtype=bool)
    for i in np.flatnonzero((ious >= IOU[0]).any(1)):
        assigned = np.zeros(len(IOU), dtype=bool)
        # Prefer an in-range GT, even when an ignored GT has a higher IoU.
        for j in sorted(np.flatnonzero(ious[i] >= IOU[0]), key=lambda j: (ignored[j], -ious[i, j], -j)):
            take = (ious[i, j] >= IOU) & ~used[:, j]
            take &= ~assigned
            result[i, take] = -1 if ignored[j] else 1
            used[take, j] = True
            assigned |= take
    return int((~ignored).sum()), result


def _average_precision(scores, matches, count):
    """101-point interpolated AP at each IoU threshold. Missing GT is excluded, missed GT scores zero."""
    if not count:
        return None
    matches = matches[np.argsort(-scores, kind="stable")]
    tp, fp = (matches == 1).cumsum(0), (matches == 0).cumsum(0)
    precision = tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    precision = np.vstack((precision, np.zeros(len(IOU))))
    recall_grid = np.linspace(0, 1, 101)
    return np.array([precision[np.searchsorted(tp[:, k] / count, recall_grid), k].mean() for k in range(len(IOU))])


def paper_metrics(records, names):
    """Calculate macro AP, AP50, AP75, size AP and per-class AP independently of trainer fitness."""
    grouped = {cls: [] for cls in names}
    for pred, gt in records:
        for cls in np.union1d(pred[:, 5], gt[:, 4]).astype(int):
            detections = pred[pred[:, 5] == cls]
            order = np.argsort(-detections[:, 4], kind="stable")[:100]
            grouped[cls].append((detections[order], gt[gt[:, 4] == cls, :4]))
    output = {}
    for label, limits in AREAS.items():
        valid = []
        for cls, name in names.items():
            scores, flags, count = [], [], 0
            for detections, targets in grouped[cls]:
                n, matched = _matches(detections[:, :4], targets, limits)
                count += n
                scores.append(detections[:, 4])
                flags.append(matched)
            ap = _average_precision(np.concatenate(scores), np.concatenate(flags), count) if count else None
            if ap is not None:
                valid.append(ap)
            if label == "all":
                key = f"gsd/AP_{cls}_{name}".replace(",", "_").replace("\n", "_").replace("\r", "_")
                output[key] = float(ap.mean()) if ap is not None else -1.0
        mean = np.mean(valid, axis=0) if valid else np.full(len(IOU), -1.0)
        if label == "all":
            output.update({"gsd/AP": float(mean.mean()), "gsd/AP50": float(mean[0]), "gsd/AP75": float(mean[5])})
        else:
            output[f"gsd/AP_{label}"] = float(mean.mean())
    return output


class GSDMetrics(DetMetrics):
    """Expose extra metrics via both train CSV and model.val().results_dict."""

    def __init__(self):
        super().__init__()
        self.paper = {}

    @property
    def results_dict(self):
        return {**super().results_dict, **self.paper}


class GSDValidator(RTDETRValidator):
    """Keep RT-DETR's NMS-free evaluation and add native-space per-class and size AP."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics = GSDMetrics()

    def init_metrics(self, model):
        super().init_metrics(model)
        self.records = []
        self.metrics.paper = {}

    def _process_batch(self, preds, batch):
        # RT-DETR stretches the image without letterboxing. Undo both axes before measuring area.
        h, w = batch["ori_shape"]
        ih, iw = batch["imgsz"]
        scale = np.array([w / iw, h / ih, w / iw, h / ih])
        pred = torch.cat((preds["bboxes"], preds["conf"][:, None], preds["cls"][:, None]), 1)
        gt = torch.cat((batch["bboxes"], batch["cls"][:, None]), 1)
        pred, gt = pred.cpu().numpy().astype(float), gt.cpu().numpy().astype(float)
        pred[:, :4] *= scale
        gt[:, :4] *= scale
        self.records.append((pred, gt))
        return super()._process_batch(preds, batch)

    def gather_stats(self):
        super().gather_stats()
        if RANK != -1:
            gathered = [None] * dist.get_world_size() if RANK == 0 else None
            dist.gather_object(self.records, gathered, dst=0)
            self.records = [r for records in gathered for r in records] if RANK == 0 else []

    def get_stats(self):
        self.metrics.paper = paper_metrics(self.records, self.names)
        self.records.clear()
        LOGGER.info("GSD " + "  ".join(f"{k[4:]}={v:.4f}" for k, v in self.metrics.paper.items()))
        return super().get_stats()
