"""Layer-wise Hungarian assignment and DMP supervision, equations 17–19."""

import math

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou, generalized_box_iou

BACKGROUND_WEIGHT = 0.1


def corners(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


@torch.no_grad()
def dmp_weight(logits, iou, gamma0=0.5, alpha=1.0, beta=1.0):
    """Conditional class entropy, excluding the no-object logit. Do not optimize the weights."""
    classes = logits.shape[-1] - 1
    logp = logits[:, :-1].log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1) / math.log(classes) if classes > 1 else torch.zeros_like(iou)
    quality = iou.clamp(0, 1)
    return quality.pow(gamma0 + alpha * (1 - quality) + beta * entropy.clamp(0, 1))


@torch.no_grad()
def match(logits, boxes, target):
    labels, truth = target[:, 0].long(), target[:, 1:]
    cost = -logits.softmax(-1)[:, labels] + 5 * torch.cdist(boxes, truth, p=1)
    cost -= 2 * generalized_box_iou(corners(boxes), corners(truth))
    return linear_sum_assignment(cost.cpu().numpy())


def layer_loss(logits, boxes, targets, gamma0, alpha, beta, weighting="dmp", totals=None):
    """Sum per-query losses and divide by the effective batch's matching counts."""
    background = logits.size(-1) - 1
    labels = torch.full(logits.shape[:2], background, device=logits.device, dtype=torch.long)
    indices, matched = [], []
    for i, target in enumerate(targets):
        if len(target):
            queries, objects = match(logits[i], boxes[i], target)
            labels[i, queries] = target[objects, 0].long()
            indices.append(torch.as_tensor(queries, device=boxes.device) + i * boxes.shape[1])
            matched.append(target[objects, 1:])
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
    weights = torch.full_like(ce, BACKGROUND_WEIGHT)
    l1 = giou = boxes.sum() * 0.0
    if matched:
        idx, truth = torch.cat(indices), torch.cat(matched)
        pred = boxes.flatten(0, 1)[idx]
        a, b = corners(pred), corners(truth)
        if weighting == "none":
            weights[idx] = 1.0
        else:
            iou = box_iou(a.detach(), b).diag()
            # Section II-D replaces the fixed matchability exponent with the adaptive exponent.
            if weighting == "mal":
                weights[idx] = iou.clamp(0, 1).pow(gamma0)
            else:
                weights[idx] = dmp_weight(logits.flatten(0, 1)[idx], iou, gamma0, alpha, beta)
        l1 = (pred - truth).abs().sum()
        giou = (1 - generalized_box_iou(a, b).diag()).sum()
    # Keep the denominator independent of DMP so low-quality matches remain downweighted.
    images, pairs = totals if totals is not None else (len(targets), sum(len(t) for t in matched))
    norm = pairs + BACKGROUND_WEIGHT * (images * logits.shape[1] - pairs)
    return (ce * weights).sum() / norm, l1 / max(1, pairs), giou / max(1, pairs)


def criterion(output, targets, gamma0=0.5, alpha=1.0, beta=1.0, saliency_weight=0.1, weighting="dmp", totals=None):
    """Compute Eq. 19, optionally contributing to a logical batch of (images, matched pairs)."""
    if weighting not in {"none", "mal", "dmp"}:
        raise ValueError("Expected classification weighting 'none', 'mal' or 'dmp'")
    predictions, saliency = output
    losses = [
        torch.stack(layer_loss(logits, boxes, targets, gamma0, alpha, beta, weighting, totals))
        for logits, boxes in predictions
    ]
    cls, l1, giou = torch.stack(losses).mean(0)
    if totals is not None:
        # The gate MSE is an image mean, independent of the number of matched objects.
        saliency = saliency * (len(targets) / totals[0])
    total = cls + 5 * l1 + 2 * giou + saliency_weight * saliency
    return total, torch.stack((cls, l1, giou, saliency)).detach()
