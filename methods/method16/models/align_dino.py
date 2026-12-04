"""Method 16 — Align-DINO: IoU-Aware Alignment + Hybrid One-to-Many Matching + Merge/Split Denoising.

100% single-page (no book-context), ZERO inference latency overhead:
1. IoU-Aware Varifocal / Quality-Aligned Classification Loss: aligns cls_score with real box IoU.
2. Hybrid One-to-Many Auxiliary Matching (H-DINO / DAC-DETR style): supervises top-k queries per GT
   to boost recall on small/rare classes (Footnote, Caption, Title).
3. Document Merge/Split Structured Denoising: injects synthetic merged-pair and half-split negative
   queries into DINO's CDN training so the decoder explicitly resists merging/splitting text blocks.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


def _cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _xyxy_to_cxcywh(boxes: Tensor) -> Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1).clamp(min=1e-4), (y2 - y1).clamp(min=1e-4)], dim=-1)


def _pairwise_iou_xyxy(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute pairwise IoU between `boxes1 [N, 4]` and `boxes2 [M, 4]`."""
    ix1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    iy1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    ix2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    iy2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0))[:, None]
    a2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0))[None, :]
    return inter / (a1 + a2 - inter).clamp(min=eps)


def compute_iou_aware_and_hybrid_losses(
    cls_scores: Tensor,
    bbox_preds_cxcywh: Tensor,
    batch_data_samples,
    k_one2many: int = 4,
    vfl_alpha: float = 0.75,
    vfl_gamma: float = 2.0,
) -> Dict[str, Tensor]:
    """Compute IoU-Aware Varifocal Loss + Hybrid One-to-Many Auxiliary Loss on matching queries.

    Args:
        cls_scores: `[B, Q, C]` logits from final decoder layer (matching queries only).
        bbox_preds_cxcywh: `[B, Q, 4]` normalized `(cx, cy, w, h)` predictions.
    """
    device = cls_scores.device
    # Compute the auxiliary losses in fp32 (under AMP the head outputs are bf16/fp16 and the
    # in-place target assignment below would mix dtypes).
    cls_scores = cls_scores.float()
    bbox_preds_cxcywh = bbox_preds_cxcywh.float()
    bs, num_q, num_c = cls_scores.shape
    total_vfl = cls_scores.new_tensor(0.0)
    total_o2m_cls = cls_scores.new_tensor(0.0)
    total_o2m_l1 = cls_scores.new_tensor(0.0)
    total_gt = 0

    for b in range(bs):
        gt_inst = batch_data_samples[b].gt_instances
        gt_boxes_xyxy = gt_inst.bboxes.to(device)
        gt_labels = gt_inst.labels.to(device)
        num_gt = gt_boxes_xyxy.shape[0]
        if num_gt == 0:
            continue
        total_gt += num_gt

        img_h, img_w = batch_data_samples[b].metainfo["img_shape"]
        scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=bbox_preds_cxcywh.dtype)
        gt_norm_xyxy = (gt_boxes_xyxy / scale).clamp(0.0, 1.0)
        gt_norm_cxcywh = _xyxy_to_cxcywh(gt_norm_xyxy)

        pred_xyxy = _cxcywh_to_xyxy(bbox_preds_cxcywh[b]).clamp(0.0, 1.0)
        ious = _pairwise_iou_xyxy(pred_xyxy.detach(), gt_norm_xyxy)  # [Q, G]
        probs = cls_scores[b].sigmoid()  # [Q, C]

        # 1) IoU-Aware Varifocal Alignment on best-matching query per GT
        best_q_idx = ious.argmax(dim=0)  # [G]
        best_ious = ious[best_q_idx, torch.arange(num_gt, device=device)].clamp(0.0, 1.0)

        target_scores = torch.zeros_like(probs)
        target_scores[best_q_idx, gt_labels] = best_ious

        # Varifocal weighting: pos -> target_score, neg -> alpha * prob^gamma
        pos_mask = target_scores > 0
        weight = torch.where(pos_mask, target_scores, vfl_alpha * probs.detach().pow(vfl_gamma))
        bce = F.binary_cross_entropy_with_logits(cls_scores[b], target_scores, reduction="none")
        total_vfl = total_vfl + (bce * weight).sum() / max(num_gt, 1)

        # 2) Hybrid One-to-Many Auxiliary Matching (top-k queries per GT)
        k_eff = min(k_one2many, num_q)
        topk_vals, topk_idx = torch.topk(ious, k=k_eff, dim=0)  # [k, G]
        flat_q = topk_idx.reshape(-1)
        flat_gt = torch.arange(num_gt, device=device).unsqueeze(0).expand(k_eff, -1).reshape(-1)
        flat_iou = topk_vals.reshape(-1).clamp(0.0, 1.0)

        # Supervise only queries with non-trivial overlap (IoU > 0.25)
        valid = flat_iou > 0.25
        if valid.any():
            vq = flat_q[valid]
            vg = flat_gt[valid]
            viou = flat_iou[valid]
            vlbl = gt_labels[vg]

            o2m_logits = cls_scores[b, vq, vlbl]
            total_o2m_cls = total_o2m_cls + F.binary_cross_entropy_with_logits(o2m_logits, viou, reduction="mean")
            total_o2m_l1 = total_o2m_l1 + F.l1_loss(
                bbox_preds_cxcywh[b, vq], gt_norm_cxcywh[vg], reduction="mean"
            )

    denom = max(bs, 1)
    return {
        "loss_align_vfl": (total_vfl / denom) * 0.5,
        "loss_hybrid_o2m_cls": (total_o2m_cls / denom) * 0.35,
        "loss_hybrid_o2m_bbox": (total_o2m_l1 / denom) * 1.0,
    }


def synthesize_merge_split_boxes(gt_boxes_xyxy: Tensor, img_shape: Tuple[int, int], max_pairs: int = 16) -> Tensor:
    """Create synthetic merged (union of adjacent boxes) and half-split negative boxes in normalized cxcywh."""
    num_gt = gt_boxes_xyxy.shape[0]
    if num_gt < 2:
        return gt_boxes_xyxy.new_zeros((0, 4))

    img_h, img_w = float(img_shape[0]), float(img_shape[1])
    scale = torch.tensor([img_w, img_h, img_w, img_h], device=gt_boxes_xyxy.device, dtype=gt_boxes_xyxy.dtype)
    norm_xyxy = (gt_boxes_xyxy / scale).clamp(0.0, 1.0)

    # Sort top-to-bottom to find vertically adjacent blocks to merge
    order = torch.argsort(norm_xyxy[:, 1])
    sorted_boxes = norm_xyxy[order]
    synth: List[Tensor] = []

    for i in range(min(num_gt - 1, max_pairs // 2)):
        b1, b2 = sorted_boxes[i], sorted_boxes[i + 1]
        # Synthetic MERGE box = union of two adjacent blocks
        merged = torch.tensor(
            [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])],
            device=gt_boxes_xyxy.device,
            dtype=gt_boxes_xyxy.dtype,
        )
        synth.append(merged)
        # Synthetic SPLIT box = upper half of b1
        mid_y = 0.5 * (b1[1] + b1[3])
        split_top = torch.tensor(
            [b1[0], b1[1], b1[2], mid_y],
            device=gt_boxes_xyxy.device,
            dtype=gt_boxes_xyxy.dtype,
        )
        synth.append(split_top)

    if not synth:
        return gt_boxes_xyxy.new_zeros((0, 4))
    return _xyxy_to_cxcywh(torch.stack(synth, dim=0))


def compute_merge_split_suppression_loss(
    cls_scores: Tensor,
    bbox_preds_cxcywh: Tensor,
    batch_data_samples,
    weight: float = 0.5,
) -> Tensor:
    """Explicitly penalize high confidence on predicted boxes that match synthetic merged/split traps.

    `weight` scales the loss (0.5 = the value Method 16 was trained with)."""
    device = cls_scores.device
    cls_scores = cls_scores.float()
    bbox_preds_cxcywh = bbox_preds_cxcywh.float()
    bs = cls_scores.shape[0]
    loss = cls_scores.new_tensor(0.0)

    for b in range(bs):
        gt_boxes = batch_data_samples[b].gt_instances.bboxes.to(device)
        img_shape = batch_data_samples[b].metainfo["img_shape"]
        trap_cxcywh = synthesize_merge_split_boxes(gt_boxes, img_shape)
        if trap_cxcywh.shape[0] == 0:
            continue

        trap_xyxy = _cxcywh_to_xyxy(trap_cxcywh).clamp(0.0, 1.0)
        pred_xyxy = _cxcywh_to_xyxy(bbox_preds_cxcywh[b]).clamp(0.0, 1.0)
        img_h, img_w = float(img_shape[0]), float(img_shape[1])
        scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=pred_xyxy.dtype)
        gt_norm_xyxy = (gt_boxes / scale).clamp(0.0, 1.0)

        # Predictions that closely match a synthetic merge/split trap (IoU > 0.75)
        # while NOT matching any true GT box (max IoU with GT < 0.55) -> push logits down!
        trap_iou = _pairwise_iou_xyxy(pred_xyxy.detach(), trap_xyxy).max(dim=1).values
        gt_iou = _pairwise_iou_xyxy(pred_xyxy.detach(), gt_norm_xyxy).max(dim=1).values
        bad_mask = (trap_iou > 0.75) & (gt_iou < 0.55)
        if bad_mask.any():
            bad_logits = cls_scores[b, bad_mask]
            loss = loss + F.binary_cross_entropy_with_logits(
                bad_logits, torch.zeros_like(bad_logits), reduction="mean"
            )

    return (loss / max(bs, 1)) * weight


def attach_align_head_to_dino(model: nn.Module, k_one2many: int = 4) -> nn.Module:
    """Wrap `model.bbox_head.loss` to add IoU-Aware VFL, Hybrid 1-to-Many, and Merge/Split Suppression."""
    orig_head_loss = model.bbox_head.loss

    def align_head_loss(
        self,
        hidden_states: Tensor,
        references: List[Tensor],
        enc_outputs_class: Tensor,
        enc_outputs_coord: Tensor,
        batch_data_samples,
        dn_meta: Dict[str, int],
    ) -> dict:
        losses = orig_head_loss(
            hidden_states=hidden_states,
            references=references,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_coord=enc_outputs_coord,
            batch_data_samples=batch_data_samples,
            dn_meta=dn_meta,
        )

        # Extract final decoder layer predictions for matching queries only (strip DN prefix)
        all_cls, all_bbox = self(hidden_states, references)
        num_dn = int(dn_meta.get("num_denoising_queries", 0)) if dn_meta else 0
        last_cls = all_cls[-1][:, num_dn:, :]
        last_bbox = all_bbox[-1][:, num_dn:, :]

        align_losses = compute_iou_aware_and_hybrid_losses(
            last_cls, last_bbox, batch_data_samples, k_one2many=k_one2many
        )
        losses.update(align_losses)
        losses["loss_merge_split_suppress"] = compute_merge_split_suppression_loss(
            last_cls, last_bbox, batch_data_samples
        )
        return losses

    model.bbox_head.loss = types.MethodType(align_head_loss, model.bbox_head)
    return model


def build_align_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
    k_one2many: int = 4,
) -> nn.Module:
    """Build Method 16 (Align-DINO) from pretrained `DINO_w_M2Doc`."""
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device=device,
        load_pretrained=load_pretrained,
        auto_download=auto_download,
        freeze_backbone=freeze_backbone,
        freeze_grid_bert=freeze_grid_bert,
    )
    model = attach_align_head_to_dino(model, k_one2many=k_one2many)
    model.to(device)
    return model
