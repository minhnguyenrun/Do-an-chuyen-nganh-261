"""Method 20 — DFINE-DINO: Fine-grained Distribution Refinement (FDR) + GO-LSD on DINO+M2Doc.

Inspired by D-FINE (ICLR 2025):
1. Fine-grained Distribution Refinement (FDR): augments DINO's scalar bbox regression with a
   discrete probability distribution over 4 edge offsets (`4 * (reg_max + 1)` bins) using a
   non-uniform weighting function W(n) for sub-pixel boundary precision on thin text blocks
   (`Page-footer`, `Page-header`, `Footnote`, `Caption`) WITHOUT needing heuristic cell-snap.
2. Global Optimal Localization Self-Distillation (GO-LSD): distills the sharp final-layer
   edge distributions back to shallower decoder layers via IoU-weighted KL divergence (0 ms
   inference overhead).
3. Zero-initialized FDR projection ensures step-0 predictions match pretrained DINO+M2Doc 100%.
4. Optional `use_p2_decoder=True` combines Method 18's stride-4 P2 decoder cross-attention.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


def _build_nonuniform_bins(reg_max: int = 16, up: float = 0.5) -> Tensor:
    """Build D-FINE non-uniform symmetric bin centers in `[-up, +up]` (dense near 0)."""
    half = reg_max // 2
    idx = torch.linspace(0.0, 1.0, half + 1)
    # Quadratic spacing concentrates high resolution near 0 for sub-pixel refinement
    pos = up * (idx ** 2)
    neg = -torch.flip(pos[1:], dims=[0])
    bins = torch.cat([neg, pos], dim=0)  # [reg_max + 1]
    return bins


class FDRDistributionHead(nn.Module):
    """Per-edge discrete distribution head predicting fine-grained delta on `(x1, y1, x2, y2)`."""

    def __init__(self, embed_dims: int = 256, reg_max: int = 16, up: float = 0.25) -> None:
        super().__init__()
        self.reg_max = reg_max
        self.num_bins = reg_max + 1
        self.register_buffer("bins", _build_nonuniform_bins(reg_max=reg_max, up=up))
        self.mlp = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dims, 4 * self.num_bins),
        )
        # Zero-init final projection -> uniform logits -> symmetric bins -> expected delta == 0 at step 0
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.fdr_scale = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, hidden_states: Tensor, base_boxes_cxcywh: Tensor) -> Tuple[Tensor, Tensor]:
        """Return `(refined_cxcywh [B, Q, 4], dist_logits [B, Q, 4, num_bins])`."""
        bs, num_q, _ = hidden_states.shape
        logits = self.mlp(hidden_states).view(bs, num_q, 4, self.num_bins)
        probs = F.softmax(logits.float(), dim=-1)
        expected_delta = torch.sum(probs * self.bins.view(1, 1, 1, -1), dim=-1) * self.fdr_scale.float()

        cx, cy, w, h = base_boxes_cxcywh.float().unbind(-1)
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h

        # Edge offsets scaled proportionally to box width/height
        dx1, dy1, dx2, dy2 = expected_delta.unbind(-1)
        rx1 = (x1 + dx1 * w).clamp(0.0, 1.0)
        ry1 = (y1 + dy1 * h).clamp(0.0, 1.0)
        rx2 = (x2 + dx2 * w).clamp(0.0, 1.0)
        ry2 = (y2 + dy2 * h).clamp(0.0, 1.0)

        nx1 = torch.minimum(rx1, rx2)
        nx2 = torch.maximum(rx1, rx2)
        ny1 = torch.minimum(ry1, ry2)
        ny2 = torch.maximum(ry1, ry2)

        refined = torch.stack(
            [
                0.5 * (nx1 + nx2),
                0.5 * (ny1 + ny2),
                (nx2 - nx1).clamp(min=1e-4),
                (ny2 - ny1).clamp(min=1e-4),
            ],
            dim=-1,
        ).to(dtype=base_boxes_cxcywh.dtype)
        return refined, logits


def _distribution_focal_loss(pred_logits: Tensor, target_val: Tensor, bins: Tensor) -> Tensor:
    """Generalized Distribution Focal Loss (DFL) for non-uniform bin centers."""
    # pred_logits: [M, 4, B], target_val: [M, 4]
    t = target_val.clamp(min=float(bins[0]), max=float(bins[-1]))
    idx_right = torch.searchsorted(bins, t).clamp(min=1, max=bins.numel() - 1)
    idx_left = idx_right - 1

    b_left = bins[idx_left]
    b_right = bins[idx_right]
    denom = (b_right - b_left).clamp(min=1e-6)
    w_right = (t - b_left) / denom
    w_left = 1.0 - w_right

    flat_logits = pred_logits.reshape(-1, bins.numel())
    loss_l = F.cross_entropy(flat_logits, idx_left.reshape(-1), reduction="none") * w_left.reshape(-1)
    loss_r = F.cross_entropy(flat_logits, idx_right.reshape(-1), reduction="none") * w_right.reshape(-1)
    return (loss_l + loss_r).mean()


def compute_fdr_and_golsd_losses(
    all_layer_dists: Tensor,
    final_refined_cxcywh: Tensor,
    base_boxes_cxcywh: Tensor,
    batch_data_samples,
    bins: Tensor,
    fdr_weight: float = 1.0,
    golsd_weight: float = 0.25,
    temperature: float = 2.0,
) -> Dict[str, Tensor]:
    """Compute FDR edge-distribution loss + GO-LSD self-distillation from final -> shallow layers."""
    # all_layer_dists: [L, B, Q, 4, num_bins]
    num_layers, bs, num_q, _, num_bins = all_layer_dists.shape
    device = all_layer_dists.device
    total_fdr_l1 = all_layer_dists.new_tensor(0.0)
    total_dfl = all_layer_dists.new_tensor(0.0)
    total_golsd = all_layer_dists.new_tensor(0.0)
    valid_batches = 0

    for b in range(bs):
        gt_inst = batch_data_samples[b].gt_instances
        gt_xyxy = gt_inst.bboxes.to(device).float()
        if gt_xyxy.shape[0] == 0:
            continue
        img_h, img_w = batch_data_samples[b].metainfo["img_shape"]
        scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=torch.float32)
        gt_norm = (gt_xyxy / scale).clamp(0.0, 1.0)

        # Match each GT to its highest-IoU base query
        cx, cy, w, h = base_boxes_cxcywh[b].detach().float().unbind(-1)
        pred_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1).clamp(0.0, 1.0)
        ix1 = torch.maximum(pred_xyxy[:, None, 0], gt_norm[None, :, 0])
        iy1 = torch.maximum(pred_xyxy[:, None, 1], gt_norm[None, :, 1])
        ix2 = torch.minimum(pred_xyxy[:, None, 2], gt_norm[None, :, 2])
        iy2 = torch.minimum(pred_xyxy[:, None, 3], gt_norm[None, :, 3])
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        a1 = ((pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=1e-5) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=1e-5))[:, None]
        a2 = ((gt_norm[:, 2] - gt_norm[:, 0]).clamp(min=1e-5) * (gt_norm[:, 3] - gt_norm[:, 1]).clamp(min=1e-5))[None, :]
        ious = inter / (a1 + a2 - inter).clamp(min=1e-6)
        matched_q = ious.argmax(dim=0)  # [G]

        # Target normalized edge deltas relative to base box
        bw = w[matched_q].clamp(min=1e-4)
        bh = h[matched_q].clamp(min=1e-4)
        base_m = pred_xyxy[matched_q]
        target_delta = torch.stack(
            [
                (gt_norm[:, 0] - base_m[:, 0]) / bw,
                (gt_norm[:, 1] - base_m[:, 1]) / bh,
                (gt_norm[:, 2] - base_m[:, 2]) / bw,
                (gt_norm[:, 3] - base_m[:, 3]) / bh,
            ],
            dim=-1,
        )

        # 1) FDR DFL + Smooth-L1 on final layer
        teacher_logits = all_layer_dists[-1, b, matched_q].float()  # [G, 4, B]
        total_dfl = total_dfl + _distribution_focal_loss(teacher_logits, target_delta, bins)

        gt_cxcywh = torch.stack(
            [
                0.5 * (gt_norm[:, 0] + gt_norm[:, 2]),
                0.5 * (gt_norm[:, 1] + gt_norm[:, 3]),
                (gt_norm[:, 2] - gt_norm[:, 0]).clamp(min=1e-4),
                (gt_norm[:, 3] - gt_norm[:, 1]).clamp(min=1e-4),
            ],
            dim=-1,
        )
        total_fdr_l1 = total_fdr_l1 + F.smooth_l1_loss(
            final_refined_cxcywh[b, matched_q].float(), gt_cxcywh, beta=0.02
        )

        # 2) GO-LSD: distill final-layer sharp distribution -> shallower layers
        if num_layers > 1:
            teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=-1)
            kl_sum = all_layer_dists.new_tensor(0.0)
            for l_idx in range(num_layers - 1):
                stu_log_probs = F.log_softmax(all_layer_dists[l_idx, b, matched_q].float() / temperature, dim=-1)
                kl_sum = kl_sum + F.kl_div(stu_log_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)
            total_golsd = total_golsd + kl_sum / float(num_layers - 1)

        valid_batches += 1

    denom = max(valid_batches, 1)
    return {
        "loss_fdr_dfl": (total_dfl / denom) * fdr_weight * 0.5,
        "loss_fdr_l1": (total_fdr_l1 / denom) * fdr_weight * 2.0,
        "loss_golsd": (total_golsd / denom) * golsd_weight,
    }


def attach_fdr_to_dino(
    model: nn.Module,
    reg_max: int = 16,
    fdr_weight: float = 1.0,
    golsd_weight: float = 0.25,
) -> nn.Module:
    """Attach D-FINE FDR head + GO-LSD self-distillation to `model.bbox_head`."""
    embed_dims = getattr(model, "embed_dims", 256)
    num_layers = len(model.decoder.layers)
    model.fdr_heads = nn.ModuleList(
        [FDRDistributionHead(embed_dims=embed_dims, reg_max=reg_max) for _ in range(num_layers)]
    )
    model._fdr_weight = fdr_weight
    model._golsd_weight = golsd_weight

    orig_head_forward = model.bbox_head.forward
    orig_head_loss = model.bbox_head.loss

    def fdr_head_forward(self, hidden_states: Tensor, references: list):
        all_cls_scores, all_bbox_coords = orig_head_forward(hidden_states, references)
        num_l = hidden_states.shape[0]
        refined_layers = []
        dist_layers = []
        for l_idx in range(num_l):
            ref_box, dist_l = model.fdr_heads[l_idx](hidden_states[l_idx], all_bbox_coords[l_idx])
            refined_layers.append(ref_box)
            dist_layers.append(dist_l)
        if self.training:
            model._last_base_boxes = all_bbox_coords[-1]
            model._last_fdr_refined = refined_layers[-1]
            model._last_fdr_dists = torch.stack(dist_layers, dim=0)
        return all_cls_scores, torch.stack(refined_layers, dim=0)

    def fdr_head_loss(self, hidden_states: Tensor, references: list, enc_outputs_class, enc_outputs_coord,
                      batch_data_samples, dn_meta=None, **kwargs):
        losses = orig_head_loss(
            hidden_states, references, enc_outputs_class, enc_outputs_coord, batch_data_samples, dn_meta=dn_meta, **kwargs
        )
        if hasattr(model, "_last_fdr_dists") and model._last_fdr_dists is not None:
            num_dn = int(dn_meta["num_denoising_queries"]) if dn_meta is not None else 0
            dists = model._last_fdr_dists[:, :, num_dn:, :, :]
            refined = model._last_fdr_refined[:, num_dn:, :]
            base = model._last_base_boxes[:, num_dn:, :]
            fdr_losses = compute_fdr_and_golsd_losses(
                all_layer_dists=dists,
                final_refined_cxcywh=refined,
                base_boxes_cxcywh=base,
                batch_data_samples=batch_data_samples,
                bins=model.fdr_heads[-1].bins,
                fdr_weight=model._fdr_weight,
                golsd_weight=model._golsd_weight,
            )
            losses.update(fdr_losses)
            model._last_base_boxes = None
            model._last_fdr_refined = None
            model._last_fdr_dists = None
        return losses

    model.bbox_head.forward = types.MethodType(fdr_head_forward, model.bbox_head)
    model.bbox_head.loss = types.MethodType(fdr_head_loss, model.bbox_head)
    return model


def build_dfine_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
    use_p2_decoder: bool = True,
    reg_max: int = 16,
    fdr_weight: float = 1.0,
    golsd_weight: float = 0.25,
) -> nn.Module:
    """Build Method 20 — DFINE-DINO (optional P2 decoder + FDR + GO-LSD)."""
    if use_p2_decoder:
        from methods.method18.models.hires5s_dino import build_hires5s_dino

        model = build_hires5s_dino(
            backbone_mode="resnet50_p2dec",
            weights_path=weights_path,
            device="cpu",
            load_pretrained=load_pretrained,
            freeze_backbone=freeze_backbone,
            auto_download=auto_download,
        )
    else:
        model = build_base_dino_m2doc(
            weights_path=weights_path,
            device="cpu",
            load_pretrained=load_pretrained,
            freeze_backbone=freeze_backbone,
            auto_download=auto_download,
        )
    model = attach_fdr_to_dino(model, reg_max=reg_max, fdr_weight=fdr_weight, golsd_weight=golsd_weight)
    if device is not None:
        model = model.to(device)
    return model
