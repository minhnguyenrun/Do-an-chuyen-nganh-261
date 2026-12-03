"""Method 19 — StructRel-DINO: Multi-Task Structural DINO (Layout + Intra-Page Logical Relations).

100% single-page (no book-context):
- Primary task: 11-class DocLayNet Layout Detection.
- Auxiliary multi-task head (`IntraPageStructRelationHead`): predicts 4 intra-page logical relations
  between matched decoder queries:
    0: No-Relation
    1: Caption-Of (`Caption` -> nearest `Picture` or `Table`)
    2: Section-Parent (`Title` / `Section-header` -> following `Text` / `List-item` in same column)
    3: Reading-Next (consecutive reading-order block in same column)
- Ground-truth relation matrix is derived automatically on-the-fly from single-page DocLayNet GT boxes & labels.
- Optional `--with-geo-bias` also enables Method 15's 2D Geometric Relation Self-Attention.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc
from methods.method15.models.relation_dino import (
    attach_relation_attention_to_dino,
    compute_pairwise_box_geometry,
)

# DocLayNet 0-based label indices:
# 0: Caption, 1: Footnote, 2: Formula, 3: List-item, 4: Page-footer,
# 5: Page-header, 6: Picture, 7: Section-header, 8: Table, 9: Text, 10: Title
CAPTION_IDX = 0
LIST_ITEM_IDX = 3
PICTURE_IDX = 6
SEC_HEADER_IDX = 7
TABLE_IDX = 8
TEXT_IDX = 9
TITLE_IDX = 10

REL_NONE = 0
REL_CAPTION_OF = 1
REL_SECTION_PARENT = 2
REL_READING_NEXT = 3


def derive_intrapage_relation_targets(gt_boxes_xyxy: Tensor, gt_labels: Tensor) -> Tensor:
    """Derive `[G, G]` intra-page structural relation target matrix from single-page GT."""
    num_gt = gt_boxes_xyxy.shape[0]
    device = gt_boxes_xyxy.device
    targets = torch.full((num_gt, num_gt), REL_NONE, dtype=torch.long, device=device)
    if num_gt < 2:
        return targets

    boxes = gt_boxes_xyxy.detach().float()
    labels = gt_labels.detach().long()
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])

    # 1) Caption-Of: each Caption -> nearest Picture or Table
    visual_mask = (labels == PICTURE_IDX) | (labels == TABLE_IDX)
    visual_indices = torch.nonzero(visual_mask, as_tuple=False).squeeze(-1)
    if visual_indices.numel() > 0:
        cap_indices = torch.nonzero(labels == CAPTION_IDX, as_tuple=False).squeeze(-1)
        for ci in cap_indices.tolist():
            dists = (cx[visual_indices] - cx[ci]).pow(2) + (cy[visual_indices] - cy[ci]).pow(2)
            nearest = int(visual_indices[dists.argmin()].item())
            targets[ci, nearest] = REL_CAPTION_OF

    # 2) Same-column Reading-Next & Section-Parent
    # Sort blocks by column band (quantized x1) then top y1
    order = torch.argsort(boxes[:, 1]).tolist()
    for pos, i in enumerate(order):
        x1_i, y1_i, x2_i, y2_i = boxes[i].tolist()
        w_i = max(x2_i - x1_i, 1.0)
        lbl_i = int(labels[i].item())

        # Find closest block below i that overlaps horizontally (same column)
        best_j = -1
        best_dy = float("inf")
        for j in order[pos + 1 :]:
            x1_j, y1_j, x2_j, y2_j = boxes[j].tolist()
            w_j = max(x2_j - x1_j, 1.0)
            inter_x = max(0.0, min(x2_i, x2_j) - max(x1_i, x1_j))
            if inter_x / min(w_i, w_j) < 0.25:
                continue
            dy = y1_j - y2_i
            if dy < -0.25 * (y2_i - y1_i):
                continue
            if dy < best_dy:
                best_dy = dy
                best_j = j

        if best_j >= 0:
            lbl_j = int(labels[best_j].item())
            if lbl_i in (TITLE_IDX, SEC_HEADER_IDX) and lbl_j in (TEXT_IDX, LIST_ITEM_IDX, SEC_HEADER_IDX):
                targets[i, best_j] = REL_SECTION_PARENT
            elif targets[i, best_j] == REL_NONE:
                targets[i, best_j] = REL_READING_NEXT

    return targets


class IntraPageStructRelationHead(nn.Module):
    """Pairwise structural relation classifier over matched DINO decoder queries."""

    def __init__(self, embed_dims: int = 256, hidden_dim: int = 128, num_rel_classes: int = 4) -> None:
        super().__init__()
        self.src_proj = nn.Linear(embed_dims, hidden_dim)
        self.dst_proj = nn.Linear(embed_dims, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_rel_classes),
        )
        # Class weights down-weighting dominant No-Relation class
        self.register_buffer("class_weights", torch.tensor([0.15, 2.5, 2.0, 1.5], dtype=torch.float32))

    def forward(self, query_feats: Tensor, ref_boxes_cxcywh: Tensor) -> Tensor:
        """Predict `[G, G, 4]` pairwise relation logits for `G` queries on a page."""
        g = query_feats.shape[0]
        h_src = self.src_proj(query_feats).unsqueeze(1).expand(g, g, -1)
        h_dst = self.dst_proj(query_feats).unsqueeze(0).expand(g, g, -1)
        with torch.no_grad():
            geo = compute_pairwise_box_geometry(ref_boxes_cxcywh.unsqueeze(0).detach().float()).squeeze(0)
        geo = geo.to(dtype=query_feats.dtype)
        pair_feat = torch.cat([h_src, h_dst, geo], dim=-1)
        return self.classifier(pair_feat)


def _match_gt_to_queries(pred_boxes_cxcywh: Tensor, gt_boxes_xyxy: Tensor, img_shape) -> Tensor:
    """Return index of highest-IoU query for each GT box (`[G]`)."""
    device = pred_boxes_cxcywh.device
    img_h, img_w = float(img_shape[0]), float(img_shape[1])
    scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=pred_boxes_cxcywh.dtype)
    gt_norm = (gt_boxes_xyxy / scale).clamp(0.0, 1.0)

    cx, cy, w, h = pred_boxes_cxcywh.detach().unbind(-1)
    pred_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1).clamp(0.0, 1.0)

    ix1 = torch.maximum(pred_xyxy[:, None, 0], gt_norm[None, :, 0])
    iy1 = torch.maximum(pred_xyxy[:, None, 1], gt_norm[None, :, 1])
    ix2 = torch.minimum(pred_xyxy[:, None, 2], gt_norm[None, :, 2])
    iy2 = torch.minimum(pred_xyxy[:, None, 3], gt_norm[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a1 = ((pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=0.0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=0.0))[:, None]
    a2 = ((gt_norm[:, 2] - gt_norm[:, 0]).clamp(min=0.0) * (gt_norm[:, 3] - gt_norm[:, 1]).clamp(min=0.0))[None, :]
    ious = inter / (a1 + a2 - inter).clamp(min=1e-6)
    return ious.argmax(dim=0)


def attach_struct_rel_head_to_dino(model: nn.Module, rel_loss_weight: float = 0.5) -> nn.Module:
    """Attach `IntraPageStructRelationHead` to `model.bbox_head` for multi-task training."""
    embed_dims = getattr(model, "embed_dims", 256)
    model.struct_rel_head = IntraPageStructRelationHead(embed_dims=embed_dims)
    model.struct_rel_loss_weight = rel_loss_weight

    orig_head_loss = model.bbox_head.loss

    def struct_rel_head_loss(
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

        all_cls, all_bbox = self(hidden_states, references)
        num_dn = int(dn_meta.get("num_denoising_queries", 0)) if dn_meta else 0
        last_hidden = hidden_states[-1][:, num_dn:, :]  # [B, Q, D]
        last_bbox = all_bbox[-1][:, num_dn:, :]         # [B, Q, 4]

        bs = last_hidden.shape[0]
        rel_loss = last_hidden.new_tensor(0.0)
        valid_pages = 0

        for b in range(bs):
            gt_inst = batch_data_samples[b].gt_instances
            gt_boxes = gt_inst.bboxes.to(last_hidden.device)
            gt_labels = gt_inst.labels.to(last_hidden.device)
            if gt_boxes.shape[0] < 2:
                continue

            # Cap at 64 blocks per page to bound O(G^2) memory
            if gt_boxes.shape[0] > 64:
                gt_boxes = gt_boxes[:64]
                gt_labels = gt_labels[:64]

            matched_q = _match_gt_to_queries(last_bbox[b], gt_boxes, batch_data_samples[b].metainfo["img_shape"])
            q_feats = last_hidden[b, matched_q]
            q_boxes = last_bbox[b, matched_q]

            rel_logits = model.struct_rel_head(q_feats, q_boxes)  # [G, G, 4]
            rel_targets = derive_intrapage_relation_targets(gt_boxes, gt_labels)

            # Mask diagonal (self-pairs)
            g = rel_targets.shape[0]
            off_diag = ~torch.eye(g, dtype=torch.bool, device=rel_targets.device)
            loss_b = F.cross_entropy(
                rel_logits[off_diag],
                rel_targets[off_diag],
                weight=model.struct_rel_head.class_weights.to(rel_logits.device, dtype=rel_logits.dtype),
            )
            rel_loss = rel_loss + loss_b
            valid_pages += 1

        if valid_pages > 0:
            losses["loss_struct_rel"] = (rel_loss / float(valid_pages)) * model.struct_rel_loss_weight
        else:
            losses["loss_struct_rel"] = rel_loss
        return losses

    model.bbox_head.loss = types.MethodType(struct_rel_head_loss, model.bbox_head)
    return model


def build_struct_rel_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
    with_geo_bias: bool = False,
    rel_loss_weight: float = 0.5,
) -> nn.Module:
    """Build Method 19 (StructRel-DINO) from pretrained `DINO_w_M2Doc`."""
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device=device,
        load_pretrained=load_pretrained,
        auto_download=auto_download,
        freeze_backbone=freeze_backbone,
        freeze_grid_bert=freeze_grid_bert,
    )
    if with_geo_bias:
        model = attach_relation_attention_to_dino(model)
    model = attach_struct_rel_head_to_dino(model, rel_loss_weight=rel_loss_weight)
    model.to(device)
    return model
