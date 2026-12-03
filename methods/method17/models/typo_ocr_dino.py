"""Method 17 — TypoOCR-DINO: Single-Page Typography Grid + OCR-Guided Queries + Cell-Snapped Boundary.

100% single-page (no book-context):
1. 8-ch Typography & Geometric Grid Sidecar CNN -> Zero-Gated injection into DINO's 4 neck feature levels.
2. OCR-Cluster Guided Query Injection -> replaces lowest-confidence encoder proposals in `pre_decoder`
   with single-page OCR line-cluster proposals (up to K=64) so Footnote/Title/Header/Footer are never missed.
3. Cell-Snapped Boundary Auxiliary Loss -> aligns predicted text-bearing boxes tightly to contained `pdf_cells`.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.dino_common import TEXT_BEARING_LABEL_INDICES
from methods.dino_common.dino_loader import build_base_dino_m2doc


class TypographyGridSidecarCNN(nn.Module):
    """Lightweight multi-scale CNN encoding 8-ch single-page Typography Grid into 256-dim features."""

    def __init__(self, in_channels: int = 8, embed_dims: int = 256, num_levels: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, embed_dims, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, embed_dims),
            nn.SiLU(inplace=True),
        )
        self.level_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(32, embed_dims),
                    nn.SiLU(inplace=True),
                )
                for _ in range(num_levels)
            ]
        )
        # Zero-init gates so step-0 output == pretrained DINO_w_M2Doc
        self.typo_gates = nn.Parameter(torch.zeros(num_levels))

    def forward(self, typo_grid: Tensor, neck_feats: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        base = self.stem(typo_grid)
        fused = []
        for idx, feat in enumerate(neck_feats):
            h, w = feat.shape[-2:]
            resized = F.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
            delta = self.level_convs[idx](resized)
            fused.append(feat + self.typo_gates[idx] * delta)
        return tuple(fused)


def _compute_cell_snap_loss(
    cls_scores: Tensor,
    bbox_preds_cxcywh: Tensor,
    batch_data_samples,
    score_thr: float = 0.25,
) -> Tensor:
    """Auxiliary L1 boundary loss pulling confident text-bearing boxes toward enclosed OCR cells hull."""
    device = cls_scores.device
    bs = cls_scores.shape[0]
    text_set = set(TEXT_BEARING_LABEL_INDICES)
    total_loss = cls_scores.new_tensor(0.0)
    count = 0

    for b in range(bs):
        if not hasattr(batch_data_samples[b], "text_instances"):
            continue
        ocr_boxes = batch_data_samples[b].text_instances.get("text_bboxes", None)
        if ocr_boxes is None or ocr_boxes.shape[0] == 0:
            continue
        ocr_boxes = ocr_boxes.to(device)
        img_h, img_w = batch_data_samples[b].metainfo["img_shape"]
        scale = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=bbox_preds_cxcywh.dtype)
        ocr_norm = (ocr_boxes / scale).clamp(0.0, 1.0)
        ocr_area = ((ocr_norm[:, 2] - ocr_norm[:, 0]).clamp(min=1e-5) * (ocr_norm[:, 3] - ocr_norm[:, 1]).clamp(min=1e-5))

        probs = cls_scores[b].detach().sigmoid()
        max_scores, pred_lbls = probs.max(dim=-1)
        keep = torch.nonzero(max_scores >= score_thr, as_tuple=False).squeeze(-1)
        if keep.numel() == 0:
            continue

        # Limit to top-64 confident queries per page for efficiency
        if keep.numel() > 64:
            _, top_i = torch.topk(max_scores[keep], k=64)
            keep = keep[top_i]

        cx, cy, w, h = bbox_preds_cxcywh[b, keep].unbind(-1)
        pred_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1).clamp(0.0, 1.0)

        for qi in range(keep.numel()):
            if int(pred_lbls[keep[qi]].item()) not in text_set:
                continue
            pb = pred_xyxy[qi]
            ix1 = torch.maximum(ocr_norm[:, 0], pb[0].detach())
            iy1 = torch.maximum(ocr_norm[:, 1], pb[1].detach())
            ix2 = torch.minimum(ocr_norm[:, 2], pb[2].detach())
            iy2 = torch.minimum(ocr_norm[:, 3], pb[3].detach())
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            inside = (inter / ocr_area) >= 0.55
            if not inside.any():
                continue

            hull = torch.stack(
                [
                    ocr_norm[inside, 0].min(),
                    ocr_norm[inside, 1].min(),
                    ocr_norm[inside, 2].max(),
                    ocr_norm[inside, 3].max(),
                ]
            ).detach()
            total_loss = total_loss + F.smooth_l1_loss(pb, hull, beta=0.02)
            count += 1

    if count == 0:
        return total_loss
    return (total_loss / float(count)) * 1.0


def attach_typo_ocr_to_dino(
    model: nn.Module,
    max_ocr_queries: int = 64,
    enable_cell_snap_loss: bool = True,
) -> nn.Module:
    """Attach Typography Grid Sidecar, OCR-Cluster Query Injection, and Cell-Snap Loss to `DINO_w_M2Doc`."""
    num_levels = getattr(model, "num_feature_levels", 4)
    embed_dims = getattr(model, "embed_dims", 256)
    model.typo_sidecar = TypographyGridSidecarCNN(in_channels=8, embed_dims=embed_dims, num_levels=num_levels)
    model.ocr_query_embed = nn.Parameter(torch.zeros(1, embed_dims))
    model.max_ocr_queries = max_ocr_queries

    orig_forward_transformer = model.forward_transformer
    orig_pre_decoder = model.pre_decoder
    orig_head_loss = model.bbox_head.loss

    def typo_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None) -> Dict:
        if batch_data_samples is not None and all(hasattr(ds, "typo_grid") for ds in batch_data_samples):
            typo_grids = torch.stack([ds.typo_grid for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            img_feats = self.typo_sidecar(typo_grids, img_feats)
        return orig_forward_transformer(img_feats, batch_data_samples)

    def ocr_guided_pre_decoder(self, memory: Tensor, memory_mask: Tensor, spatial_shapes: Tensor, batch_data_samples=None):
        decoder_inputs_dict, head_inputs_dict = orig_pre_decoder(
            memory=memory,
            memory_mask=memory_mask,
            spatial_shapes=spatial_shapes,
            batch_data_samples=batch_data_samples,
        )
        if batch_data_samples is None or not any(hasattr(ds, "ocr_proposals") for ds in batch_data_samples):
            return decoder_inputs_dict, head_inputs_dict

        ref_pts = decoder_inputs_dict["reference_points"].clone()  # [B, num_dn + num_q, 4]
        query = decoder_inputs_dict["query"].clone()
        num_dn = int(head_inputs_dict.get("dn_meta", {}).get("num_denoising_queries", 0)) if head_inputs_dict.get("dn_meta") else 0

        for b, ds in enumerate(batch_data_samples):
            props = getattr(ds, "ocr_proposals", None)
            if props is None or props.shape[0] == 0:
                continue
            k = min(int(props.shape[0]), self.max_ocr_queries, ref_pts.shape[1] - num_dn)
            if k <= 0:
                continue
            # Replace the tail k lowest-ranked encoder queries with OCR line-cluster proposals
            start_idx = ref_pts.shape[1] - k
            ref_pts[b, start_idx:, :4] = props[:k].to(device=ref_pts.device, dtype=ref_pts.dtype)
            query[b, start_idx:, :] = query[b, start_idx:, :] + self.ocr_query_embed.to(query.dtype)

        decoder_inputs_dict["reference_points"] = ref_pts
        decoder_inputs_dict["query"] = query
        return decoder_inputs_dict, head_inputs_dict

    model.forward_transformer = types.MethodType(typo_forward_transformer, model)
    model.pre_decoder = types.MethodType(ocr_guided_pre_decoder, model)

    if enable_cell_snap_loss:
        def cell_snap_head_loss(self, hidden_states, references, enc_outputs_class, enc_outputs_coord, batch_data_samples, dn_meta):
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
            losses["loss_cell_snap"] = _compute_cell_snap_loss(
                all_cls[-1][:, num_dn:, :], all_bbox[-1][:, num_dn:, :], batch_data_samples
            )
            return losses

        model.bbox_head.loss = types.MethodType(cell_snap_head_loss, model.bbox_head)

    return model


def build_typo_ocr_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
    max_ocr_queries: int = 64,
    enable_cell_snap_loss: bool = True,
) -> nn.Module:
    """Build Method 17 (TypoOCR-DINO) from pretrained `DINO_w_M2Doc`."""
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device=device,
        load_pretrained=load_pretrained,
        auto_download=auto_download,
        freeze_backbone=freeze_backbone,
        freeze_grid_bert=freeze_grid_bert,
    )
    model = attach_typo_ocr_to_dino(
        model, max_ocr_queries=max_ocr_queries, enable_cell_snap_loss=enable_cell_snap_loss
    )
    model.to(device)
    return model
