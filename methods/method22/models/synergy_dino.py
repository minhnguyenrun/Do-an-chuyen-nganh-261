"""Method 22 — Synergy-DINO: Selective Fusion of the Best Proven Components from Methods 16–19.

Combines ONLY the complementary, non-conflicting strengths validated in Methods 15-19:
1. `P2` Stride-4 Decoder Cross-Attention (`resnet50_p2dec` from Method 18) -> sharpest thin-text edges & #1 raw F1.
2. 8-Channel `TypographyGridSidecarCNN` (Zero-Gated into all 5 Neck levels, from Method 17) -> font/margin/spacing cues.
3. `IntraPageStructRelationHead` (`rel_loss_weight=0.5`, 0 ms inference overhead, from Method 19) -> #1 Cls-Acc & Macro F1.
4. `Document Merge/Split Trap Suppression` (O2O-safe, from Method 16) -> lowers Merge GT rate WITHOUT One-to-Many duplicates.

Deliberately OMITS:
- One-to-Many matching (avoids duplicate boxes & NMS requirement),
- Heavy 900x900 2D Geo Bias (keeps fast ~0.43 s/page inference speed).
Supports both raw evaluation and optional `--cell-snap` ablation.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from methods.method16.models.align_dino import compute_merge_split_suppression_loss
from methods.method17.models.typo_ocr_dino import TypographyGridSidecarCNN
from methods.method18.models.hires5s_dino import build_hires5s_dino
from methods.method19.models.struct_rel_dino import attach_struct_rel_head_to_dino


def build_synergy_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
    rel_loss_weight: float = 0.5,
    suppress_weight: float = 0.25,
) -> nn.Module:
    """Build Method 22 — Synergy-DINO (P2-Dec + TypoSidecar + StructRel + Merge/Split Suppress)."""
    # 1) Start from Method 18's P2-decoder 5-scale model (4-scale encoder + P2 injected into decoder)
    model = build_hires5s_dino(
        backbone_mode="resnet50_p2dec",
        weights_path=weights_path,
        device="cpu",
        load_pretrained=load_pretrained,
        freeze_backbone=freeze_backbone,
        auto_download=auto_download,
    )

    # 2) Attach 5-level Zero-Gated Typography Grid Sidecar (Method 17)
    embed_dims = getattr(model, "embed_dims", 256)
    model.typo_sidecar = TypographyGridSidecarCNN(in_channels=8, embed_dims=embed_dims, num_levels=5)
    orig_forward_transformer = model.forward_transformer

    def synergy_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None):
        if batch_data_samples is not None and all(hasattr(ds, "typo_grid") for ds in batch_data_samples):
            typo_grids = torch.stack([ds.typo_grid for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            img_feats = self.typo_sidecar(typo_grids, img_feats)
        return orig_forward_transformer(img_feats, batch_data_samples)

    model.forward_transformer = types.MethodType(synergy_forward_transformer, model)

    # 3) Attach Intra-Page Structural Relation Head (Method 19, 0 ms inference overhead)
    model = attach_struct_rel_head_to_dino(model, rel_loss_weight=rel_loss_weight)

    # 4) Wrap bbox_head.forward & loss with O2O-safe Merge/Split Trap Suppression (NO double-forward, NO O2M!)
    prev_forward = model.bbox_head.forward
    prev_loss = model.bbox_head.loss

    def synergy_head_forward(self, hidden_states, references):
        all_cls_scores, all_bbox_coords = prev_forward(hidden_states, references)
        if self.training:
            model._syn_last_cls = all_cls_scores[-1]
            model._syn_last_bbox = all_bbox_coords[-1]
        return all_cls_scores, all_bbox_coords

    def synergy_head_loss(self, hidden_states, references, enc_outputs_class, enc_outputs_coord,
                          batch_data_samples, dn_meta=None):
        losses = prev_loss(
            hidden_states, references, enc_outputs_class, enc_outputs_coord,
            batch_data_samples, dn_meta,
        )
        if getattr(model, "_syn_last_cls", None) is not None:
            num_dn = int(dn_meta.get("num_denoising_queries", 0)) if dn_meta is not None else 0
            last_cls = model._syn_last_cls[:, num_dn:, :]
            last_bbox = model._syn_last_bbox[:, num_dn:, :]
            losses["loss_merge_split_suppress"] = compute_merge_split_suppression_loss(
                last_cls, last_bbox, batch_data_samples, weight=suppress_weight
            )
            model._syn_last_cls = None
            model._syn_last_bbox = None
        return losses

    model.bbox_head.forward = types.MethodType(synergy_head_forward, model.bbox_head)
    model.bbox_head.loss = types.MethodType(synergy_head_loss, model.bbox_head)

    if device is not None:
        model = model.to(device)
    return model
