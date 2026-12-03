"""Method 15 — Relation-DINO: 2D Geometric Relation Self-Attention for Single-Page Document Layout Analysis.

Key innovation (zero book-context):
- Computes pairwise 2D geometric relation features between all decoder reference boxes (b_i, b_j):
  [log(|dx|/w_i), log(|dy|/h_i), log(w_j/w_i), log(h_j/h_i), IoU(b_i, b_j), Contain(b_i, b_j)]
  plus signed normalized offsets (dx/w_i, dy/h_i) -> 8 geometric descriptors.
- Projects them via a zero-initialized per-layer MLP into per-head attention bias `[B * H, N, N]`
  added directly to Decoder Self-Attention logits (Progressive Relation Bias, inspired by Relation-DETR).
- At step 0, bias == 0 so predictions match pretrained `dino_m2doc_r50.pth` 100%.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


def compute_pairwise_box_geometry(ref_boxes: Tensor, eps: float = 1e-4) -> Tensor:
    """Compute 8D pairwise geometric relation features between `(cx, cy, w, h)` boxes.

    Args:
        ref_boxes: `[B, N, 4]` normalized `(cx, cy, w, h)` in `[0, 1]`.

    Returns:
        `[B, N, N, 8]` geometric descriptor tensor:
          0: signed horizontal offset `(cx_j - cx_i) / w_i` (clamped)
          1: signed vertical offset `(cy_j - cy_i) / h_i` (clamped)
          2: `log(|cx_j - cx_i| / w_i + 1)`
          3: `log(|cy_j - cy_i| / h_i + 1)`
          4: `log(w_j / w_i)`
          5: `log(h_j / h_i)`
          6: `IoU(b_i, b_j)`
          7: `Contain(b_i, b_j) = inter(b_i, b_j) / area(b_i)` (how much b_i is contained in b_j)
    """
    cx, cy, w, h = ref_boxes.unbind(-1)
    w_safe = w.clamp(min=eps)
    h_safe = h.clamp(min=eps)

    dx = (cx.unsqueeze(1) - cx.unsqueeze(2)) / w_safe.unsqueeze(2)  # [B, N, N]
    dy = (cy.unsqueeze(1) - cy.unsqueeze(2)) / h_safe.unsqueeze(2)

    signed_dx = dx.clamp(-5.0, 5.0) / 5.0
    signed_dy = dy.clamp(-5.0, 5.0) / 5.0
    log_abs_dx = torch.log(dx.abs().clamp(max=100.0) + 1.0)
    log_abs_dy = torch.log(dy.abs().clamp(max=100.0) + 1.0)
    log_dw = torch.log((w_safe.unsqueeze(1) / w_safe.unsqueeze(2)).clamp(min=1e-3, max=1e3))
    log_dh = torch.log((h_safe.unsqueeze(1) / h_safe.unsqueeze(2)).clamp(min=1e-3, max=1e3))

    # xyxy for IoU and Containment
    x1 = cx - 0.5 * w_safe
    y1 = cy - 0.5 * h_safe
    x2 = cx + 0.5 * w_safe
    y2 = cy + 0.5 * h_safe

    inter_x1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))
    inter_y1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
    inter_x2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
    inter_y2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))

    inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    area_i = (w_safe * h_safe).unsqueeze(2)
    area_j = (w_safe * h_safe).unsqueeze(1)
    union = (area_i + area_j - inter_area).clamp(min=eps * eps)

    iou = inter_area / union
    contain = (inter_area / area_i.clamp(min=eps * eps)).clamp(0.0, 1.0)

    return torch.stack(
        [signed_dx, signed_dy, log_abs_dx, log_abs_dy, log_dw, log_dh, iou, contain],
        dim=-1,
    )


class GeometricRelationBias2D(nn.Module):
    """Zero-initialized MLP projecting 8D pairwise box geometry -> per-head attention bias."""

    def __init__(self, num_heads: int = 8, hidden_dim: int = 64, geo_dim: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.mlp = nn.Sequential(
            nn.Linear(geo_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_heads),
        )
        # Zero-init final projection so step-0 behavior == pretrained DINO_w_M2Doc
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.rel_gate = nn.Parameter(torch.ones(1))

    def forward(self, ref_boxes: Tensor, base_self_attn_mask: Optional[Tensor] = None) -> Tensor:
        """Return additive attention mask `[B * H, N, N]` combining `base_self_attn_mask` and 2D relation bias."""
        bs, num_q, _ = ref_boxes.shape
        with torch.no_grad():
            geo = compute_pairwise_box_geometry(ref_boxes.detach().float())
        geo = geo.to(dtype=self.mlp[0].weight.dtype)

        # The pairwise MLP runs on N*N (~1.2M with DN queries) pairs with a 64-d hidden layer;
        # storing its activations for all 6 decoder layers needs ~2.5 GB, so recompute in backward.
        if self.training and torch.is_grad_enabled():
            proj = torch.utils.checkpoint.checkpoint(self.mlp, geo, use_reentrant=False)
        else:
            proj = self.mlp(geo)
        # [B, N, N, H] -> [B, H, N, N]
        bias = proj.permute(0, 3, 1, 2).contiguous() * self.rel_gate
        bias = bias.view(bs * self.num_heads, num_q, num_q)

        if base_self_attn_mask is not None:
            if base_self_attn_mask.dtype == torch.bool:
                mask_float = torch.zeros_like(base_self_attn_mask, dtype=bias.dtype)
                mask_float = mask_float.masked_fill(base_self_attn_mask, -1e4)
            else:
                mask_float = base_self_attn_mask.to(dtype=bias.dtype)

            if mask_float.ndim == 2:
                bias = bias + mask_float.unsqueeze(0)
            else:
                bias = bias + mask_float

        return bias


def attach_relation_attention_to_dino(model: nn.Module, num_heads: int = 8, hidden_dim: int = 64) -> nn.Module:
    """Attach progressive 2D Geometric Relation Bias to every layer of `model.decoder`."""
    from mmdet.models.layers.transformer.utils import coordinate_to_encoding, inverse_sigmoid

    decoder = model.decoder
    num_layers = len(decoder.layers)
    decoder.rel_bias_layers = nn.ModuleList(
        [GeometricRelationBias2D(num_heads=num_heads, hidden_dim=hidden_dim) for _ in range(num_layers)]
    )

    def relation_decoder_forward(
        self,
        query: Tensor,
        value: Tensor,
        key_padding_mask: Tensor,
        self_attn_mask: Optional[Tensor],
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        reg_branches: nn.ModuleList,
        batch_data_samples=None,
        **kwargs,
    ):
        intermediate = []
        intermediate_reference_points = [reference_points]

        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 4:
                reference_points_input = (
                    reference_points[:, :, None]
                    * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
                )
            else:
                reference_points_input = reference_points[:, :, None] * valid_ratios[:, None]

            query_sine_embed = coordinate_to_encoding(reference_points_input[:, :, 0, :])
            query_pos = self.ref_point_head(query_sine_embed)

            # Progressive 2D Geometric Relation Bias at layer `lid`
            rel_attn_mask = self.rel_bias_layers[lid](
                reference_points[:, :, :4] if reference_points.shape[-1] == 4 else reference_points,
                base_self_attn_mask=self_attn_mask,
            )

            if getattr(self, "with_late_fusion", False):
                if lid == 5 and batch_data_samples is not None:
                    refpoints = reference_points_input[:, :, 0, :]
                    bs, num, _ = refpoints.shape
                    batch_text_features = torch.zeros(
                        [bs, num, self.embed_dims], device=refpoints.device, dtype=query.dtype
                    )
                    for i in range(bs):
                        sen_embeds = getattr(batch_data_samples[i], "sen_embeds", None)
                        img_meta = batch_data_samples[i].metainfo
                        if sen_embeds is not None:
                            text_bboxes = batch_data_samples[i].text_instances.text_bboxes
                            batch_text_features[i] = self.pred_bboxes_with_late_fusion(
                                refpoints[i], text_bboxes, sen_embeds, img_meta=img_meta
                            ).to(query.dtype)
                    mm_query = self.norm(batch_text_features * self.gamma + query)
                else:
                    mm_query = self.norm(query)
                layer_in = mm_query
            else:
                layer_in = query

            query = layer(
                layer_in,
                query_pos=query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=rel_attn_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs,
            )

            if reg_branches is not None:
                tmp = reg_branches[lid](query)
                new_reference_points = (tmp + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(query))
                intermediate_reference_points.append(new_reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points)
        return query, reference_points

    import types

    decoder.forward = types.MethodType(relation_decoder_forward, decoder)
    return model


def build_relation_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
    num_heads: int = 8,
    hidden_dim: int = 64,
) -> nn.Module:
    """Build Method 15 (Relation-DINO) from pretrained `DINO_w_M2Doc`."""
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device=device,
        load_pretrained=load_pretrained,
        auto_download=auto_download,
        freeze_backbone=freeze_backbone,
        freeze_grid_bert=freeze_grid_bert,
    )
    model = attach_relation_attention_to_dino(model, num_heads=num_heads, hidden_dim=hidden_dim)
    model.to(device)
    return model
