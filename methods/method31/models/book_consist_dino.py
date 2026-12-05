"""Method 31 — BookConsist-DINO: Neighbor-Page Window Attention + Cross-Page Consistency Loss on DFINE-DINO.

Flagship Book-Context method combining three complementary strengths:
1. **D-FINE Sub-Pixel Localization** (Method 20, 4-scale FDR + GO-LSD): sharp boundary regression on thin
   text blocks (`Page-header`, `Page-footer`, `Footnote`, `Caption`) with 0 ms extra inference overhead.
2. **Zero-Gated Neighbor-Page Window Cross-Attention** (`NeighborWindowCrossAttention`): attends from the
   final DINO decoder queries `[B, Q, 256]` to Leave-One-Out neighbor-page tokens `[B, K, 18]` from pages
   `t±1, t±2` (encoding `[cx, cy, w, h, score, rel_offset, same_parity, one_hot_11]`). Captures local
   chapter structure and even/odd page parity (`page_no % 2`) without blurring across the whole book.
3. **Cross-Page Consistency Auxiliary Loss** (`loss_book_consist`): samples the parity-weighted neighbor
   prior heatmap `[11, 80, 80]` at predicted box centers `(cx, cy)` and gently aligns recurring template
   classes (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`) when strong neighbor
   agreement (`prior >= 0.70`) exists. Zero inference overhead.
- Strictly Zero-Leakage LOO & Zero-Init Neutral at step 0 (`neighbor_attn_gate = 0`, FDR zero-init).
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.method20.models.dfine_dino import build_dfine_dino

# Recurring book-template classes (0-based DocLayNet indices):
# 1=Footnote, 4=Page-footer, 5=Page-header, 7=Section-header, 10=Title
TEMPLATE_CLASS_INDICES = (1, 4, 5, 7, 10)


class NeighborWindowCrossAttention(nn.Module):
    """Zero-Gated Cross-Attention from DINO Decoder Queries `[B, Q, D]` to Neighbor-Page Tokens `[B, K, 18]`."""

    def __init__(self, token_dim: int = 18, embed_dims: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.token_proj = nn.Sequential(
            nn.Linear(token_dim, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(embed_dims)
        # Zero-init gate -> exact pretrained output at step 0
        self.neighbor_attn_gate = nn.Parameter(torch.zeros(1))

    def forward(self, query_feats: Tensor, neighbor_feats_list: List[Tensor]) -> Tensor:
        """Args: query_feats `[B, Q, D]`, neighbor_feats_list: list of `[K_b, 18]` tensors."""
        bs = query_feats.shape[0]
        device, dtype = query_feats.device, query_feats.dtype
        counts = [int(f.shape[0]) for f in neighbor_feats_list]
        max_k = max(counts) if counts else 0
        if max_k == 0:
            return query_feats

        padded = torch.zeros((bs, max_k, neighbor_feats_list[0].shape[-1]), device=device, dtype=dtype)
        key_pad_mask = torch.ones((bs, max_k), device=device, dtype=torch.bool)
        has_any = torch.zeros((bs,), device=device, dtype=torch.bool)

        for b, feat in enumerate(neighbor_feats_list):
            k = int(feat.shape[0])
            if k > 0:
                padded[b, :k] = feat.to(device=device, dtype=dtype)
                key_pad_mask[b, :k] = False
                has_any[b] = True
            else:
                key_pad_mask[b, 0] = False

        kv = self.token_proj(padded)
        attn_out, _ = self.cross_attn(query_feats, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        row_scale = has_any.view(bs, 1, 1).to(dtype)
        return query_feats + (self.neighbor_attn_gate * row_scale) * self.norm(attn_out)


def compute_book_consistency_loss(
    cls_logits: Tensor,
    pred_boxes_cxcywh: Tensor,
    batch_data_samples,
    prior_thresh: float = 0.70,
    score_thresh: float = 0.25,
    loss_weight: float = 0.15,
) -> Tensor:
    """Soft BCE alignment between predicted template-class logits and strong neighbor-page priors.

    Args:
        cls_logits: `[B, Q, 11]` final decoder classification logits (excluding DN queries).
        pred_boxes_cxcywh: `[B, Q, 4]` normalized predicted boxes `(cx, cy, w, h)` in `[0, 1]`.
        batch_data_samples: list of `DetDataSample` carrying `neighbor_heatmap [11, 80, 80]`.
    """
    device = cls_logits.device
    total_loss = cls_logits.new_tensor(0.0)
    valid = 0

    if batch_data_samples is None or not all(hasattr(ds, "neighbor_heatmap") for ds in batch_data_samples):
        return total_loss

    tpl_idx = torch.tensor(TEMPLATE_CLASS_INDICES, device=device, dtype=torch.long)

    for b, ds in enumerate(batch_data_samples):
        hm = ds.neighbor_heatmap.to(device=device, dtype=torch.float32)  # [11, 80, 80]
        if float(hm.max().item()) < prior_thresh:
            continue

        logits_b = cls_logits[b].float()        # [Q, 11]
        boxes_b = pred_boxes_cxcywh[b].detach().float()  # [Q, 4]
        probs_b = logits_b.sigmoid()
        active = probs_b.max(dim=-1).values >= score_thresh  # [Q]
        if not active.any():
            continue

        act_logits = logits_b[active]  # [M, 11]
        act_xy = boxes_b[active, :2]   # [M, 2] in [0, 1]
        # Convert [0, 1] -> [-1, 1] for F.grid_sample (x=cx, y=cy)
        grid = (act_xy * 2.0 - 1.0).view(1, -1, 1, 2)  # [1, M, 1, 2]
        sampled = F.grid_sample(hm.unsqueeze(0), grid, mode="bilinear", align_corners=False)  # [1, 11, M, 1]
        priors = sampled.squeeze(0).squeeze(-1).transpose(0, 1).clamp(0.0, 1.0)  # [M, 11]

        # Only enforce consistency on recurring template classes with high neighbor agreement
        tpl_priors = priors[:, tpl_idx]   # [M, T]
        tpl_logits = act_logits[:, tpl_idx]  # [M, T]
        strong_mask = tpl_priors >= prior_thresh
        if not strong_mask.any():
            continue

        target = tpl_priors[strong_mask].detach()
        loss_b = F.binary_cross_entropy_with_logits(tpl_logits[strong_mask], target, reduction="mean")
        total_loss = total_loss + loss_b
        valid += 1

    if valid == 0:
        return total_loss
    return (total_loss / float(valid)) * loss_weight


def attach_book_consist_to_dino(
    model: nn.Module,
    consist_weight: float = 0.15,
    prior_thresh: float = 0.70,
) -> nn.Module:
    embed_dims = getattr(model, "embed_dims", 256)
    model.neighbor_window_attn = NeighborWindowCrossAttention(token_dim=18, embed_dims=embed_dims)
    model._consist_weight = consist_weight
    model._consist_prior_thresh = prior_thresh

    orig_forward_decoder = model.forward_decoder
    orig_head_forward = model.bbox_head.forward
    orig_head_loss = model.bbox_head.loss

    def neighbor_forward_decoder(self, *args, **kwargs):
        out = orig_forward_decoder(*args, **kwargs)
        batch_data_samples = kwargs.get("batch_data_samples")
        if (
            isinstance(out, dict)
            and "hidden_states" in out
            and batch_data_samples is not None
            and any(hasattr(ds, "neighbor_feats") for ds in batch_data_samples)
        ):
            hs = out["hidden_states"]  # [L, B, Q, D]
            feats_list = [
                getattr(ds, "neighbor_feats", torch.zeros((0, 18), dtype=torch.float32))
                for ds in batch_data_samples
            ]
            refined_last = self.neighbor_window_attn(hs[-1], feats_list)
            out["hidden_states"] = torch.cat([hs[:-1], refined_last.unsqueeze(0)], dim=0)
        return out

    def consist_head_forward(self, hidden_states: Tensor, references: list):
        all_cls, all_bbox = orig_head_forward(hidden_states, references)
        if self.training:
            model._last_consist_cls = all_cls[-1]
            model._last_consist_bbox = all_bbox[-1]
        return all_cls, all_bbox

    def consist_head_loss(self, hidden_states: Tensor, references: list, enc_outputs_class, enc_outputs_coord,
                          batch_data_samples, dn_meta=None, **kwargs):
        losses = orig_head_loss(
            hidden_states, references, enc_outputs_class, enc_outputs_coord, batch_data_samples, dn_meta=dn_meta, **kwargs
        )
        if hasattr(model, "_last_consist_cls") and model._last_consist_cls is not None:
            num_dn = int(dn_meta["num_denoising_queries"]) if dn_meta is not None else 0
            cls_q = model._last_consist_cls[:, num_dn:, :]
            box_q = model._last_consist_bbox[:, num_dn:, :]
            losses["loss_book_consist"] = compute_book_consistency_loss(
                cls_logits=cls_q,
                pred_boxes_cxcywh=box_q,
                batch_data_samples=batch_data_samples,
                prior_thresh=model._consist_prior_thresh,
                loss_weight=model._consist_weight,
            )
            model._last_consist_cls = None
            model._last_consist_bbox = None
        return losses

    model.forward_decoder = types.MethodType(neighbor_forward_decoder, model)
    model.bbox_head.forward = types.MethodType(consist_head_forward, model.bbox_head)
    model.bbox_head.loss = types.MethodType(consist_head_loss, model.bbox_head)
    return model


def build_book_consist_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
    use_p2_decoder: bool = False,
    consist_weight: float = 0.15,
) -> nn.Module:
    model = build_dfine_dino(
        weights_path=weights_path,
        device="cpu",
        load_pretrained=load_pretrained,
        freeze_backbone=freeze_backbone,
        auto_download=auto_download,
        use_p2_decoder=use_p2_decoder,
    )
    model = attach_book_consist_to_dino(model, consist_weight=consist_weight)
    if device is not None:
        model = model.to(device)
    return model
