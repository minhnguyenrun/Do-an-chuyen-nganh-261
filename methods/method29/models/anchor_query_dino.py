"""Method 29 — AnchorQuery-DINO: Few-Shot Book Anchor-Page Query Injection & Cross-Attention on DINO+M2Doc.

Inspired by Few-Shot Template Prompting & Visual In-Context Learning for Document Layout:
- Samples 3-5 evenly-spaced Leave-One-Out anchor pages from the same book (`BookContextStore.get_loo_anchor_boxes`)
  and extracts up to `K=48` recurring layout anchor boxes `[K, 4]` + 16D descriptors `[K, 16]`
  (normalized `[cx, cy, w, h]`, base confidence, 11-class one-hot), prioritizing recurring template classes
  (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`, `Caption`).
- Two Zero-Init components on `DINO+M2Doc`:
  1. **Zero-Gated Anchor Query Injection (`pre_decoder`)**: softly blends the lowest-ranked tail encoder
     proposals toward book anchor boxes via `g = tanh(book_anchor_box_gate)` (init 0) and injects
     projected 16D anchor descriptors via `book_anchor_query_gate` (init 0).
  2. **Zero-Gated Late Anchor Cross-Attention (`forward_decoder`)**: allows all decoder queries at the
     final layer to cross-attend to the book's anchor layout tokens (`hidden[-1] += book_anchor_attn_gate * norm(attn)`).
- Exact step-0 neutrality: matches pretrained `DINO+M2Doc` 100% at step 0, with non-zero gradients from step 1.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


class BookAnchorCrossAttention(nn.Module):
    """Zero-Gated Cross-Attention from DINO Decoder Queries `[B, Q, D]` to LOO Book Anchor Tokens `[B, K_max, 16]`."""

    def __init__(self, anchor_dim: int = 16, embed_dims: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(embed_dims)
        # Zero-init gates -> exact pretrained DINO+M2Doc output at step 0
        self.book_anchor_attn_gate = nn.Parameter(torch.zeros(1))
        self.book_anchor_box_gate = nn.Parameter(torch.zeros(1))
        self.book_anchor_query_gate = nn.Parameter(torch.zeros(1))

    def encode_anchors(self, anchor_feats: Tensor) -> Tensor:
        return self.anchor_proj(anchor_feats)

    def forward(self, query_feats: Tensor, anchor_feats_list: List[Tensor]) -> Tensor:
        """Args: query_feats `[B, Q, D]`, anchor_feats_list: list of `[K_b, 16]` tensors."""
        bs = query_feats.shape[0]
        device, dtype = query_feats.device, query_feats.dtype
        counts = [int(f.shape[0]) for f in anchor_feats_list]
        max_k = max(counts) if counts else 0
        if max_k == 0:
            return query_feats

        padded = torch.zeros((bs, max_k, anchor_feats_list[0].shape[-1]), device=device, dtype=dtype)
        key_pad_mask = torch.ones((bs, max_k), device=device, dtype=torch.bool)
        has_any = torch.zeros((bs,), device=device, dtype=torch.bool)

        for b, feat in enumerate(anchor_feats_list):
            k = int(feat.shape[0])
            if k > 0:
                padded[b, :k] = feat.to(device=device, dtype=dtype)
                key_pad_mask[b, :k] = False
                has_any[b] = True
            else:
                # Unmask index 0 for empty rows to prevent NaN in softmax; masked out by row_scale
                key_pad_mask[b, 0] = False

        kv = self.anchor_proj(padded)
        attn_out, _ = self.cross_attn(query_feats, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        row_scale = has_any.view(bs, 1, 1).to(dtype)
        return query_feats + (self.book_anchor_attn_gate * row_scale) * self.norm(attn_out)


def attach_book_anchor_to_dino(model: nn.Module, max_anchor_queries: int = 48) -> nn.Module:
    embed_dims = getattr(model, "embed_dims", 256)
    model.book_anchor_module = BookAnchorCrossAttention(anchor_dim=16, embed_dims=embed_dims)
    model.max_anchor_queries = max_anchor_queries

    orig_pre_decoder = model.pre_decoder
    orig_forward_decoder = model.forward_decoder

    def anchor_pre_decoder(self, memory: Tensor, memory_mask: Tensor, spatial_shapes: Tensor, batch_data_samples=None):
        decoder_inputs_dict, head_inputs_dict = orig_pre_decoder(
            memory=memory,
            memory_mask=memory_mask,
            spatial_shapes=spatial_shapes,
            batch_data_samples=batch_data_samples,
        )
        if batch_data_samples is None or not any(hasattr(ds, "book_anchor_boxes") for ds in batch_data_samples):
            return decoder_inputs_dict, head_inputs_dict

        ref_pts = decoder_inputs_dict["reference_points"].clone()
        query = decoder_inputs_dict["query"].clone()
        dn_meta = head_inputs_dict.get("dn_meta") or {}
        num_dn = int(dn_meta.get("num_denoising_queries", 0))

        box_g = torch.tanh(self.book_anchor_module.book_anchor_box_gate).to(ref_pts.dtype)
        qry_g = self.book_anchor_module.book_anchor_query_gate.to(query.dtype)

        for b, ds in enumerate(batch_data_samples):
            abox = getattr(ds, "book_anchor_boxes", None)
            afeat = getattr(ds, "book_anchor_feats", None)
            if abox is None or afeat is None or abox.shape[0] == 0:
                continue
            k = min(int(abox.shape[0]), self.max_anchor_queries, ref_pts.shape[1] - num_dn)
            if k <= 0:
                continue
            start_idx = ref_pts.shape[1] - k
            ab = abox[:k].to(device=ref_pts.device, dtype=ref_pts.dtype)
            af = afeat[:k].to(device=query.device, dtype=query.dtype)
            ref_pts[b, start_idx:, :4] = (
                ref_pts[b, start_idx:, :4] + box_g * (ab - ref_pts[b, start_idx:, :4])
            ).clamp(1e-4, 1.0 - 1e-4)
            query[b, start_idx:, :] = query[b, start_idx:, :] + qry_g * self.book_anchor_module.encode_anchors(af)

        decoder_inputs_dict["reference_points"] = ref_pts
        decoder_inputs_dict["query"] = query
        return decoder_inputs_dict, head_inputs_dict

    def anchor_forward_decoder(self, *args, **kwargs):
        out = orig_forward_decoder(*args, **kwargs)
        batch_data_samples = kwargs.get("batch_data_samples")
        if (
            isinstance(out, dict)
            and "hidden_states" in out
            and batch_data_samples is not None
            and any(hasattr(ds, "book_anchor_feats") for ds in batch_data_samples)
        ):
            hs = out["hidden_states"]  # [L, B, Q, D]
            feats_list = [
                getattr(ds, "book_anchor_feats", torch.zeros((0, 16), dtype=torch.float32))
                for ds in batch_data_samples
            ]
            refined_last = self.book_anchor_module(hs[-1], feats_list)
            out["hidden_states"] = torch.cat([hs[:-1], refined_last.unsqueeze(0)], dim=0)
        return out

    model.pre_decoder = types.MethodType(anchor_pre_decoder, model)
    model.forward_decoder = types.MethodType(anchor_forward_decoder, model)
    return model


def build_book_anchor_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
    max_anchor_queries: int = 48,
) -> nn.Module:
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device="cpu",
        load_pretrained=load_pretrained,
        freeze_backbone=freeze_backbone,
        auto_download=auto_download,
    )
    model = attach_book_anchor_to_dino(model, max_anchor_queries=max_anchor_queries)
    if device is not None:
        model = model.to(device)
    return model
