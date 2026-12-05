"""Method 27 — BookProto-DINO: Cross-Page 11-Class Style Prototype Cross-Attention on DINO+M2Doc.

Inspired by Comp-HRDoc / DocHieNet (2024-2025) & Prototype Memory Banks:
- Instead of averaging 2D feature maps across heterogeneous pages (which blurs when layouts differ),
  extracts **11 per-class Leave-One-Out Book Style Prototypes** `[B, 11, 16]` summarizing each class's
  typical position, size, aspect ratio, top/bottom band frequency, and parity match in the current book.
- Combines them with 11 learnable class prototype embeddings -> `[B, 11, 256]`.
- Inserts a lightweight **Zero-Gated Prototype Cross-Attention** right before `bbox_head` so every
  decoder query attends to the 11 style prototypes of its own book (`hidden[-1] += proto_gate * attn_out`).
- Step-0 output == pretrained DINO+M2Doc 100%; memory footprint ~11 KB/book.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


class BookPrototypeCrossAttention(nn.Module):
    """Zero-Gated Cross-Attention between DINO Decoder Queries `[B, Q, D]` and 11 Book Prototypes `[B, 11, 16]`."""

    def __init__(self, proto_dim: int = 16, embed_dims: int = 256, num_classes: int = 11, num_heads: int = 8) -> None:
        super().__init__()
        self.class_embeds = nn.Parameter(torch.randn(1, num_classes, embed_dims) * 0.02)
        self.proto_proj = nn.Sequential(
            nn.Linear(proto_dim, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(embed_dims)
        # Zero-init gate -> exact pretrained DINO+M2Doc output at step 0
        self.book_proto_gate = nn.Parameter(torch.zeros(1))

    def forward(self, query_feats: Tensor, book_proto: Tensor) -> Tensor:
        """Args: query_feats `[B, Q, D]`, book_proto `[B, 11, 16]` -> refined `[B, Q, D]`."""
        bs = query_feats.shape[0]
        kv = self.proto_proj(book_proto) + self.class_embeds.expand(bs, -1, -1)
        # Mask out absent classes (channel 0 == 0); keep at least class 0 unmasked if book has 0 priors
        present = book_proto[:, :, 0] > 0.5  # [B, 11]
        has_any = present.any(dim=1)         # [B]
        if not has_any.any():
            return query_feats

        safe_present = present.clone()
        empty = ~has_any
        if empty.any():
            safe_present[empty, 0] = True

        attn_out, _ = self.cross_attn(query_feats, kv, kv, key_padding_mask=~safe_present, need_weights=False)
        row_scale = has_any.view(bs, 1, 1).to(query_feats.dtype)
        return query_feats + (self.book_proto_gate * row_scale) * self.norm(attn_out)


def attach_book_proto_to_dino(model: nn.Module) -> nn.Module:
    embed_dims = getattr(model, "embed_dims", 256)
    model.book_proto_attn = BookPrototypeCrossAttention(proto_dim=16, embed_dims=embed_dims)
    orig_forward_decoder = model.forward_decoder

    def proto_forward_decoder(self, *args, **kwargs):
        out = orig_forward_decoder(*args, **kwargs)
        batch_data_samples = kwargs.get("batch_data_samples")
        if (
            isinstance(out, dict)
            and "hidden_states" in out
            and batch_data_samples is not None
            and all(hasattr(ds, "book_proto") for ds in batch_data_samples)
        ):
            hs = out["hidden_states"]  # [L, B, Q, D]
            protos = torch.stack([ds.book_proto for ds in batch_data_samples], dim=0).to(
                device=hs.device, dtype=hs.dtype
            )
            refined_last = self.book_proto_attn(hs[-1], protos)
            out["hidden_states"] = torch.cat([hs[:-1], refined_last.unsqueeze(0)], dim=0)
        return out

    model.forward_decoder = types.MethodType(proto_forward_decoder, model)
    return model


def build_book_proto_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
) -> nn.Module:
    model = build_base_dino_m2doc(
        weights_path=weights_path, device="cpu",
        load_pretrained=load_pretrained, freeze_backbone=freeze_backbone, auto_download=auto_download,
    )
    model = attach_book_proto_to_dino(model)
    if device is not None:
        model = model.to(device)
    return model
