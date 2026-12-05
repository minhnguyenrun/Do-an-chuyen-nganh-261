"""Method 28 — BookFeat-DINO: LOO Frozen-Backbone Residual-Concat Book-Context Fusion on DINO+M2Doc.

Transfers the exact Residual-Concat Book-Context Fusion from Method 10 & Method 11 onto DINO+M2Doc:
- Reads precomputed float16 memmap LOO book visual features (`P4 [256, 40, 40]`, `P5 [256, 20, 20]`,
  `C:/doclaynet_cache/method10/full_book_ctx_{split}.npy`, ~0 MB RAM!).
- Applies a **Zero-Init Residual-Concat Fusion Block** (`Conv1x1(512->256) -> GN -> SiLU -> Conv3x3 -> GN -> SiLU -> Conv1x1(0)`)
  across DINO's 4 Neck scales (`P3-P6`) with training-time Context Dropout (p=0.1) to prevent book overfitting.
- Step-0 output == pretrained DINO+M2Doc 100%.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from methods.dino_common.dino_loader import build_base_dino_m2doc


class ResidualConcatBookFeatFusion(nn.Module):
    """Method 11-style Residual-Concat Fusion: `page_feat + delta(cat([page_feat, book_ctx]))` (zero-init)."""

    def __init__(self, embed_dims: int = 256, num_levels: int = 4, ctx_dropout: float = 0.1) -> None:
        super().__init__()
        self.ctx_dropout = ctx_dropout
        self.blocks = nn.ModuleList()
        for _ in range(num_levels):
            blk = nn.Sequential(
                nn.Conv2d(embed_dims * 2, embed_dims, kernel_size=1, bias=False),
                nn.GroupNorm(32, embed_dims),
                nn.SiLU(inplace=True),
                nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(32, embed_dims),
                nn.SiLU(inplace=True),
                nn.Conv2d(embed_dims, embed_dims, kernel_size=1, bias=False),
            )
            # Zero-init final conv -> step-0 output == pretrained DINO+M2Doc 100%
            nn.init.zeros_(blk[-1].weight)
            self.blocks.append(blk)

    def forward(
        self,
        neck_feats: Tuple[Tensor, ...],
        book_p4: Tensor,
        book_p5: Tensor,
    ) -> Tuple[Tensor, ...]:
        if self.training and self.ctx_dropout > 0.0:
            keep = (torch.rand((book_p4.shape[0], 1, 1, 1), device=book_p4.device) >= self.ctx_dropout).to(book_p4.dtype)
            book_p4 = book_p4 * keep
            book_p5 = book_p5 * keep

        fused = []
        for idx, feat in enumerate(neck_feats):
            src_ctx = book_p4 if idx < 2 else book_p5
            h, w = feat.shape[-2:]
            ctx_resized = F.interpolate(src_ctx, size=(h, w), mode="bilinear", align_corners=False)
            delta = self.blocks[idx](torch.cat([feat, ctx_resized], dim=1))
            fused.append(feat + delta)
        return tuple(fused)


def attach_book_feat_to_dino(model: nn.Module, ctx_dropout: float = 0.1) -> nn.Module:
    num_levels = getattr(model, "num_feature_levels", 4)
    embed_dims = getattr(model, "embed_dims", 256)
    model.book_feat_fusion = ResidualConcatBookFeatFusion(
        embed_dims=embed_dims, num_levels=num_levels, ctx_dropout=ctx_dropout
    )
    orig_forward_transformer = model.forward_transformer

    def book_feat_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None):
        if (
            batch_data_samples is not None
            and all(hasattr(ds, "book_feat_p4") and hasattr(ds, "book_feat_p5") for ds in batch_data_samples)
        ):
            bp4 = torch.stack([ds.book_feat_p4 for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            bp5 = torch.stack([ds.book_feat_p5 for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            img_feats = self.book_feat_fusion(img_feats, bp4, bp5)
        return orig_forward_transformer(img_feats, batch_data_samples)

    model.forward_transformer = types.MethodType(book_feat_forward_transformer, model)
    return model


def build_book_feat_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
    ctx_dropout: float = 0.1,
) -> nn.Module:
    model = build_base_dino_m2doc(
        weights_path=weights_path, device="cpu",
        load_pretrained=load_pretrained, freeze_backbone=freeze_backbone, auto_download=auto_download,
    )
    model = attach_book_feat_to_dino(model, ctx_dropout=ctx_dropout)
    if device is not None:
        model = model.to(device)
    return model
