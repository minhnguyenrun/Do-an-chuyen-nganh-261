"""Method 26 — BookMap-DINO: Leave-One-Out Spatial Book-Prior Heatmap Sidecar on DINO+M2Doc.

Transfers the proven 22-channel Book Spatial Sidecar from Method 8/9 onto DINO+M2Doc:
- Input: 22-ch LOO Book Layout Prior Heatmap `[B, 22, 80, 80]` = [11-ch LOO mean prior, 11-ch sharpened consistency prior]
  strictly excluding the current page (Zero-Leakage LOO).
- `BookHeatmapSidecarCNN`: encodes 22-ch prior -> 256-d multi-scale features fused into DINO's 4 Neck scales
  via Zero-Gated Residual (`feat_l + book_map_gates[l] * delta_l`, init 0 -> step-0 == pretrained DINO+M2Doc).
- Target errors: eliminates `Page-header <-> Section-header`, `Page-footer <-> Footnote/Text`, and lowers Merge GT rate.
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


class BookHeatmapSidecarCNN(nn.Module):
    """Multi-scale Zero-Gated CNN fusing 22-ch LOO Book Spatial Prior into DINO's 4 Neck levels."""

    def __init__(self, in_channels: int = 22, embed_dims: int = 256, num_levels: int = 4) -> None:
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
        # Zero-init gates -> exact pretrained DINO+M2Doc output at step 0
        self.book_map_gates = nn.Parameter(torch.zeros(num_levels))

    def forward(self, book_heatmap: Tensor, neck_feats: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        base = self.stem(book_heatmap)
        fused = []
        for idx, feat in enumerate(neck_feats):
            h, w = feat.shape[-2:]
            resized = F.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
            delta = self.level_convs[idx](resized)
            fused.append(feat + self.book_map_gates[idx] * delta)
        return tuple(fused)


def attach_book_map_to_dino(model: nn.Module) -> nn.Module:
    num_levels = getattr(model, "num_feature_levels", 4)
    embed_dims = getattr(model, "embed_dims", 256)
    model.book_map_sidecar = BookHeatmapSidecarCNN(in_channels=22, embed_dims=embed_dims, num_levels=num_levels)
    orig_forward_transformer = model.forward_transformer

    def book_map_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None):
        if batch_data_samples is not None and all(hasattr(ds, "book_heatmap") for ds in batch_data_samples):
            hmaps = torch.stack([ds.book_heatmap for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            img_feats = self.book_map_sidecar(hmaps, img_feats)
        return orig_forward_transformer(img_feats, batch_data_samples)

    model.forward_transformer = types.MethodType(book_map_forward_transformer, model)
    return model


def build_book_map_dino(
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
    model = attach_book_map_to_dino(model)
    if device is not None:
        model = model.to(device)
    return model
