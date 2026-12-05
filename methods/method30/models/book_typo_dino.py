"""Method 30 — BookTypo-DINO: Book-Normalized Typography & Page-Parity Grid Sidecar on DINO+M2Doc.

Upgrades Method 17's single-page Typography Grid into a Book-Normalized 12-channel spatial tensor `[B, 12, 128, 128]`:
- Channels 0..7: OCR occupancy, height relative to **Book Median Font Height** (`h / book_median_h`),
  `h / book_p90_h` heading indicator, char density, aspect ratio, y-pos, left-x, centering.
  (Fixes single-page font-scale ambiguity: e.g., a page containing only a Title + Table no longer mistakes
  table headers for body text or vice versa because font height is normalized against the entire book's
  unlabeled OCR statistics.)
- Channels 8..10: Gaussian proximity to the book's recurring `header_y`, `footer_y`, and `left_margin`.
- Channel 11: Even/odd page parity (`page_no % 2`) for mirrored left/right book margins and running headers.
- `BookTypographySidecarCNN`: lightweight multi-scale CNN with Zero-Gated Residual fusion into DINO's 4 Neck
  levels (`feat_l + book_typo_gates[l] * delta_l`, init 0 -> exact pretrained DINO+M2Doc at step 0).
- Fully Zero-Leakage: uses only unlabeled PDF/OCR cell coordinates from the book + `page_no` metadata.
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


class BookTypographySidecarCNN(nn.Module):
    """Multi-scale Zero-Gated CNN fusing 12-ch Book-Normalized Typography Grid into DINO's 4 Neck levels."""

    def __init__(self, in_channels: int = 12, embed_dims: int = 256, num_levels: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, embed_dims, kernel_size=3, padding=1, bias=False),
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
        self.book_typo_gates = nn.Parameter(torch.zeros(num_levels))

    def forward(self, book_typo_grid: Tensor, neck_feats: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        base = self.stem(book_typo_grid)
        fused = []
        for idx, feat in enumerate(neck_feats):
            h, w = feat.shape[-2:]
            resized = F.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
            delta = self.level_convs[idx](resized)
            fused.append(feat + self.book_typo_gates[idx] * delta)
        return tuple(fused)


def attach_book_typo_to_dino(model: nn.Module) -> nn.Module:
    num_levels = getattr(model, "num_feature_levels", 4)
    embed_dims = getattr(model, "embed_dims", 256)
    model.book_typo_sidecar = BookTypographySidecarCNN(in_channels=12, embed_dims=embed_dims, num_levels=num_levels)
    orig_forward_transformer = model.forward_transformer

    def book_typo_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None):
        if batch_data_samples is not None and all(hasattr(ds, "book_typo_grid") for ds in batch_data_samples):
            grids = torch.stack([ds.book_typo_grid for ds in batch_data_samples], dim=0).to(
                device=img_feats[0].device, dtype=img_feats[0].dtype
            )
            img_feats = self.book_typo_sidecar(grids, img_feats)
        return orig_forward_transformer(img_feats, batch_data_samples)

    model.forward_transformer = types.MethodType(book_typo_forward_transformer, model)
    return model


def build_book_typo_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
) -> nn.Module:
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device="cpu",
        load_pretrained=load_pretrained,
        freeze_backbone=freeze_backbone,
        auto_download=auto_download,
    )
    model = attach_book_typo_to_dino(model)
    if device is not None:
        model = model.to(device)
    return model
