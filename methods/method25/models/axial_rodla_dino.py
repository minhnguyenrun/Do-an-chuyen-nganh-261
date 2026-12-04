"""Method 25 — Axial-RoDLA-DINO: Strip/Axial Attention + Document Perturbation Robustness.

Inspired by:
- DocLayout-YOLO (2024/2025): Global-to-Local Axis-Aware Attention (horizontal & vertical strips).
- RoDLA (CVPR 2024): Robust Document Layout Analyzer evaluated under real-world document
  perturbations (blur, JPEG noise, shadow/contrast jitter, scan degradation — DocLayNet-P style).

Key innovations (100% single-page, zero book-context):
1. `AxialStripAttentionBlock`: dual-branch Horizontal Strip Pooling `(1 x W)` (captures full-row
   headers, footers, captions) + Vertical Strip Pooling `(H x 1)` (captures column boundaries,
   margins, list alignments) + Depthwise local refinement + **Zero-Gated Residual** (`feat + gate * delta`)
   injected into all 4 DINO Neck levels -> step-0 output == pretrained DINO+M2Doc 100%.
2. `DocumentPerturbationDataset`: realistic scan/camera perturbation wrapper (Gaussian blur,
   brightness/contrast/shadow gradient, salt-and-pepper/sensor noise) for robust training AND
   perturbed robustness testing (`--eval-perturbed`).
"""

from __future__ import annotations

import random
import types
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from methods.dino_common.dino_loader import build_base_dino_m2doc


class AxialStripAttentionBlock(nn.Module):
    """Lightweight Horizontal + Vertical Strip Pooling Attention with Zero-Gated Residual."""

    def __init__(self, channels: int = 256, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 32)
        self.h_conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
        self.local_dw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(16, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        # Zero-init gate so step-0 behavior == pretrained DINO+M2Doc 100%
        self.axial_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, H, W]
        h_pool = x.mean(dim=2, keepdim=True)  # [B, C, 1, W] -> column profile
        v_pool = x.mean(dim=3, keepdim=True)  # [B, C, H, 1] -> row profile
        attn = torch.sigmoid(self.h_conv(h_pool) + self.v_conv(v_pool))
        delta = self.local_dw(x * attn)
        return x + self.axial_gate * delta


class MultiLevelAxialNeckEnhancer(nn.Module):
    """Applies `AxialStripAttentionBlock` independently across all DINO Neck feature levels."""

    def __init__(self, num_levels: int = 4, channels: int = 256) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([AxialStripAttentionBlock(channels=channels) for _ in range(num_levels)])

    def forward(self, feats: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        return tuple(blk(f) for blk, f in zip(self.blocks, feats))


class DocumentPerturbationDataset(Dataset):
    """RoDLA-style realistic document degradation wrapper (pure tensor ops, works on any split).

    Applies controlled scan/photo degradations (lighting/shadow gradient, contrast shift,
    Gaussian blur, sensor noise) without altering bounding-box geometry.
    """

    def __init__(self, base_dataset: Dataset, perturb_prob: float = 0.5, severity: float = 1.0) -> None:
        self.base = base_dataset
        self.perturb_prob = perturb_prob
        self.severity = severity

    def __len__(self) -> int:
        return len(self.base)

    def _apply_perturbation(self, img: Tensor) -> Tensor:
        # img: [3, H, W] uint8 or float
        orig_dtype = img.dtype
        x = img.float()
        is_255 = x.max() > 1.5
        if is_255:
            x = x / 255.0

        s = self.severity
        # 1) Contrast / brightness jitter
        if random.random() < 0.7:
            alpha = 1.0 + random.uniform(-0.22 * s, 0.22 * s)
            beta = random.uniform(-0.10 * s, 0.10 * s)
            x = (x - 0.5) * alpha + 0.5 + beta

        # 2) Directional illumination / shadow gradient (common in phone scans)
        if random.random() < 0.5:
            _, h, w = x.shape
            grad = torch.linspace(1.0 - 0.18 * s, 1.0 + 0.08 * s, steps=w, device=x.device).view(1, 1, w)
            if random.random() < 0.5:
                grad = torch.flip(grad, dims=[2])
            x = x * grad

        # 3) Mild Gaussian-like box blur (simulating out-of-focus scan)
        if random.random() < 0.4:
            x = F.avg_pool2d(x.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)

        # 4) Additive sensor noise
        if random.random() < 0.5:
            x = x + torch.randn_like(x) * (0.025 * s)

        x = x.clamp(0.0, 1.0)
        if is_255:
            x = (x * 255.0).round()
        return x.to(dtype=orig_dtype)

    def __getitem__(self, idx: int):
        sample = self.base[idx]
        if random.random() < self.perturb_prob:
            sample = dict(sample)
            sample["inputs"] = self._apply_perturbation(sample["inputs"])
        return sample


def attach_axial_attention_to_dino(model: nn.Module) -> nn.Module:
    """Attach `MultiLevelAxialNeckEnhancer` right before `model.forward_transformer`."""
    num_levels = getattr(model, "num_feature_levels", 4)
    embed_dims = getattr(model, "embed_dims", 256)
    model.axial_enhancer = MultiLevelAxialNeckEnhancer(num_levels=num_levels, channels=embed_dims)
    orig_forward_transformer = model.forward_transformer

    def axial_forward_transformer(self, img_feats: Tuple[Tensor, ...], batch_data_samples=None):
        img_feats = self.axial_enhancer(img_feats)
        return orig_forward_transformer(img_feats, batch_data_samples)

    model.forward_transformer = types.MethodType(axial_forward_transformer, model)
    return model


def build_axial_rodla_dino(
    weights_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_pretrained: bool = True,
    freeze_backbone: bool = False,
    auto_download: bool = True,
) -> nn.Module:
    """Build Method 25 — Axial-RoDLA-DINO (Zero-Gated Axial Strip Attention on 4-scale Neck)."""
    model = build_base_dino_m2doc(
        weights_path=weights_path,
        device="cpu",
        load_pretrained=load_pretrained,
        freeze_backbone=freeze_backbone,
        auto_download=auto_download,
    )
    model = attach_axial_attention_to_dino(model)
    if device is not None:
        model = model.to(device)
    return model
