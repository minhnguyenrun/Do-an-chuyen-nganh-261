"""Method 18 — HiRes5S-DINO: 5-Scale High-Resolution DINO (P2 Stride-4) + Modern Backbone Option.

100% single-page (no book-context):
1. Adds P2 (stride 4) high-resolution feature map -> 5-scale pyramid (strides 4, 8, 16, 32, 64)
   to sharply recover thin/small text elements (`Footnote`, `Page-footer`, `Formula`, `Caption`).
2. Smart 4-scale -> 5-scale weight surgery: transfers 100% of pretrained `dino_m2doc_r50.pth`
   weights into levels 1..4 while cleanly zero-initializing level 0 (P2) attention weights & level_embed.
3. Optional modern pure-vision backbone (`convnext_small` / `swin_base` via `timm`) removing heavy mBERT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from methods.dino_common.dino_loader import (
    get_default_dino_config_path,
    resolve_dino_weights,
    setup_dino_env,
)


def _expand_deform_attn_param(old_w: torch.Tensor, new_w: torch.Tensor, num_heads: int = 8, num_points: int = 4) -> torch.Tensor:
    """Expand DeformableAttention `sampling_offsets` or `attention_weights` from 4 levels -> 5 levels.

    Copies pretrained levels [0..3] into new levels [1..4] and zero-initializes new level 0 (P2).
    """
    out = torch.zeros_like(new_w)
    if old_w.ndim == 2:
        # [H * L * P * D, C]
        c_in = old_w.shape[1]
        per_lvl = old_w.shape[0] // (num_heads * 4)
        old_view = old_w.view(num_heads, 4, per_lvl, c_in)
        new_view = out.view(num_heads, 5, per_lvl, c_in)
        new_view[:, 1:, :, :] = old_view
        return new_view.reshape_as(new_w)
    elif old_w.ndim == 1:
        per_lvl = old_w.shape[0] // (num_heads * 4)
        old_view = old_w.view(num_heads, 4, per_lvl)
        new_view = out.view(num_heads, 5, per_lvl)
        new_view[:, 1:, :] = old_view
        return new_view.reshape_as(new_w)
    return out


def transfer_4scale_to_5scale_state_dict(
    old_sd: Dict[str, torch.Tensor],
    new_sd: Dict[str, torch.Tensor],
    num_heads: int = 8,
    num_points: int = 4,
) -> Dict[str, torch.Tensor]:
    """Transfer pretrained 4-scale `dino_m2doc_r50.pth` weights into a 5-scale (P2-P6) model."""
    merged = {k: v.clone() for k, v in new_sd.items()}
    transferred = 0

    for k, old_v in old_sd.items():
        # Shift neck.convs.{0,1,2} -> neck.convs.{1,2,3} because index 0 is now P2 (256-ch)
        if k.startswith("neck.convs."):
            parts = k.split(".")
            old_idx = int(parts[2])
            parts[2] = str(old_idx + 1)
            new_k = ".".join(parts)
            if new_k in merged and merged[new_k].shape == old_v.shape:
                merged[new_k] = old_v.clone()
                transferred += 1
            continue

        if k not in merged:
            continue

        new_v = merged[k]
        if old_v.shape == new_v.shape:
            merged[k] = old_v.clone()
            transferred += 1
        elif k == "level_embed" and old_v.shape[0] == 4 and new_v.shape[0] == 5:
            out = torch.zeros_like(new_v)
            out[1:, :] = old_v
            merged[k] = out
            transferred += 1
        elif ("sampling_offsets" in k or "attention_weights" in k) and (old_v.shape[0] * 5 == new_v.shape[0] * 4):
            merged[k] = _expand_deform_attn_param(old_v, new_v, num_heads=num_heads, num_points=num_points)
            transferred += 1

    print(f"[method18] 4-scale -> 5-scale weight surgery transferred {transferred}/{len(merged)} tensors.")
    return merged


class TimmBackboneAdapter(nn.Module):
    """Wrap any `timm` feature-pyramid backbone (`convnext_small`, `swin_base`, etc.) for 5-scale DINO."""

    def __init__(self, timm_name: str = "convnext_small.fb_in22k_ft_in1k_384", pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.net = timm.create_model(timm_name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        self.out_channels: Tuple[int, ...] = tuple(self.net.feature_info.channels())

    def forward(self, x: torch.Tensor, batch_grids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
        feats = self.net(x)
        # Ensure NCHW (Swin models in timm can return NHWC)
        out = []
        for f, ch in zip(feats, self.out_channels):
            if f.ndim == 4 and f.shape[1] != ch and f.shape[-1] == ch:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return tuple(out)

    def forward_wo_early_fusion(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.forward(x)


def build_hires5s_dino(
    backbone_mode: str = "resnet50_5scale",
    timm_backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
    weights_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
) -> nn.Module:
    """Build Method 18 (HiRes5S-DINO) with 5 feature levels (P2 stride-4 through P6 stride-64).

    Args:
        backbone_mode:
            - `"resnet50_5scale"`: ResNet-50 + M2Doc with P2 (stride 4) added and 4->5 scale weight surgery.
            - `"timm_5scale"`: Pure-vision modern `timm` backbone (e.g. ConvNeXt-Small / Swin-Base), no mBERT.
    """
    setup_dino_env()

    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet.registry import MODELS

    init_default_scope("mmdet")
    cfg = Config.fromfile(str(get_default_dino_config_path()))
    if hasattr(cfg.model, "backbone") and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None

    # Upgrade DINO from 4-scale (stride 8..64) -> 5-scale (stride 4..64)
    cfg.model.encoder.layer_cfg.self_attn_cfg.num_levels = 5
    cfg.model.decoder.layer_cfg.cross_attn_cfg.num_levels = 5

    if backbone_mode == "resnet50_5scale":
        cfg.model.backbone.out_indices = (0, 1, 2, 3)  # P2(256), P3(512), P4(1024), P5(2048)
        cfg.model.neck.in_channels = [256, 512, 1024, 2048]
        cfg.model.neck.num_outs = 5
        model = MODELS.build(cfg.model)

        if load_pretrained:
            resolved = resolve_dino_weights(weights_path, auto_download=auto_download)
            ckpt = torch.load(str(resolved), map_location="cpu", weights_only=False)
            old_sd = ckpt.get("state_dict", ckpt)
            new_sd = transfer_4scale_to_5scale_state_dict(old_sd, model.state_dict())
            model.load_state_dict(new_sd, strict=True)

        if freeze_grid_bert and hasattr(model, "grid_head"):
            for p in model.grid_head.parameters():
                p.requires_grad = False
            model.grid_head.eval()

    elif backbone_mode == "timm_5scale":
        timm_bb = TimmBackboneAdapter(timm_name=timm_backbone_name, pretrained=load_pretrained)
        cfg.model.type = "DINO"
        cfg.model.pop("grid_layers", None)
        cfg.model.decoder.pop("with_late_fusion", None)
        cfg.model.decoder.pop("grid_dims", None)
        cfg.model.backbone.out_indices = (0, 1, 2, 3)
        cfg.model.neck.in_channels = list(timm_bb.out_channels)
        cfg.model.neck.num_outs = 5
        model = MODELS.build(cfg.model)
        model.backbone = timm_bb
    else:
        raise ValueError(f"Unsupported backbone_mode: {backbone_mode}")

    if freeze_backbone and hasattr(model, "backbone"):
        for p in model.backbone.parameters():
            p.requires_grad = False
        model.backbone.eval()

    model.to(device)
    return model
