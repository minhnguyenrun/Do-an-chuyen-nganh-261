"""Method 18 — HiRes5S-DINO: 5-Scale High-Resolution DINO (P2 Stride-4) + Modern Backbone Option.

100% single-page (no book-context):
1. Adds P2 (stride 4) high-resolution feature map -> 5-scale pyramid (strides 4, 8, 16, 32, 64)
   to sharply recover thin/small text elements (`Footnote`, `Page-footer`, `Formula`, `Caption`).
2. Smart 4-scale -> 5-scale weight surgery: transfers 100% of pretrained `dino_m2doc_r50.pth`
   weights into levels 1..4 while cleanly zero-initializing level 0 (P2) attention weights & level_embed.
3. Optional modern pure-vision backbone (`convnext_small` / `swin_base` via `timm`) removing heavy mBERT.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from methods.dino_common.dino_loader import (
    get_default_dino_config_path,
    patch_m2doc_late_fusion_for_amp,
    resolve_dino_weights,
    setup_dino_env,
)


P2_ATTN_LOGIT_OFFSET = -4.0


def _expand_deform_attn_param(
    old_w: torch.Tensor,
    new_w: torch.Tensor,
    num_heads: int = 8,
    num_points: int = 4,
    is_attn_bias: bool = False,
) -> torch.Tensor:
    """Expand DeformableAttention `sampling_offsets` or `attention_weights` from 4 levels -> 5 levels.

    Pretrained levels [0..3] go to new levels [1..4]. The new level 0 (P2, stride 4) copies the
    stride-8 level so its sampling pattern / query dependence starts sensible. For the
    attention-weight bias the P2 logits are shifted by `P2_ATTN_LOGIT_OFFSET` (exp(-4) ~ 2% of
    the stride-8 weight): an all-zero init would NOT be neutral, because a zero logit still takes
    a sizeable share of the softmax over levels*points.
    """
    out = torch.zeros_like(new_w)
    if old_w.ndim == 2:
        # [H * L * P * D, C]
        c_in = old_w.shape[1]
        per_lvl = old_w.shape[0] // (num_heads * 4)
        old_view = old_w.view(num_heads, 4, per_lvl, c_in)
        new_view = out.view(num_heads, 5, per_lvl, c_in)
        new_view[:, 1:, :, :] = old_view
        new_view[:, 0, :, :] = old_view[:, 0, :, :]
        return new_view.reshape_as(new_w)
    elif old_w.ndim == 1:
        per_lvl = old_w.shape[0] // (num_heads * 4)
        old_view = old_w.view(num_heads, 4, per_lvl)
        new_view = out.view(num_heads, 5, per_lvl)
        new_view[:, 1:, :] = old_view
        new_view[:, 0, :] = old_view[:, 0, :] + (P2_ATTN_LOGIT_OFFSET if is_attn_bias else 0.0)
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
            merged[k] = _expand_deform_attn_param(
                old_v,
                new_v,
                num_heads=num_heads,
                num_points=num_points,
                is_attn_bias=("attention_weights" in k and k.endswith(".bias")),
            )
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


def _p2_decoder_forward_transformer(self, img_feats, batch_data_samples=None):
    """`DINO_w_M2Doc.forward_transformer` with the P2 map appended only to the decoder memory."""
    p2, feats = img_feats[0], tuple(img_feats[1:])
    encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(feats, batch_data_samples)
    encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict)
    tmp_dec_in, head_inputs_dict = self.pre_decoder(**encoder_outputs_dict, batch_data_samples=batch_data_samples)
    decoder_inputs_dict.update(tmp_dec_in)

    bs, _, h2, w2 = p2.shape
    p2_flat = p2.flatten(2).permute(0, 2, 1).to(decoder_inputs_dict["memory"].dtype)
    decoder_inputs_dict["memory"] = torch.cat([p2_flat, decoder_inputs_dict["memory"]], dim=1)
    mm = decoder_inputs_dict.get("memory_mask")
    if mm is not None:
        decoder_inputs_dict["memory_mask"] = torch.cat([mm.new_zeros((bs, h2 * w2)), mm], dim=1)
    ss = decoder_inputs_dict["spatial_shapes"]
    ss = torch.cat([ss.new_tensor([[h2, w2]]), ss], dim=0)
    decoder_inputs_dict["spatial_shapes"] = ss
    decoder_inputs_dict["level_start_index"] = torch.cat((ss.new_zeros((1,)), ss.prod(1).cumsum(0)[:-1]))
    vr = decoder_inputs_dict["valid_ratios"]
    decoder_inputs_dict["valid_ratios"] = torch.cat([vr[:, :1], vr], dim=1)
    decoder_inputs_dict["batch_data_samples"] = batch_data_samples

    decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
    head_inputs_dict.update(decoder_outputs_dict)
    return head_inputs_dict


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
    patch_m2doc_late_fusion_for_amp()
    cfg = Config.fromfile(str(get_default_dino_config_path()))
    if hasattr(cfg.model, "backbone") and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None

    if backbone_mode == "resnet50_p2dec":
        # P2 (stride 4) only as an extra *decoder* cross-attention level: the encoder keeps the
        # pretrained 4 levels (P3-P6), so two-stage proposals are unchanged and encoder cost stays
        # ~22k tokens instead of ~88k (the full 5-scale encoder does not fit an 8 GB GPU).
        cfg.model.decoder.layer_cfg.cross_attn_cfg.num_levels = 5
        cfg.model.backbone.out_indices = (0, 1, 2, 3)
        cfg.model.neck.in_channels = [256, 512, 1024, 2048]
        cfg.model.neck.num_outs = 5
        model = MODELS.build(cfg.model)
        if load_pretrained:
            resolved = resolve_dino_weights(weights_path, auto_download=auto_download)
            ckpt = torch.load(str(resolved), map_location="cpu", weights_only=False)
            new_sd = transfer_4scale_to_5scale_state_dict(ckpt.get("state_dict", ckpt), model.state_dict())
            model.load_state_dict(new_sd, strict=True)
        if freeze_grid_bert and hasattr(model, "grid_head"):
            for p in model.grid_head.parameters():
                p.requires_grad = False
            model.grid_head.eval()
        model.forward_transformer = types.MethodType(_p2_decoder_forward_transformer, model)
        if freeze_backbone and hasattr(model, "backbone"):
            for p in model.backbone.parameters():
                p.requires_grad = False
            model.backbone.eval()
        model.to(device)
        return model

    # Upgrade DINO from 4-scale (stride 8..64) -> 5-scale (stride 4..64).
    # `num_feature_levels` sizes `level_embed`; without it the model keeps 4 level embeddings and
    # crashes on the 5th level (and the 4->5 surgery silently copies them unshifted).
    cfg.model.num_feature_levels = 5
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
