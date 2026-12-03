"""Pretrained DINO_w_M2Doc loader and differential LR utilities (Windows + Colab compatible)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from methods.dino_common import ROOT_DIR

GDRIVE_DINO_M2DOC_R50_ID = "11ZwmLLqz-SaehUIsuZg5incXOTgqeIwF"


def setup_dino_env() -> None:
    """Register pure-PyTorch mmcv_shim and add mmdetection to sys.path."""
    dino_src = ROOT_DIR / "methods" / "dino_m2doc" / "src"
    if str(dino_src) not in sys.path:
        sys.path.insert(0, str(dino_src))
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    from mmcv_shim import setup_m2doc_environment

    setup_m2doc_environment()


def patch_m2doc_late_fusion_for_amp() -> None:
    """Run M2Doc late fusion in fp32 so the decoder works under torch.autocast.

    `DinoTransformerDecoderWithLateFusion.pred_bboxes_with_late_fusion` writes a bf16/fp16
    matmul result into an fp32 buffer (`layout_embeds[sen_masks] = ...`), which raises
    "Index put requires the source and destination dtypes match" under AMP. Disabling
    autocast inside it keeps the exact fp32 behaviour of the original model.
    """
    from mmdet.models.detectors.dino_w_m2doc import DinoTransformerDecoderWithLateFusion as Dec

    if getattr(Dec, "_amp_patched", False):
        return
    orig = Dec.pred_bboxes_with_late_fusion

    def pred_bboxes_with_late_fusion(self, refpoints, text_bboxes, text_embed, img_meta, iou_threash=0.5):
        with torch.autocast(device_type=refpoints.device.type, enabled=False):
            return orig(self, refpoints.float(), text_bboxes, text_embed.float(), img_meta, iou_threash)

    Dec.pred_bboxes_with_late_fusion = pred_bboxes_with_late_fusion
    Dec._amp_patched = True


def resolve_dino_weights(user_weights_path: Optional[Union[str, Path]] = None, auto_download: bool = True) -> Path:
    """Locate `dino_m2doc_r50.pth` across known project directories or download via gdown."""
    candidates: List[Path] = []
    if user_weights_path:
        candidates.append(Path(user_weights_path))
    candidates.extend(
        [
            ROOT_DIR / "methods" / "dino_m2doc" / "weights" / "dino_m2doc_r50.pth",
            ROOT_DIR / "methods" / "method3" / "weights" / "dino_m2doc_r50.pth",
            ROOT_DIR / "weights" / "dino_m2doc_r50.pth",
        ]
    )
    for path in candidates:
        if path.exists() and path.stat().st_size > 100_000_000:
            return path

    target = ROOT_DIR / "methods" / "dino_m2doc" / "weights" / "dino_m2doc_r50.pth"
    if not auto_download:
        raise FileNotFoundError(
            f"Could not find dino_m2doc_r50.pth. Checked: {[str(c) for c in candidates]}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError:
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown

    print(f"[dino_common] Downloading dino_m2doc_r50.pth -> {target}")
    gdown.download(id=GDRIVE_DINO_M2DOC_R50_ID, output=str(target), quiet=False)
    if not target.exists() or target.stat().st_size < 100_000_000:
        raise FileNotFoundError(f"Failed to download dino_m2doc_r50.pth to {target}")
    return target


def get_default_dino_config_path() -> Path:
    return (
        ROOT_DIR
        / "methods"
        / "m2doc"
        / "mmdetection"
        / "m2doc_config"
        / "dino-4scale_w_m2doc_r50_doclaynet_12epoch.py"
    )


def build_base_dino_m2doc(
    weights_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    load_pretrained: bool = True,
    auto_download: bool = True,
    freeze_backbone: bool = False,
    freeze_grid_bert: bool = True,
) -> nn.Module:
    """Build `DINO_w_M2Doc` and optionally load `dino_m2doc_r50.pth`."""
    setup_dino_env()

    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet.registry import MODELS

    init_default_scope("mmdet")

    cfg_path = Path(config_path) if config_path else get_default_dino_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"DINO+M2Doc config not found: {cfg_path}")

    cfg = Config.fromfile(str(cfg_path))
    if hasattr(cfg.model, "backbone") and "init_cfg" in cfg.model.backbone:
        cfg.model.backbone.init_cfg = None

    model = MODELS.build(cfg.model)
    patch_m2doc_late_fusion_for_amp()

    if load_pretrained:
        resolved = resolve_dino_weights(weights_path, auto_download=auto_download)
        ckpt = torch.load(str(resolved), map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(
            f"[dino_common] Loaded {resolved.name} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    if freeze_backbone and hasattr(model, "backbone"):
        for p in model.backbone.parameters():
            p.requires_grad = False
        model.backbone.eval()

    if freeze_grid_bert and hasattr(model, "grid_head"):
        for p in model.grid_head.parameters():
            p.requires_grad = False
        model.grid_head.eval()

    model.to(device)
    return model


def build_differential_param_groups(
    model: nn.Module,
    lr_backbone: float = 1e-5,
    lr_transformer: float = 5e-5,
    lr_new: float = 1.5e-4,
    weight_decay: float = 1e-4,
    new_module_keywords: Iterable[str] = (
        "rel_bias",
        "relation",
        "typo_",
        "ocr_query",
        "cell_snap",
        "struct_rel",
        "p2_",
        "hires_",
        "aux_",
        "gate",
    ),
) -> List[Dict[str, Any]]:
    """Create 3-tier differential LR parameter groups (backbone / transformer / new modules)."""
    new_kw = tuple(new_module_keywords)
    bb_params, tr_params, new_params = [], [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if any(k in lname for k in new_kw):
            new_params.append(param)
        elif "backbone" in lname or "grid_head" in lname:
            bb_params.append(param)
        else:
            tr_params.append(param)

    groups: List[Dict[str, Any]] = []
    if bb_params:
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone"})
    if tr_params:
        groups.append({"params": tr_params, "lr": lr_transformer, "weight_decay": weight_decay, "name": "transformer"})
    if new_params:
        groups.append({"params": new_params, "lr": lr_new, "weight_decay": weight_decay, "name": "new_modules"})
    return groups
