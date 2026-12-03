"""Stage 01: Base RT-DETRv2 (docling-layout-heron) Detector for Method 13.

Uses the exact same pretrained RT-DETRv2 base model as Method 8 before training
(`docling-project/docling-layout-heron`), with frozen backbone and standard
objective RT-DETRv2 loss (VFL 1.0 + L1 5.0 + GIoU 2.0).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from transformers import RTDetrV2ForObjectDetection
from transformers.loss.loss_rt_detr import RTDetrLoss, _set_aux_loss

from methods.method13.common import BASE_MODEL


def gpu_photometric_augment(pixs: torch.Tensor) -> torch.Tensor:
    """Fast GPU photometric augmentation (brightness & contrast jitter) keeping box coords intact."""
    if not pixs.is_floating_point():
        pixs = pixs.float()
    b = pixs.shape[0]
    device = pixs.device
    alpha = torch.empty((b, 1, 1, 1), device=device, dtype=pixs.dtype).uniform_(0.88, 1.12)
    beta = torch.empty((b, 1, 1, 1), device=device, dtype=pixs.dtype).uniform_(-0.06, 0.06)
    return torch.clamp(pixs * alpha + beta, 0.0, 1.0)


def compute_objective_rtdetr_loss(
    criterion: RTDetrLoss,
    logits: torch.Tensor,
    labels: list[dict[str, torch.Tensor]],
    device: torch.device,
    pred_boxes: torch.Tensor,
    config,
    outputs_class=None,
    outputs_coord=None,
    enc_topk_logits=None,
    enc_topk_bboxes=None,
    denoising_meta_values=None,
):
    criterion.to(device)
    outputs_loss = {"logits": logits, "pred_boxes": pred_boxes}

    if config.auxiliary_loss:
        if denoising_meta_values is not None:
            dn_out_coord, outputs_coord = torch.split(outputs_coord, denoising_meta_values["dn_num_split"], dim=2)
            dn_out_class, outputs_class = torch.split(outputs_class, denoising_meta_values["dn_num_split"], dim=2)
            outputs_loss["logits"] = outputs_class[:, -1]
            outputs_loss["pred_boxes"] = outputs_coord[:, -1]

        auxiliary_outputs = _set_aux_loss(
            outputs_class[:, :-1].transpose(0, 1),
            outputs_coord[:, :-1].transpose(0, 1),
        )
        outputs_loss["auxiliary_outputs"] = auxiliary_outputs
        outputs_loss["auxiliary_outputs"].extend(_set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))
        if denoising_meta_values is not None:
            outputs_loss["dn_auxiliary_outputs"] = _set_aux_loss(
                dn_out_class.transpose(0, 1),
                dn_out_coord.transpose(0, 1),
            )
            outputs_loss["denoising_meta_values"] = denoising_meta_values

    loss_dict = criterion(outputs_loss, labels)
    loss = sum(loss_dict.values())
    return loss, loss_dict


class Stage01RTDetrDetector(nn.Module):
    """RT-DETRv2 (docling-layout-heron) single-page baseline detector."""

    def __init__(
        self,
        pretrained_model_path: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        model_name = pretrained_model_path or BASE_MODEL
        print(f"[Stage01] Loading pretrained RT-DETRv2 from: {model_name}")
        try:
            self.rtdetr = RTDetrV2ForObjectDetection.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.rtdetr = RTDetrV2ForObjectDetection.from_pretrained(model_name)

        self.config = self.rtdetr.config
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.rtdetr.model.backbone.parameters():
                p.requires_grad = False
            self.rtdetr.model.backbone.eval()

        self.criterion = RTDetrLoss(self.config)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.rtdetr.model.backbone.eval()
        return self

    def count_parameters(self) -> dict[str, int]:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[List[dict[str, torch.Tensor]]] = None,
    ) -> dict[str, torch.Tensor]:
        device = pixel_values.device
        outputs = self.rtdetr.model(pixel_values, labels=labels)

        denoising_meta_values = outputs.denoising_meta_values if self.training else None
        outputs_class = outputs.intermediate_logits
        outputs_coord = outputs.intermediate_reference_points
        pred_logits = outputs_class[:, -1]
        pred_boxes = outputs_coord[:, -1]

        result = {
            "logits": pred_logits,
            "pred_boxes": pred_boxes,
            "loss": None,
            "loss_dict": None,
        }

        if labels is not None:
            loss, loss_dict = compute_objective_rtdetr_loss(
                criterion=self.criterion,
                logits=pred_logits,
                labels=labels,
                device=device,
                pred_boxes=pred_boxes,
                config=self.config,
                outputs_class=outputs_class,
                outputs_coord=outputs_coord,
                enc_topk_logits=outputs.enc_topk_logits,
                enc_topk_bboxes=outputs.enc_topk_bboxes,
                denoising_meta_values=denoising_meta_values,
            )
            result["loss"] = loss
            result["loss_dict"] = loss_dict

        return result
