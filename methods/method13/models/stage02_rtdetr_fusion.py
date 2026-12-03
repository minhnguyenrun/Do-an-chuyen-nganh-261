"""Stage 02 & 03.2: RT-DETRv2 + Early (Heatmap + OCR) + Late (Anchor Cross-Attention)."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from methods.method13.models.stage01_rtdetr import Stage01RTDetrDetector


class EarlyRTDetrSidecarCNN(nn.Module):
    """Multi-scale CNN encoding 19-ch [11 Book Heatmap + 8 OCR Grid] -> [256@80, 256@40, 256@20]."""

    def __init__(self, in_channels: int = 19, d_model: int = 256):
        super().__init__()
        self.stage0 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stage0(x)   # [B, 256, 80, 80]
        s1 = self.stage1(s0)  # [B, 256, 40, 40]
        s2 = self.stage2(s1)  # [B, 256, 20, 20]
        return [s0, s1, s2]


class LateRTDetrAnchorCrossAttention(nn.Module):
    """Zero-gated Cross-Attention between Encoder P5 spatial tokens and Book Anchor Boxes."""

    def __init__(self, anchor_dim: int = 16, feat_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
        )
        self.attn = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(feat_dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        feat_p5: torch.Tensor,
        anchor_mem: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        has_any = anchor_mask.any(dim=1)
        if not has_any.any():
            return feat_p5

        bs, c, h, w = feat_p5.shape
        q = feat_p5.flatten(2).transpose(1, 2)  # [B, 400, 256]
        kv = self.anchor_proj(anchor_mem.to(feat_p5.dtype))

        safe_mask = anchor_mask.clone()
        empty_rows = ~has_any
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=~safe_mask, need_weights=False)
        row_valid = has_any.view(-1, 1, 1).to(feat_p5.dtype)
        fused_q = q + (self.gate * row_valid) * self.norm(attn_out)
        return fused_q.transpose(1, 2).view(bs, c, h, w)


class AnchorGuidedQueryInjector(nn.Module):
    """Build Anchor-Guided Queries from Book Anchor BBoxes and place them at the front of Decoder queries."""

    def __init__(self, anchor_dim: int = 16, d_model: int = 256, max_guided: int = 32):
        super().__init__()
        self.max_guided = max_guided
        self.query_proj = nn.Sequential(
            nn.Linear(anchor_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        # Learnable residual scale initialized small so guided queries blend smoothly with pretrained decoder
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        orig_embeds: torch.Tensor,
        orig_refs_unact: torch.Tensor,
        anchor_mem: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            orig_embeds: [B, Q, 256] ranked original queries (Q=500)
            orig_refs_unact: [B, Q, 4] unactivated reference boxes
            anchor_mem: [B, K, 16] anchor boxes [cx, cy, w, h, onehot_11, score]
            anchor_mask: [B, K] bool
        Returns:
            new_embeds: [B, Q, 256] with valid anchor queries placed at the front,
                        followed by top-ranked original queries.
            new_refs_unact: [B, Q, 4]
        """
        bs, q_len, _ = orig_embeds.shape
        m = min(self.max_guided, anchor_mem.shape[1], q_len)
        if m <= 0 or not anchor_mask[:, :m].any():
            return orig_embeds, orig_refs_unact

        anc_slice = anchor_mem[:, :m, :].to(orig_embeds.dtype)           # [B, m, 16]
        mask_slice = anchor_mask[:, :m]                                  # [B, m]
        anc_boxes = anc_slice[..., :4].float().clamp(1e-4, 1.0 - 1e-4)
        anc_refs_unact = torch.logit(anc_boxes).to(orig_refs_unact.dtype)  # [B, m, 4]
        anc_embeds = self.scale.to(orig_embeds.dtype) * self.query_proj(anc_slice)  # [B, m, 256]

        # Build per-batch: valid anchor queries at front, then ranked original queries
        new_embeds = orig_embeds.clone()
        new_refs = orig_refs_unact.clone()
        for b in range(bs):
            valid_idx = torch.nonzero(mask_slice[b], as_tuple=False).squeeze(-1)
            k_valid = int(valid_idx.numel())
            if k_valid == 0:
                continue
            keep_orig = q_len - k_valid
            new_embeds[b, :k_valid] = anc_embeds[b, valid_idx]
            new_refs[b, :k_valid] = anc_refs_unact[b, valid_idx]
            if keep_orig > 0:
                new_embeds[b, k_valid:] = orig_embeds[b, :keep_orig]
                new_refs[b, k_valid:] = orig_refs_unact[b, :keep_orig]

        return new_embeds, new_refs


class Stage02RTDetrFusionDetector(nn.Module):
    """RT-DETRv2 + Early (19ch Heatmap+OCR) + Late (Anchor Cross-Attention) + Anchor-Guided Queries."""

    def __init__(
        self,
        stage01_ckpt_path: Optional[str] = None,
        pretrained_model_path: Optional[str] = None,
        freeze_backbone: bool = True,
        max_guided_queries: int = 32,
    ):
        super().__init__()
        self.base = Stage01RTDetrDetector(
            pretrained_model_path=pretrained_model_path,
            freeze_backbone=freeze_backbone,
        )
        if stage01_ckpt_path is not None:
            ckpt = torch.load(stage01_ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["model"] if "model" in ckpt else ckpt
            self.base.load_state_dict(state, strict=True)
            print(f"[Stage02] Loaded Stage 01 RT-DETR checkpoint: {stage01_ckpt_path}")

        d_model = self.base.config.d_model  # 256 (Decoder)
        enc_dim = getattr(self.base.config, "encoder_hidden_dim", d_model)  # 384 in heron-101, 256 in heron-r50
        self.early_sidecar = EarlyRTDetrSidecarCNN(in_channels=19, d_model=enc_dim)
        self.early_gates = nn.Parameter(torch.zeros(3))
        self.late_fusion = LateRTDetrAnchorCrossAttention(anchor_dim=16, feat_dim=enc_dim, num_heads=8)
        self.query_injector = AnchorGuidedQueryInjector(anchor_dim=16, d_model=d_model, max_guided=max_guided_queries)

        self._current_early_feats: Optional[list[torch.Tensor]] = None
        self._current_anchor_mem: Optional[torch.Tensor] = None
        self._current_anchor_mask: Optional[torch.Tensor] = None

        # Early Fusion pre-hook before Hybrid Encoder on [P3, P4, P5]
        def encoder_pre_hook(module, inputs):
            if self._current_early_feats is not None:
                proj_feats = inputs[0]
                fused = [
                    proj_feats[i] + self.early_gates[i] * self._current_early_feats[i].to(proj_feats[i].dtype)
                    for i in range(len(proj_feats))
                ]
                return (fused,)
            return inputs

        # Late Fusion post-hook after Hybrid Encoder on P5 [B, 256, 20, 20] before Query Selection & Decoder
        def encoder_post_hook(module, inputs, output):
            if self._current_anchor_mem is None or self._current_anchor_mask is None:
                return output

            if hasattr(output, "last_hidden_state"):
                feats = list(output.last_hidden_state)
                feats[-1] = self.late_fusion(feats[-1], self._current_anchor_mem, self._current_anchor_mask)
                output.last_hidden_state = tuple(feats) if isinstance(output.last_hidden_state, tuple) else feats
                return output
            if isinstance(output, (tuple, list)):
                feats = list(output[0])
                feats[-1] = self.late_fusion(feats[-1], self._current_anchor_mem, self._current_anchor_mask)
                rest = list(output[1:])
                return tuple([tuple(feats) if isinstance(output[0], tuple) else feats] + rest)
            return output

        # Anchor-Guided Query pre-hook before Decoder: puts valid anchor queries at front,
        # followed by top-ranked original queries (total non-DN queries stays num_queries=500).
        def decoder_pre_hook(module, args, kwargs):
            if self._current_anchor_mem is None or self._current_anchor_mask is None:
                return args, kwargs
            embeds = kwargs.get("inputs_embeds")
            refs = kwargs.get("reference_points")
            if embeds is None or refs is None:
                return args, kwargs

            num_q = self.base.config.num_queries  # 500
            total_q = embeds.shape[1]
            dn_len = total_q - num_q
            if dn_len < 0:
                return args, kwargs

            orig_embeds = embeds[:, dn_len:, :]
            orig_refs = refs[:, dn_len:, :]
            new_embeds, new_refs = self.query_injector(
                orig_embeds, orig_refs, self._current_anchor_mem, self._current_anchor_mask
            )
            if dn_len > 0:
                kwargs["inputs_embeds"] = torch.cat([embeds[:, :dn_len, :], new_embeds], dim=1)
                kwargs["reference_points"] = torch.cat([refs[:, :dn_len, :], new_refs], dim=1)
            else:
                kwargs["inputs_embeds"] = new_embeds
                kwargs["reference_points"] = new_refs
            return args, kwargs

        self.base.rtdetr.model.encoder.register_forward_pre_hook(encoder_pre_hook)
        self.base.rtdetr.model.encoder.register_forward_hook(encoder_post_hook)
        self.base.rtdetr.model.decoder.register_forward_pre_hook(decoder_pre_hook, with_kwargs=True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.train(mode)
        return self

    def count_parameters(self) -> dict[str, int]:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "early_sidecar": sum(p.numel() for p in self.early_sidecar.parameters()),
            "late_fusion": sum(p.numel() for p in self.late_fusion.parameters()),
            "query_injector": sum(p.numel() for p in self.query_injector.parameters()),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        early_map_19ch: torch.Tensor,
        anchor_mem: torch.Tensor,
        anchor_mask: torch.Tensor,
        labels: Optional[List[dict[str, torch.Tensor]]] = None,
    ) -> dict[str, torch.Tensor]:
        self._current_early_feats = self.early_sidecar(early_map_19ch)
        self._current_anchor_mem = anchor_mem
        self._current_anchor_mask = anchor_mask
        try:
            out = self.base(pixel_values, labels=labels)
        finally:
            self._current_early_feats = None
            self._current_anchor_mem = None
            self._current_anchor_mask = None

        out["early_gates"] = self.early_gates.detach().cpu()
        out["late_gate"] = self.late_fusion.gate.detach().cpu()
        return out
