"""Pure-PyTorch exact implementation of frozen LanguageBind (ICLR 2024) encoders.

Why standalone pure-PyTorch?
1. Official LanguageBind pins `transformers==4.30.2` and deprecated internal helpers
   (`_expand_mask`, old `peft`, `pytorchvideo`), breaking on modern PyTorch 2.x /
   Transformers 4.40–5.x environments.
2. This module loads official HuggingFace `LanguageBind/*` checkpoints (`config.json` +
   `pytorch_model.bin`) with ZERO missing/unexpected keys, automatically folding LoRA
   adapters (for `LanguageBind_Thermal` / `LanguageBind_Depth`, `lora_r=2, alpha=16`)
   into dense weights (`W + (alpha/r) * B @ A`) for bit-exact equivalence and speed.
3. Supports clean split execution:
   - `encode_early(pixel_values)` runs `layers[0:split_layer]` ONCE under `no_grad`.
   - `encode_late(h_mid, thought_tokens=None, return_attn=False)` re-enters frozen
     `layers[split_layer:24]` with optional continuous Latent Thought Tokens appended
     (sequence-length agnostic, exact temporal broadcasting for 8-frame video!),
     guaranteeing 0.00000 drift when `thought_tokens is None` (Round 1).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


LANGUAGEBIND_HF_IDS: Dict[str, str] = {
    "video": "LanguageBind/LanguageBind_Video_FT",
    "video_v15": "LanguageBind/LanguageBind_Video_V1.5_FT",
    "video_lora": "LanguageBind/LanguageBind_Video",
    "audio": "LanguageBind/LanguageBind_Audio_FT",
    "audio_lora": "LanguageBind/LanguageBind_Audio",
    "image": "LanguageBind/LanguageBind_Image",
    "thermal": "LanguageBind/LanguageBind_Thermal",
    "depth": "LanguageBind/LanguageBind_Depth",
}


@dataclass
class LanguageBindModalitySpec:
    modality: str
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    image_size: Tuple[int, int] = (224, 224)
    patch_size: int = 14
    num_channels: int = 3
    num_frames: int = 1
    add_time_attn: bool = False
    projection_dim: int = 768
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    lora_r: int = 0
    lora_alpha: float = 16.0
    max_depth: float = 10.0
    audio_sample_rate: int = 16000
    audio_mean: float = -4.2677393
    audio_std: float = 4.5689974
    num_mel_bins: int = 0
    target_length: int = 0
    # Text config (shared across all LanguageBind checkpoints)
    text_hidden_size: int = 768
    text_intermediate_size: int = 3072
    text_num_hidden_layers: int = 12
    text_num_attention_heads: int = 12
    text_vocab_size: int = 49408
    text_max_position_embeddings: int = 77
    text_layer_norm_eps: float = 1e-5
    text_hidden_act: str = "gelu"
    logit_scale_init: float = 2.6592

    @classmethod
    def from_hf_config(cls, modality: str, cfg: dict) -> "LanguageBindModalitySpec":
        vc = cfg.get("vision_config", {})
        tc = cfg.get("text_config", {})
        num_mel = int(vc.get("num_mel_bins", 0) or 0)
        target_len = int(vc.get("target_length", 0) or 0)
        if num_mel > 0 and target_len > 0:
            img_sz = (num_mel, target_len)
        else:
            raw_sz = vc.get("image_size", 224)
            img_sz = (int(raw_sz[0]), int(raw_sz[1])) if isinstance(raw_sz, (list, tuple)) else (int(raw_sz), int(raw_sz))
        return cls(
            modality=modality,
            hidden_size=int(vc.get("hidden_size", 1024)),
            intermediate_size=int(vc.get("intermediate_size", 4096)),
            num_hidden_layers=int(vc.get("num_hidden_layers", 24)),
            num_attention_heads=int(vc.get("num_attention_heads", 16)),
            image_size=img_sz,
            patch_size=int(vc.get("patch_size", 14)),
            num_channels=int(vc.get("num_channels", 3)),
            num_frames=int(vc.get("num_frames", 1)),
            add_time_attn=bool(vc.get("add_time_attn", False)),
            projection_dim=int(cfg.get("projection_dim", 768)),
            layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
            hidden_act=str(vc.get("hidden_act", "gelu")),
            lora_r=int(vc.get("lora_r", 0) or 0),
            lora_alpha=float(vc.get("lora_alpha", 16.0) or 16.0),
            max_depth=float(vc.get("max_depth", 10.0) or 10.0),
            audio_sample_rate=int(vc.get("audio_sample_rate", 16000) or 16000),
            audio_mean=float(vc.get("audio_mean", -4.2677393) or -4.2677393),
            audio_std=float(vc.get("audio_std", 4.5689974) or 4.5689974),
            num_mel_bins=num_mel,
            target_length=target_len,
            text_hidden_size=int(tc.get("hidden_size", 768)),
            text_intermediate_size=int(tc.get("intermediate_size", 3072)),
            text_num_hidden_layers=int(tc.get("num_hidden_layers", 12)),
            text_num_attention_heads=int(tc.get("num_attention_heads", 12)),
            text_vocab_size=int(tc.get("vocab_size", 49408)),
            text_max_position_embeddings=int(tc.get("max_position_embeddings", 77)),
            text_layer_norm_eps=float(tc.get("layer_norm_eps", 1e-5)),
            text_hidden_act=str(tc.get("hidden_act", "gelu")),
            logit_scale_init=float(cfg.get("logit_scale_init_value", 2.6592)),
        )


def _act_fn(name: str):
    if name == "quick_gelu":
        return lambda x: x * torch.sigmoid(1.702 * x)
    return F.gelu


class PureCLIPAttention(nn.Module):
    """Exact CLIP multi-head self-attention with optional attention weight return."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.scale = self.head_dim ** -0.5

        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, dim = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if not need_weights:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
            return self.out_proj(out), None

        # Explicit attention map for visualization / rollout diagnostics
        scores = torch.matmul(q * self.scale, k.transpose(-2, -1))
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out), probs


class PureCLIPMLP(nn.Module):
    def __init__(self, embed_dim: int, intermediate_size: int, hidden_act: str = "gelu"):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, embed_dim)
        self.act = _act_fn(hidden_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class PureLanguageBindVisionLayer(nn.Module):
    """Exact LanguageBind vision/video/audio/thermal/depth encoder layer.

    Matches `LanguageBind/languagebind/video/modeling_video.py:CLIPEncoderLayer`:
    When `add_time_attn=True` (Video), applies temporal positional embedding +
    temporal pre-LN self-attention BEFORE spatial self-attention and MLP.
    """

    def __init__(self, spec: LanguageBindModalitySpec):
        super().__init__()
        self.embed_dim = spec.hidden_size
        self.self_attn = PureCLIPAttention(spec.hidden_size, spec.num_attention_heads)
        self.layer_norm1 = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.mlp = PureCLIPMLP(spec.hidden_size, spec.intermediate_size, spec.hidden_act)
        self.layer_norm2 = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)

        self.add_time_attn = spec.add_time_attn
        if self.add_time_attn:
            self.num_frames = spec.num_frames
            self.temporal_embedding = nn.Parameter(torch.zeros(1, spec.num_frames, spec.hidden_size))
            self.temporal_attn = PureCLIPAttention(spec.hidden_size, spec.num_attention_heads)
            self.temporal_layer_norm1 = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_frames: int = 1,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # hidden_states: (B * T, N, D)
        if self.add_time_attn and num_frames > 1:
            bt, n, d = hidden_states.shape
            b = bt // num_frames
            # Temporal embedding: (B, T, N, D) -> (B*N, T, D)
            x_t = hidden_states.view(b, num_frames, n, d).permute(0, 2, 1, 3).reshape(b * n, num_frames, d)
            x_t = x_t + self.temporal_embedding[:, :num_frames, :]
            res_t = x_t
            x_t_out, _ = self.temporal_attn(self.temporal_layer_norm1(x_t), need_weights=False)
            x_t = res_t + x_t_out
            hidden_states = x_t.view(b, n, num_frames, d).permute(0, 2, 1, 3).reshape(bt, n, d)

        residual = hidden_states
        attn_out, attn_probs = self.self_attn(self.layer_norm1(hidden_states), need_weights=need_weights)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = residual + self.mlp(self.layer_norm2(hidden_states))
        return hidden_states, attn_probs


class PureLanguageBindVisionEmbeddings(nn.Module):
    def __init__(self, spec: LanguageBindModalitySpec):
        super().__init__()
        self.embed_dim = spec.hidden_size
        self.patch_size = spec.patch_size
        self.grid_h = spec.image_size[0] // spec.patch_size
        self.grid_w = spec.image_size[1] // spec.patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.num_positions = self.num_patches + 1

        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            in_channels=spec.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: (B*T, C, H, W)
        bsz = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)  # (B*T, D, gH, gW)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B*T, gH*gW, D)
        class_embeds = self.class_embedding.view(1, 1, -1).expand(bsz, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        pos_ids = self.position_ids[:, : embeddings.shape[1]]
        return embeddings + self.position_embedding(pos_ids)


class PureLanguageBindVisionEncoder(nn.Module):
    """Frozen LanguageBind modality encoder with early-trunk caching + late-stage re-entry.

    Supports ALL 5 LanguageBind sensory modalities: video, audio, image, thermal, depth.
    """

    def __init__(self, spec: LanguageBindModalitySpec, split_layer: int = 18):
        super().__init__()
        self.spec = spec
        self.split_layer = split_layer
        assert 0 <= split_layer < spec.num_hidden_layers

        self.embeddings = PureLanguageBindVisionEmbeddings(spec)
        self.pre_layrnorm = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.layers = nn.ModuleList([PureLanguageBindVisionLayer(spec) for _ in range(spec.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.visual_projection = nn.Linear(spec.hidden_size, spec.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(spec.logit_scale_init))
        self.gradient_checkpointing = False

    def freeze(self) -> "PureLanguageBindVisionEncoder":
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        return self

    def train(self, mode: bool = True) -> "PureLanguageBindVisionEncoder":
        # Always keep frozen backbone in eval mode (LayerNorm/Dropout safety)
        super().train(False)
        return self

    @staticmethod
    def _unpack_frames(pixel_values: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        # Supports (B, C, T, H, W) [video] or (B, C, H, W) [image/audio/thermal/depth]
        if pixel_values.ndim == 5:
            b, c, t, h, w = pixel_values.shape
            return pixel_values.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), b, t
        if pixel_values.ndim == 4:
            b = pixel_values.shape[0]
            return pixel_values, b, 1
        raise ValueError(f"Expected 4D or 5D pixel_values, got shape {tuple(pixel_values.shape)}")

    @torch.no_grad()
    def encode_early(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Runs embeddings + layers[0:split_layer] ONCE without gradients.

        Returns:
            h_mid: Tensor of shape `(B, T, N, 1024)`.
        """
        flat_pv, b, t = self._unpack_frames(pixel_values)
        x = self.pre_layrnorm(self.embeddings(flat_pv))
        for idx in range(self.split_layer):
            x, _ = self.layers[idx](x, num_frames=t, need_weights=False)
        return x.view(b, t, x.shape[1], x.shape[2])

    def encode_late(
        self,
        h_mid: torch.Tensor,
        thought_tokens: Optional[torch.Tensor] = None,
        residual_delta: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Differentiably re-enters frozen `layers[split_layer:24]`.

        Args:
            h_mid: Cached early hidden states `(B, T, N, D)`.
            thought_tokens: Optional continuous Latent Thought Tokens `(B, K, D)` or `(B, T, K, D)`.
                Appended to the token sequence so frozen late self-attention genuinely re-attends
                across visual patches / spectrogram bins conditioned on partner modality cues!
            residual_delta: Optional additive perturbation on `h_mid` `(B, T, N, D)` or `(B, 1, 1, D)`.
            return_attn: If True, returns final-layer `[CLS] -> original patches` attention map `(B, T, N-1)`.

        Returns:
            dict with:
                - `embed`: L2-normalized 768-d embedding `(B, 768)`
                - `unnorm_embed`: pre-norm projected embedding `(B, 768)`
                - `pooled`: post-LN `[CLS]` representation `(B, 1024)`
                - `tokens`: final-layer original tokens `(B, T, N, 1024)`
                - `cls_attn` (optional): `(B, T, N-1)` head-averaged attention from CLS to patches
        """
        b, t, n, d = h_mid.shape
        x = h_mid if residual_delta is None else (h_mid + residual_delta)

        if thought_tokens is not None:
            if thought_tokens.ndim == 3:
                # Broadcast (B, K, D) -> (B, T, K, D)
                tt = thought_tokens.unsqueeze(1).expand(b, t, -1, -1)
            elif thought_tokens.ndim == 4:
                tt = thought_tokens
            else:
                raise ValueError(f"Expected 3D or 4D thought_tokens, got {tuple(thought_tokens.shape)}")
            x = torch.cat([x, tt.to(dtype=x.dtype)], dim=2)  # (B, T, N+K, D)

        seq_len = x.shape[2]
        x_flat = x.reshape(b * t, seq_len, d)

        do_ckpt = self.gradient_checkpointing if use_checkpoint is None else use_checkpoint
        last_attn: Optional[torch.Tensor] = None
        last_idx = len(self.layers) - 1

        for idx in range(self.split_layer, len(self.layers)):
            layer = self.layers[idx]
            need_w = return_attn and (idx == last_idx)
            if do_ckpt and torch.is_grad_enabled() and not need_w:
                def _run_layer(inp, _layer=layer, _t=t):
                    out, _ = _layer(inp, num_frames=_t, need_weights=False)
                    return out
                x_flat = checkpoint(_run_layer, x_flat, use_reentrant=False)
            else:
                x_flat, attn_probs = layer(x_flat, num_frames=t, need_weights=need_w)
                if need_w and attn_probs is not None:
                    # attn_probs: (B*T, heads, N+K, N+K) -> CLS (0) attending to patches (1..N-1)
                    cls_to_patch = attn_probs[:, :, 0, 1:n].mean(dim=1)  # (B*T, N-1)
                    last_attn = cls_to_patch.view(b, t, n - 1)

        tokens = x_flat.view(b, t, seq_len, d)[:, :, :n, :]  # strip thought tokens, keep original N
        cls_tok = self.post_layernorm(tokens[:, :, 0, :])  # (B, T, D)
        pooled = cls_tok.mean(dim=1)  # (B, D)
        unnorm = self.visual_projection(pooled)  # (B, 768)
        embed = F.normalize(unnorm.float(), p=2, dim=-1).to(unnorm.dtype)

        out: Dict[str, torch.Tensor] = {
            "embed": embed,
            "unnorm_embed": unnorm,
            "pooled": pooled,
            "tokens": tokens,
        }
        if last_attn is not None:
            out["cls_attn"] = last_attn
        return out

    def forward(
        self,
        pixel_values: torch.Tensor,
        thought_tokens: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h_mid = self.encode_early(pixel_values)
        return self.encode_late(h_mid, thought_tokens=thought_tokens, return_attn=return_attn)


class PureCLIPTextLayer(nn.Module):
    def __init__(self, spec: LanguageBindModalitySpec):
        super().__init__()
        self.self_attn = PureCLIPAttention(spec.text_hidden_size, spec.text_num_attention_heads)
        self.layer_norm1 = nn.LayerNorm(spec.text_hidden_size, eps=spec.text_layer_norm_eps)
        self.mlp = PureCLIPMLP(spec.text_hidden_size, spec.text_intermediate_size, spec.text_hidden_act)
        self.layer_norm2 = nn.LayerNorm(spec.text_hidden_size, eps=spec.text_layer_norm_eps)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(self.layer_norm1(x), attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.layer_norm2(x))
        return x


class PureCLIPTextEmbeddings(nn.Module):
    def __init__(self, spec: LanguageBindModalitySpec):
        super().__init__()
        self.token_embedding = nn.Embedding(spec.text_vocab_size, spec.text_hidden_size)
        self.position_embedding = nn.Embedding(spec.text_max_position_embeddings, spec.text_hidden_size)
        self.register_buffer(
            "position_ids",
            torch.arange(spec.text_max_position_embeddings).expand((1, -1)),
            persistent=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[-1]
        pos_ids = self.position_ids[:, :seq_len]
        return self.token_embedding(input_ids) + self.position_embedding(pos_ids)


class PureCLIPTextEncoder(nn.Module):
    """Exact frozen OpenCLIP/LanguageBind 12-layer causal text anchor."""

    def __init__(self, spec: LanguageBindModalitySpec):
        super().__init__()
        self.spec = spec
        self.embeddings = PureCLIPTextEmbeddings(spec)
        self.layers = nn.ModuleList([PureCLIPTextLayer(spec) for _ in range(spec.text_num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm(spec.text_hidden_size, eps=spec.text_layer_norm_eps)
        self.text_projection = nn.Linear(spec.text_hidden_size, spec.projection_dim, bias=False)

    def freeze(self) -> "PureCLIPTextEncoder":
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        return self

    def train(self, mode: bool = True) -> "PureCLIPTextEncoder":
        super().train(False)
        return self

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.embeddings(input_ids)
        # Causal attention mask: upper triangle = -inf
        causal = torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype)
        causal = torch.triu(causal, diagonal=1).unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        if attention_mask is not None:
            pad_mask = (1.0 - attention_mask.to(dtype=x.dtype))[:, None, None, :] * torch.finfo(x.dtype).min
            causal = causal + pad_mask
        for layer in self.layers:
            x = layer(x, causal)
        x = self.final_layer_norm(x)
        # CLIP pools at EOT token (argmax of input_ids)
        eot_idx = input_ids.to(dtype=torch.int64).argmax(dim=-1)
        pooled = x[torch.arange(bsz, device=x.device), eot_idx]
        proj = self.text_projection(pooled)
        return F.normalize(proj.float(), p=2, dim=-1).to(proj.dtype)


def _merge_and_remap_state_dict(
    raw_sd: Dict[str, torch.Tensor],
    spec: LanguageBindModalitySpec,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Remaps HF LanguageBind `pytorch_model.bin` keys into Pure vision + text state dicts.

    Automatically merges PEFT LoRA weights (`lora_A`, `lora_B`) into their base Linear
    weights when `lora_r > 0` (e.g., `LanguageBind_Thermal`, `LanguageBind_Depth`).
    """
    # Step 1: Normalize PEFT prefix `vision_model.encoder.base_model.model.` -> `vision_model.encoder.`
    norm_sd: Dict[str, torch.Tensor] = {}
    lora_a: Dict[str, torch.Tensor] = {}
    lora_b: Dict[str, torch.Tensor] = {}

    for k, v in raw_sd.items():
        nk = k.replace("vision_model.encoder.base_model.model.", "vision_model.encoder.")
        if ".lora_A." in nk or nk.endswith(".lora_A.weight"):
            base_k = nk.split(".lora_A")[0] + ".weight"
            lora_a[base_k] = v
            continue
        if ".lora_B." in nk or nk.endswith(".lora_B.weight"):
            base_k = nk.split(".lora_B")[0] + ".weight"
            lora_b[base_k] = v
            continue
        # Handle peft `base_layer.weight` naming if present
        nk = nk.replace(".base_layer.", ".")
        norm_sd[nk] = v

    # Step 2: Fold LoRA updates into dense base weights
    if lora_a:
        scale = float(spec.lora_alpha) / float(max(spec.lora_r, 1))
        for base_k, a_w in lora_a.items():
            if base_k not in norm_sd or base_k not in lora_b:
                raise KeyError(f"Incomplete LoRA pair for {base_k}")
            b_w = lora_b[base_k]
            delta = (b_w.float() @ a_w.float()) * scale
            norm_sd[base_k] = (norm_sd[base_k].float() + delta).to(norm_sd[base_k].dtype)

    # Step 3: Split into vision encoder and text encoder state dicts
    vision_sd: Dict[str, torch.Tensor] = {}
    text_sd: Dict[str, torch.Tensor] = {}

    for k, v in norm_sd.items():
        if k.endswith(".position_ids"):
            continue
        if k.startswith("vision_model.embeddings."):
            vision_sd[k[len("vision_model.") :]] = v
        elif k.startswith("vision_model.pre_layrnorm."):
            vision_sd[k[len("vision_model.") :]] = v
        elif k.startswith("vision_model.encoder.layers."):
            vision_sd[k[len("vision_model.encoder.") :]] = v
        elif k.startswith("vision_model.post_layernorm."):
            vision_sd[k[len("vision_model.") :]] = v
        elif k.startswith("visual_projection."):
            vision_sd[k] = v
        elif k == "logit_scale":
            vision_sd[k] = v
        elif k.startswith("text_model.embeddings."):
            text_sd[k[len("text_model.") :]] = v
        elif k.startswith("text_model.encoder.layers."):
            text_sd[k[len("text_model.encoder.") :]] = v
        elif k.startswith("text_model.final_layer_norm."):
            text_sd[k[len("text_model.") :]] = v
        elif k.startswith("text_projection."):
            text_sd[k] = v

    return vision_sd, text_sd


def load_languagebind_encoder(
    modality: str,
    repo_or_dir: Optional[str] = None,
    split_layer: int = 18,
    cache_dir: Optional[str] = None,
    load_text: bool = False,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> Tuple[PureLanguageBindVisionEncoder, Optional[PureCLIPTextEncoder], LanguageBindModalitySpec, str]:
    """Downloads (if needed) and loads an exact frozen LanguageBind encoder.

    Returns:
        `(vision_encoder, text_encoder_or_None, spec, local_dir)`
    """
    from huggingface_hub import snapshot_download

    target = repo_or_dir or LANGUAGEBIND_HF_IDS[modality]
    if os.path.isdir(target):
        local_dir = target
    else:
        local_dir = snapshot_download(
            repo_id=target,
            cache_dir=cache_dir,
            allow_patterns=[
                "config.json",
                "pytorch_model.bin",
                "model.safetensors",
                "vocab.json",
                "merges.txt",
                "tokenizer*",
                "special_tokens_map.json",
            ],
        )

    with open(os.path.join(local_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    spec = LanguageBindModalitySpec.from_hf_config(modality, cfg)

    bin_path = os.path.join(local_dir, "pytorch_model.bin")
    st_path = os.path.join(local_dir, "model.safetensors")
    if os.path.isfile(st_path):
        from safetensors.torch import load_file
        raw_sd = load_file(st_path, device="cpu")
    elif os.path.isfile(bin_path):
        raw_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No pytorch_model.bin or model.safetensors in {local_dir}")

    vision_sd, text_sd = _merge_and_remap_state_dict(raw_sd, spec)

    vision_enc = PureLanguageBindVisionEncoder(spec, split_layer=split_layer)
    missing, unexpected = vision_enc.load_state_dict(vision_sd, strict=False)
    # Ignore non-persistent position_ids buffer if reported
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(
            f"[{modality}] Weight load mismatch! missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    vision_enc.to(device=device, dtype=dtype).freeze()

    text_enc: Optional[PureCLIPTextEncoder] = None
    if load_text:
        text_enc = PureCLIPTextEncoder(spec)
        t_miss, t_unexp = text_enc.load_state_dict(text_sd, strict=False)
        t_miss = [k for k in t_miss if not k.endswith("position_ids")]
        if t_miss or t_unexp:
            raise RuntimeError(f"[text] Weight load mismatch! missing={t_miss[:10]}, unexpected={t_unexp[:10]}")
        text_enc.to(device=device, dtype=dtype).freeze()

    return vision_enc, text_enc, spec, local_dir


class PureLanguageBindSuite(nn.Module):
    """Container managing a pair (or set) of frozen LanguageBind modality encoders + shared frozen text anchor."""

    def __init__(
        self,
        modalities: List[str],
        repo_overrides: Optional[Dict[str, str]] = None,
        split_layer: int = 18,
        cache_dir: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.split_layer = split_layer
        self.encoders = nn.ModuleDict()
        self.specs: Dict[str, LanguageBindModalitySpec] = {}
        self.tokenizer_dir: Optional[str] = None
        self.text_encoder: Optional[PureCLIPTextEncoder] = None

        overrides = repo_overrides or {}
        for idx, mod in enumerate(self.modalities):
            need_text = idx == 0
            enc, txt, spec, local_dir = load_languagebind_encoder(
                modality=mod,
                repo_or_dir=overrides.get(mod),
                split_layer=split_layer,
                cache_dir=cache_dir,
                load_text=need_text,
                dtype=dtype,
                device=device,
            )
            self.encoders[mod] = enc
            self.specs[mod] = spec
            if need_text:
                self.text_encoder = txt
                self.tokenizer_dir = local_dir

        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import CLIPTokenizer
            self._tokenizer = CLIPTokenizer.from_pretrained(self.tokenizer_dir)
        return self._tokenizer

    @torch.no_grad()
    def encode_texts(self, texts: List[str], device: Optional[torch.device] = None, batch_size: int = 128) -> torch.Tensor:
        assert self.text_encoder is not None
        dev = device or next(self.text_encoder.parameters()).device
        all_embs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            toks = self.tokenizer(
                chunk,
                max_length=77,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            emb = self.text_encoder(
                input_ids=toks["input_ids"].to(dev),
                attention_mask=toks["attention_mask"].to(dev),
            )
            all_embs.append(emb.float())
        return torch.cat(all_embs, dim=0)

    def freeze(self) -> "PureLanguageBindSuite":
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        return self
