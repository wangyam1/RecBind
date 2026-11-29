"""RecBind: Bidirectional Latent-Space Multi-Agent Recursion over Frozen Foundation Backbones.

Supports ALL controlled communication topologies under a single unified API so every
ablation in the paper is apples-to-apples (identical frozen backbones, splits, seeds,
and active-only trainable parameter accounting):
- `zero_shot`:       Frozen backbone R=1 (0 trainable params; naive `Norm(e_A + e_B)` fusion)
- `late_fusion`:     Output-level refiner baseline (original MLP fusion, NO ViT re-entry)
- `late_fusion_arb`: Matched-parameter (~11.9M LB / ~14.4M IB) output-level refiner equipped with
                     the EXACT same `LanguageAnchoredArbitrator` as RecBind (NO ViT re-entry!)
- `lora_late`:       Single-pass (`R=1`) matched-parameter LoRA fine-tuning baseline applied ONLY
                     to frozen late ViT layers `layers[split_layer:L]` / `blocks[split_layer:L]`
                     with the EXACT same `LanguageAnchoredArbitrator`
- `self_rec_a`:      Homogeneous Agent A self-recursion (`A <-> A`)
- `self_rec_b`:      Homogeneous Agent B self-recursion (`B <-> B`)
- `unidir_b2a`:      Unidirectional recursion (`B -> A + A <-> A`; Agent B stays static)
- `unidir_a2b`:      Unidirectional recursion (`A -> B + B <-> B`; Agent A stays static)
- `bidir`:           Full Bidirectional Multi-Agent Latent Recursion (`A <-> B`)

Supports BOTH official inference paradigms with ZERO leakage:
1. `forward_joint(h_mid_a, h_mid_b, ...)`: Both modalities present (`V+A->T`, `RGB+I->T`).
2. `forward_single(side, h_mid, ...)`: Strictly ONE modality present (independent emergent
   retrieval `V->A` / `RGB->I`, single-modal `V->T` / `A->T`, or missing-modality test).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .links import (
    CrossModalOuterLink,
    CrossModalThoughtBridge,
    InnerLink,
    LanguageAnchoredArbitrator,
    LatentThoughtPooler,
)


VALID_TOPOLOGIES = (
    "zero_shot",
    "late_fusion",
    "late_fusion_arb",
    "lora_late",
    "self_rec_a",
    "self_rec_b",
    "unidir_b2a",
    "unidir_a2b",
    "bidir",
)

NON_RECURSIVE_TOPOLOGIES = (
    "zero_shot",
    "late_fusion",
    "late_fusion_arb",
    "lora_late",
)


class LateFusionBaseline(nn.Module):
    """Controlled output-level refiner baseline (NO frozen ViT late-layer re-entry).

    Directly answers the reviewer question: "Why re-enter frozen ViT layers[18:24] instead of
    just stacking a multi-layer MLP / gated fusion head on top of the frozen outputs?"
    """

    def __init__(self, proj_dim: int = 768, hidden_dim: int = 1024):
        super().__init__()
        self.refine_a = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.refine_b = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Linear(proj_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.scale_a = nn.Parameter(torch.tensor(0.2))
        self.scale_b = nn.Parameter(torch.tensor(0.2))
        self.scale_f = nn.Parameter(torch.tensor(0.2))

    def forward_single(self, side: str, e_r1: torch.Tensor) -> torch.Tensor:
        if side == "a":
            return F.normalize(e_r1.float() + self.scale_a * self.refine_a(e_r1.float()), dim=-1).to(e_r1.dtype)
        return F.normalize(e_r1.float() + self.scale_b * self.refine_b(e_r1.float()), dim=-1).to(e_r1.dtype)

    def forward_joint(self, e_a: torch.Tensor, e_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        ea = self.forward_single("a", e_a)
        eb = self.forward_single("b", e_b)
        feat = torch.cat([ea.float(), eb.float(), (ea - eb).abs().float(), (ea * eb).float()], dim=-1)
        base = 0.5 * (ea.float() + eb.float())
        ef = F.normalize(base + self.scale_f * self.fuse(feat), dim=-1).to(e_a.dtype)
        return {"e_a": ea, "e_b": eb, "e_fused": ef}


class LateFusionArbBaseline(nn.Module):
    """Parameter-matched output-level refiner paired with RecBind's EXACT LanguageAnchoredArbitrator.

    Performs single-modal residual refinement + cross-modal output-level refinement (NO frozen ViT
    late-layer re-entry), then delegates fusion strictly to `RecBindModel._fuse_embeddings`
    (`LanguageAnchoredArbitrator`) for a 100% fair, parameter-matched ablation.
    """

    def __init__(self, proj_dim: int = 768, hidden_dim: int = 1072):
        super().__init__()
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        self.refine_a = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.refine_b = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.cross_a = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Linear(proj_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.cross_b = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Linear(proj_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.scale_a = nn.Parameter(torch.tensor(0.2))
        self.scale_b = nn.Parameter(torch.tensor(0.2))
        self.scale_cross_a = nn.Parameter(torch.tensor(0.1))
        self.scale_cross_b = nn.Parameter(torch.tensor(0.1))

    def forward_single(self, side: str, e_r1: torch.Tensor) -> torch.Tensor:
        x = e_r1.float()
        if side == "a":
            return F.normalize(x + self.scale_a * self.refine_a(x), dim=-1).to(e_r1.dtype)
        return F.normalize(x + self.scale_b * self.refine_b(x), dim=-1).to(e_r1.dtype)

    def forward_pair(self, e_a: torch.Tensor, e_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ea = self.forward_single("a", e_a).float()
        eb = self.forward_single("b", e_b).float()
        feat_ab = torch.cat([ea, eb, (ea - eb).abs(), ea * eb], dim=-1)
        feat_ba = torch.cat([eb, ea, (eb - ea).abs(), ea * eb], dim=-1)
        ea_j = F.normalize(ea + self.scale_cross_a * self.cross_a(feat_ab), dim=-1).to(e_a.dtype)
        eb_j = F.normalize(eb + self.scale_cross_b * self.cross_b(feat_ba), dim=-1).to(e_b.dtype)
        return ea_j, eb_j


class LoRALinearDelta(nn.Module):
    """Lightweight rank-r LoRA delta initialized to exact zero (`B = 0`) with rsLoRA scaling."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.rank = rank
        self.scale = 2.0 / math.sqrt(float(max(rank, 1)))
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.lora_a.weight.dtype
        out = self.lora_b(self.lora_a(x.to(dtype=w_dtype))) * self.scale
        return out.to(dtype=x.dtype)


class LateViTBlockLoRA(nn.Module):
    """Per-layer LoRA deltas covering attention (`q, k, v, out`) and MLP (`fc1, fc2`)."""

    def __init__(self, hidden_dim: int, mlp_dim: int, rank: int):
        super().__init__()
        self.q = LoRALinearDelta(hidden_dim, hidden_dim, rank)
        self.k = LoRALinearDelta(hidden_dim, hidden_dim, rank)
        self.v = LoRALinearDelta(hidden_dim, hidden_dim, rank)
        self.out = LoRALinearDelta(hidden_dim, hidden_dim, rank)
        self.fc1 = LoRALinearDelta(hidden_dim, mlp_dim, rank)
        self.fc2 = LoRALinearDelta(mlp_dim, hidden_dim, rank)


class LateViTLoRAAdapter(nn.Module):
    """Non-invasive single-pass (`R=1`) LoRA wrapper for late ViT layers (`layers[split_layer:L]`).

    Works seamlessly with BOTH `PureLanguageBindVisionEncoder` (`enc.layers`) and
    `PureImageBindModalityEncoder` (`enc.blocks`, including `add_bias_kv=True`) WITHOUT
    mutating the frozen encoder weights, so `MidFeatureCacheDataset` works out of the box
    and checkpoint state dicts contain strictly trainable LoRA + arbitrator weights!
    """

    def __init__(self, encoder: nn.Module, rank: int):
        super().__init__()
        self.rank = rank
        self.split_layer = int(encoder.split_layer)  # type: ignore[arg-type]
        if hasattr(encoder, "layers"):
            self.backend = "languagebind"
            late_layers = encoder.layers[self.split_layer :]  # type: ignore[index]
            hidden_dim = int(encoder.spec.hidden_size)  # type: ignore[union-attr]
            mlp_dim = int(encoder.spec.intermediate_size)  # type: ignore[union-attr]
            n_late = len(late_layers)
        elif hasattr(encoder, "blocks"):
            self.backend = "imagebind"
            late_blocks = encoder.blocks[self.split_layer :]  # type: ignore[index]
            hidden_dim = int(encoder.spec.hidden_size)  # type: ignore[union-attr]
            mlp_dim = int(late_blocks[0].mlp.fc1.out_features)
            n_late = len(late_blocks)
        else:
            raise TypeError(f"Unsupported encoder type for LateViTLoRAAdapter: {type(encoder)}")

        self.block_loras = nn.ModuleList([LateViTBlockLoRA(hidden_dim, mlp_dim, rank) for _ in range(n_late)])

    @staticmethod
    def _run_lb_layer(
        layer: nn.Module,
        lora: LateViTBlockLoRA,
        x_flat: torch.Tensor,
        num_frames: int,
        need_weights: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if layer.add_time_attn and num_frames > 1:
            bt, n_seq, d_dim = x_flat.shape
            b_sz = bt // num_frames
            x_t = x_flat.view(b_sz, num_frames, n_seq, d_dim).permute(0, 2, 1, 3).reshape(b_sz * n_seq, num_frames, d_dim)
            x_t = x_t + layer.temporal_embedding[:, :num_frames, :]
            res_t = x_t
            x_t_out, _ = layer.temporal_attn(layer.temporal_layer_norm1(x_t), need_weights=False)
            x_t = res_t + x_t_out
            x_flat = x_t.view(b_sz, n_seq, num_frames, d_dim).permute(0, 2, 1, 3).reshape(bt, n_seq, d_dim)

        residual = x_flat
        h = layer.layer_norm1(x_flat)
        sa = layer.self_attn
        bsz_t, seq_len, dim = h.shape
        q = (sa.q_proj(h) + lora.q(h)).view(bsz_t, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
        k = (sa.k_proj(h) + lora.k(h)).view(bsz_t, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
        v = (sa.v_proj(h) + lora.v(h)).view(bsz_t, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)

        attn_probs: Optional[torch.Tensor] = None
        if not need_weights:
            attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(bsz_t, seq_len, dim)
        else:
            scores = torch.matmul(q * sa.scale, k.transpose(-2, -1))
            attn_probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(bsz_t, seq_len, dim)

        x_flat = residual + sa.out_proj(attn_out) + lora.out(attn_out)
        residual = x_flat
        h2 = layer.layer_norm2(x_flat)
        m = layer.mlp
        mid = m.act(m.fc1(h2) + lora.fc1(h2))
        x_flat = residual + m.fc2(mid) + lora.fc2(mid)
        return x_flat, attn_probs

    @staticmethod
    def _run_ib_block(
        blk: nn.Module,
        lora: LateViTBlockLoRA,
        x_seq: torch.Tensor,
        need_weights: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x_seq: (L, N_b, D)
        h = blk.norm_1(x_seq)
        attn = blk.attn
        seq_len, n_b, dim = h.shape
        w_q, w_k, w_v = attn.in_proj_weight.chunk(3, dim=0)
        b_q, b_k, b_v = attn.in_proj_bias.chunk(3, dim=0)
        q = F.linear(h, w_q, b_q) + lora.q(h)
        k = F.linear(h, w_k, b_k) + lora.k(h)
        v = F.linear(h, w_v, b_v) + lora.v(h)

        if attn.bias_k is not None and attn.bias_v is not None:
            k = torch.cat([k, attn.bias_k.repeat(1, n_b, 1)], dim=0)
            v = torch.cat([v, attn.bias_v.repeat(1, n_b, 1)], dim=0)

        num_heads = attn.num_heads
        head_dim = dim // num_heads
        q_h = q.view(seq_len, n_b, num_heads, head_dim).permute(1, 2, 0, 3)
        k_h = k.view(k.shape[0], n_b, num_heads, head_dim).permute(1, 2, 0, 3)
        v_h = v.view(v.shape[0], n_b, num_heads, head_dim).permute(1, 2, 0, 3)

        attn_w: Optional[torch.Tensor] = None
        if not need_weights:
            out_h = F.scaled_dot_product_attention(q_h, k_h, v_h)
            attn_out = out_h.permute(2, 0, 1, 3).contiguous().view(seq_len, n_b, dim)
        else:
            scores = torch.matmul(q_h * (head_dim ** -0.5), k_h.transpose(-2, -1))
            probs = F.softmax(scores.float(), dim=-1).to(q_h.dtype)
            out_h = torch.matmul(probs, v_h)
            attn_out = out_h.permute(2, 0, 1, 3).contiguous().view(seq_len, n_b, dim)
            attn_w = probs.mean(dim=1)  # (N_b, L, L_k)

        x_seq = x_seq + attn.out_proj(attn_out) + lora.out(attn_out)
        h2 = blk.norm_2(x_seq)
        mid = blk.mlp.act(blk.mlp.fc1(h2) + lora.fc1(h2))
        x_seq = x_seq + blk.mlp.fc2(mid) + lora.fc2(mid)
        return x_seq, attn_w

    def forward(
        self,
        encoder: nn.Module,
        h_mid: torch.Tensor,
        return_attn: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, n, d = h_mid.shape
        do_ckpt = bool(getattr(encoder, "gradient_checkpointing", False)) if use_checkpoint is None else use_checkpoint
        last_attn: Optional[torch.Tensor] = None

        if self.backend == "languagebind":
            x_flat = h_mid.reshape(b * t, n, d)
            n_late = len(self.block_loras)
            for offset, lora in enumerate(self.block_loras):
                layer = encoder.layers[self.split_layer + offset]  # type: ignore[index]
                need_w = return_attn and (offset == n_late - 1)
                if do_ckpt and torch.is_grad_enabled() and not need_w:
                    def _run_lb(inp, _layer=layer, _lora=lora, _t=t):
                        out, _ = LateViTLoRAAdapter._run_lb_layer(_layer, _lora, inp, _t, False)
                        return out
                    x_flat = checkpoint(_run_lb, x_flat, use_reentrant=False)
                else:
                    x_flat, attn_probs = self._run_lb_layer(layer, lora, x_flat, t, need_w)
                    if need_w and attn_probs is not None:
                        last_attn = attn_probs[:, :, 0, 1:n].mean(dim=1).view(b, t, n - 1)

            tokens = x_flat.view(b, t, n, d)
            cls_tok = encoder.post_layernorm(tokens[:, :, 0, :])  # type: ignore[operator]
            pooled = cls_tok.mean(dim=1)
            unnorm = encoder.visual_projection(pooled)  # type: ignore[operator]
            embed = F.normalize(unnorm.float(), p=2, dim=-1).to(unnorm.dtype)
        else:
            x_seq = h_mid.reshape(b * t, n, d).transpose(0, 1).contiguous()
            n_late = len(self.block_loras)
            for offset, lora in enumerate(self.block_loras):
                blk = encoder.blocks[self.split_layer + offset]  # type: ignore[index]
                need_w = return_attn and (offset == n_late - 1)
                if do_ckpt and torch.is_grad_enabled() and not need_w:
                    def _run_ib(inp, _blk=blk, _lora=lora):
                        out, _ = LateViTLoRAAdapter._run_ib_block(_blk, _lora, inp, False)
                        return out
                    x_seq = checkpoint(_run_ib, x_seq, use_reentrant=False)
                else:
                    x_seq, attn_w = self._run_ib_block(blk, lora, x_seq, need_w)
                    if need_w and attn_w is not None:
                        last_attn = attn_w[:, 0, 1:n].view(b, t, n - 1)

            tokens = x_seq.transpose(0, 1).contiguous().view(b, t, n, d)
            normed_cls = encoder.head_ln(tokens[:, :, 0, :])  # type: ignore[operator]
            proj = encoder.head_proj(normed_cls)  # type: ignore[operator]
            clip_embeds = F.normalize(proj.float(), dim=-1)
            if t > 1:
                embed = F.normalize(clip_embeds.mean(dim=1), dim=-1).to(proj.dtype)
                unnorm = proj.mean(dim=1)
                pooled = normed_cls.mean(dim=1)
            else:
                embed = clip_embeds[:, 0, :].to(proj.dtype)
                unnorm = proj[:, 0, :]
                pooled = normed_cls[:, 0, :]

        out: Dict[str, torch.Tensor] = {
            "embed": embed,
            "unnorm_embed": unnorm,
            "pooled": pooled,
            "tokens": tokens,
        }
        if return_attn and last_attn is not None:
            out["cls_attn"] = last_attn
        return out


def _estimate_bidir_non_arb_params(
    dim_a: int,
    dim_b: int,
    proj_dim: int,
    num_thoughts: int,
    bottleneck_ratio: float,
    max_rounds: int,
    use_inner_link: bool = True,
    use_thought_bridge: bool = True,
) -> int:
    """Exact analytical count of `bidir` non-arbitrator parameters for parameter-matched baselines."""
    def _pooler(d: int, p: int, k: int, b: int = 256) -> int:
        return k * b + 2 * d + 2 * d * b + (b * d + d) + (2 * p + p * d + d) + 2 * d

    def _inner(d: int) -> int:
        mid = max(64, int(d * bottleneck_ratio))
        return 2 * d + (d * mid + mid) + (mid * d + d) + 2 * d + d + max_rounds * d

    def _outer(din: int, dout: int) -> int:
        mid = max(64, int(dout * bottleneck_ratio))
        return 2 * din + (din * mid + mid) + (mid * dout + dout) + (din * dout + dout) + 2 * dout + dout

    def _bridge(din: int, dout: int) -> int:
        mid = max(64, int(dout * bottleneck_ratio))
        skip = (din * dout + dout) if din != dout else 0
        return 2 * din + (din * mid + mid) + (mid * dout + dout) + skip + 2 * dout

    total = _pooler(dim_a, proj_dim, num_thoughts) + _pooler(dim_b, proj_dim, num_thoughts)
    total += _outer(dim_b, dim_a) + _outer(dim_a, dim_b) + dim_a + dim_b
    if use_inner_link:
        total += _inner(dim_a) + _inner(dim_b)
    if use_thought_bridge:
        total += _bridge(dim_a, dim_b) + _bridge(dim_b, dim_a)
    return total


def _match_late_fusion_hidden(target_params: int, proj_dim: int) -> int:
    """Chooses `LateFusionArbBaseline` hidden_dim matching `bidir`'s parameter budget cleanly."""
    # Exact params of LateFusionArbBaseline: (14 * P + 4) * H + (24 * P + 4)
    raw = (target_params - (24 * proj_dim + 4)) / float(max(14 * proj_dim + 4, 1))
    return max(64, int(round(raw / 16.0)) * 16)


def _match_lora_rank(target_params: int, encoder_a: nn.Module, encoder_b: nn.Module) -> int:
    """Chooses LoRA rank `r` for `LateViTLoRAAdapter` matching `bidir`'s parameter budget cleanly."""
    per_rank = 0
    for enc in (encoder_a, encoder_b):
        sl = int(enc.split_layer)  # type: ignore[arg-type]
        if hasattr(enc, "layers"):
            n_late = len(enc.layers) - sl  # type: ignore[arg-type]
            dim = int(enc.spec.hidden_size)  # type: ignore[union-attr]
            mlp_dim = int(enc.spec.intermediate_size)  # type: ignore[union-attr]
        elif hasattr(enc, "blocks"):
            n_late = len(enc.blocks) - sl  # type: ignore[arg-type]
            dim = int(enc.spec.hidden_size)  # type: ignore[union-attr]
            mlp_dim = int(enc.blocks[sl].mlp.fc1.out_features)  # type: ignore[index]
        else:
            raise TypeError(f"Unsupported encoder for LoRA rank matching: {type(enc)}")
        # Per layer: q, k, v, out (4 * 2 * dim) + fc1, fc2 (2 * (dim + mlp_dim)) = 10*dim + 2*mlp_dim
        per_rank += n_late * (10 * dim + 2 * mlp_dim)
    raw = target_params / float(max(per_rank, 1))
    return max(4, int(round(raw / 2.0)) * 2)


class RecBindModel(nn.Module):
    """Full RecBind model wrapping two 100% frozen foundation encoders + lightweight RecursiveLinks."""

    def __init__(
        self,
        encoder_a: nn.Module,
        encoder_b: nn.Module,
        topology: str = "bidir",
        num_thoughts: int = 4,
        bottleneck_ratio: float = 0.5,
        max_rounds: int = 4,
        use_inner_link: bool = True,
        use_arbitrator: bool = True,
        use_thought_bridge: bool = True,
        num_semantic_anchors: int = 64,
        init_gate: float = 0.1,
        late_fusion_hidden_dim: Optional[int] = None,
        lora_rank: Optional[int] = None,
    ):
        super().__init__()
        if topology not in VALID_TOPOLOGIES:
            raise ValueError(f"Unsupported topology '{topology}', expected one of {VALID_TOPOLOGIES}")

        self.topology = topology
        self.num_thoughts = num_thoughts
        self.bottleneck_ratio = bottleneck_ratio
        self.max_rounds = max_rounds
        self.use_inner_link = use_inner_link
        self.use_arbitrator = use_arbitrator
        self.use_thought_bridge = use_thought_bridge

        # 100% frozen foundation encoders
        self.encoder_a = encoder_a.freeze()  # type: ignore[operator]
        self.encoder_b = encoder_b.freeze()  # type: ignore[operator]
        dim_a = int(encoder_a.spec.hidden_size)  # type: ignore[union-attr]
        dim_b = int(encoder_b.spec.hidden_size)  # type: ignore[union-attr]
        proj_dim = int(encoder_a.spec.projection_dim)  # type: ignore[union-attr]
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.proj_dim = proj_dim

        # Learnable log-temperature clamped to clean non-saturated init range [ln(5), ln(30)]
        # (LanguageBind keeps exact 2.6592 = ln(14.28); ImageBind starts at ln(30) instead of saturated ln(100))
        self.logit_scale = nn.Parameter(
            encoder_a.logit_scale.detach().clone().float().clamp(min=math.log(5.0), max=math.log(30.0))  # type: ignore[union-attr]
        )

        # Initialize all optional submodules to None so only ACTIVE topology modules are instantiated!
        self.arbitrator: Optional[LanguageAnchoredArbitrator] = None
        self.late_fusion: Optional[LateFusionBaseline] = None
        self.late_fusion_arb: Optional[LateFusionArbBaseline] = None
        self.late_fusion_hidden_dim: Optional[int] = None
        self.lora_a: Optional[LateViTLoRAAdapter] = None
        self.lora_b: Optional[LateViTLoRAAdapter] = None
        self.lora_rank: Optional[int] = None
        self.pooler_a: Optional[LatentThoughtPooler] = None
        self.pooler_b: Optional[LatentThoughtPooler] = None
        self.inner_a: Optional[nn.Module] = None
        self.inner_b: Optional[nn.Module] = None
        self.outer_b2a: Optional[CrossModalOuterLink] = None
        self.outer_a2b: Optional[CrossModalOuterLink] = None
        self.self_gate_a: Optional[nn.Parameter] = None
        self.self_gate_b: Optional[nn.Parameter] = None
        self.bridge_a2b: Optional[CrossModalThoughtBridge] = None
        self.bridge_b2a: Optional[CrossModalThoughtBridge] = None

        if topology == "zero_shot":
            self.logit_scale.requires_grad = False
            return

        if topology == "late_fusion":
            self.late_fusion = LateFusionBaseline(proj_dim=proj_dim, hidden_dim=1024)
            return

        target_non_arb = _estimate_bidir_non_arb_params(
            dim_a=dim_a,
            dim_b=dim_b,
            proj_dim=proj_dim,
            num_thoughts=num_thoughts,
            bottleneck_ratio=bottleneck_ratio,
            max_rounds=max_rounds,
            use_inner_link=use_inner_link,
            use_thought_bridge=use_thought_bridge,
        )

        if topology == "late_fusion_arb":
            h_dim = int(late_fusion_hidden_dim) if late_fusion_hidden_dim is not None else _match_late_fusion_hidden(target_non_arb, proj_dim)
            self.late_fusion_hidden_dim = h_dim
            self.late_fusion_arb = LateFusionArbBaseline(proj_dim=proj_dim, hidden_dim=h_dim)
            self.arbitrator = (
                LanguageAnchoredArbitrator(proj_dim=proj_dim, num_semantic_anchors=num_semantic_anchors)
                if use_arbitrator
                else None
            )
            return

        if topology == "lora_late":
            rank = int(lora_rank) if lora_rank is not None else _match_lora_rank(target_non_arb, encoder_a, encoder_b)
            self.lora_rank = rank
            self.lora_a = LateViTLoRAAdapter(encoder_a, rank=rank)
            self.lora_b = LateViTLoRAAdapter(encoder_b, rank=rank)
            self.arbitrator = (
                LanguageAnchoredArbitrator(proj_dim=proj_dim, num_semantic_anchors=num_semantic_anchors)
                if use_arbitrator
                else None
            )
            return

        # Recursive topologies: strictly instantiate ONLY modules active in the chosen topology!
        update_a = topology in ("self_rec_a", "unidir_b2a", "bidir")
        update_b = topology in ("self_rec_b", "unidir_a2b", "bidir")
        cross_b2a = topology in ("unidir_b2a", "bidir")
        cross_a2b = topology in ("unidir_a2b", "bidir")
        need_pooler_a = update_a or cross_a2b
        need_pooler_b = update_b or cross_b2a

        if need_pooler_a:
            self.pooler_a = LatentThoughtPooler(dim_a, proj_dim, num_thoughts=num_thoughts)
        if need_pooler_b:
            self.pooler_b = LatentThoughtPooler(dim_b, proj_dim, num_thoughts=num_thoughts)

        if update_a:
            self.inner_a = InnerLink(dim_a, bottleneck_ratio=bottleneck_ratio, max_rounds=max_rounds) if use_inner_link else nn.Identity()
            self.self_gate_a = nn.Parameter(torch.full((dim_a,), init_gate))
        if update_b:
            self.inner_b = InnerLink(dim_b, bottleneck_ratio=bottleneck_ratio, max_rounds=max_rounds) if use_inner_link else nn.Identity()
            self.self_gate_b = nn.Parameter(torch.full((dim_b,), init_gate))

        if cross_b2a:
            self.outer_b2a = CrossModalOuterLink(dim_b, dim_a, bottleneck_ratio=bottleneck_ratio, init_gate=init_gate)
            if use_thought_bridge:
                self.bridge_a2b = CrossModalThoughtBridge(dim_a, dim_b, bottleneck_ratio=bottleneck_ratio)
        if cross_a2b:
            self.outer_a2b = CrossModalOuterLink(dim_a, dim_b, bottleneck_ratio=bottleneck_ratio, init_gate=init_gate)
            if use_thought_bridge:
                self.bridge_b2a = CrossModalThoughtBridge(dim_b, dim_a, bottleneck_ratio=bottleneck_ratio)

        self.arbitrator = (
            LanguageAnchoredArbitrator(proj_dim=proj_dim, num_semantic_anchors=num_semantic_anchors)
            if use_arbitrator
            else None
        )

    def train(self, mode: bool = True) -> "RecBindModel":
        super().train(mode)
        # Keep frozen backbones strictly in eval mode
        self.encoder_a.eval()
        self.encoder_b.eval()
        return self

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def stage1_parameters(self) -> List[nn.Parameter]:
        """Active parameters trained during Stage-1 self-supervised Inner-Outer manifold alignment."""
        mods = [
            self.pooler_a,
            self.pooler_b,
            self.outer_b2a,
            self.outer_a2b,
            self.inner_a,
            self.inner_b,
            self.bridge_a2b,
            self.bridge_b2a,
        ]
        params: List[nn.Parameter] = []
        for m in mods:
            if m is not None:
                params.extend([p for p in m.parameters() if p.requires_grad])
        return params

    def parameter_summary(self) -> Dict[str, float]:
        frozen = sum(p.numel() for p in self.encoder_a.parameters()) + sum(p.numel() for p in self.encoder_b.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = frozen + trainable
        return {
            "frozen_M": frozen / 1e6,
            "trainable_M": trainable / 1e6,
            "trainable_pct": 100.0 * trainable / max(total, 1),
        }

    def _apply_inner(self, side: str, x: torch.Tensor, round_idx: int) -> torch.Tensor:
        link = self.inner_a if side == "a" else self.inner_b
        if isinstance(link, InnerLink):
            return link(x, round_idx=round_idx)
        return x

    def forward_stage1(
        self,
        h_mid_a: torch.Tensor,
        h_mid_b: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Stage-1 self-supervised Inner-Outer manifold warm-start (ZERO task labels needed).

        Extracts Round-1 frozen states from both agents, distills latent thoughts `S_A, S_B`,
        and maps `B -> A` and `A -> B` into the partner's layer-L_s manifold with ZERO target
        mixing (`in_a = InnerLink_A(OuterLink_{B->A}(S_B))`), giving an exact leak-free
        comparison between `omega16_outer_b2a` and `omega16_inner_aligned`.
        """
        with torch.no_grad():
            out_a1 = self.encoder_a.encode_late(h_mid_a)  # type: ignore[operator]
            out_b1 = self.encoder_b.encode_late(h_mid_b)  # type: ignore[operator]
            ref_a = h_mid_a.mean(dim=1)  # (B, N_a, D_a)
            ref_b = h_mid_b.mean(dim=1)  # (B, N_b, D_b)
            tgt_a = self._manifold_targets(ref_a, self.num_thoughts)
            tgt_b = self._manifold_targets(ref_b, self.num_thoughts)

        s_a = self.pooler_a(out_a1["tokens"].detach(), out_a1["embed"].detach()) if self.pooler_a is not None else None
        s_b = self.pooler_b(out_b1["tokens"].detach(), out_b1["embed"].detach()) if self.pooler_b is not None else None

        proj_b2a = self.outer_b2a.forward_ungated(s_b) if (self.outer_b2a is not None and s_b is not None) else None
        proj_a2b = self.outer_a2b.forward_ungated(s_a) if (self.outer_a2b is not None and s_a is not None) else None

        # Pure target-free InnerLink application:
        # Cross-modal topologies map partner projection `proj_b2a` / `proj_a2b` cleanly;
        # Self-recursive topologies (`self_rec_*`) map own distilled thought `s_a` / `s_b`.
        in_a: Optional[torch.Tensor] = None
        if self.inner_a is not None:
            src_a = proj_b2a if proj_b2a is not None else s_a
            if src_a is not None:
                in_a = self._apply_inner("a", src_a, round_idx=1)

        in_b: Optional[torch.Tensor] = None
        if self.inner_b is not None:
            src_b = proj_a2b if proj_a2b is not None else s_b
            if src_b is not None:
                in_b = self._apply_inner("b", src_b, round_idx=1)

        pred_b_from_a = self.bridge_a2b(s_a) if (self.bridge_a2b is not None and s_a is not None) else None
        pred_a_from_b = self.bridge_b2a(s_b) if (self.bridge_b2a is not None and s_b is not None) else None

        return {
            "tgt_a": tgt_a,
            "tgt_b": tgt_b,
            "s_a": s_a,
            "s_b": s_b,
            "proj_b2a": proj_b2a,
            "proj_a2b": proj_a2b,
            "in_a": in_a,
            "in_b": in_b,
            "pred_b_from_a": pred_b_from_a,
            "pred_a_from_b": pred_a_from_b,
        }

    @staticmethod
    def _manifold_targets(ref_tokens: torch.Tensor, k: int) -> torch.Tensor:
        """Extracts `k` representative layer-L_s tokens `(B, k, D)`: CLS + (k-1) chunk means."""
        cls_tok = ref_tokens[:, 0:1, :]
        if k == 1:
            return cls_tok
        patches = ref_tokens[:, 1:, :]
        chunks = torch.chunk(patches, k - 1, dim=1)
        pooled = [c.mean(dim=1, keepdim=True) for c in chunks]
        return torch.cat([cls_tok] + pooled, dim=1)

    def _fuse_embeddings(
        self,
        e_a: torch.Tensor,
        e_b: torch.Tensor,
        text_anchors: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.arbitrator is not None:
            return self.arbitrator(e_a, e_b, text_anchors=text_anchors)
        e_f = F.normalize(0.5 * e_a.float() + 0.5 * e_b.float(), dim=-1).to(e_a.dtype)
        bsz = e_a.shape[0]
        ones = torch.ones(bsz, device=e_a.device, dtype=torch.float32)
        half = 0.5 * ones
        d_ab = 0.5 * (1.0 - (e_a.float() * e_b.float()).sum(dim=-1))
        return {
            "e_fused": e_f,
            "alpha_a": half,
            "alpha_b": half,
            "g_b2a": ones,
            "g_a2b": ones,
            "h_a": half,
            "h_b": half,
            "d_ab": d_ab,
            "uncertainty": d_ab,
        }

    def forward_single(
        self,
        side: str,
        h_mid: torch.Tensor,
        num_rounds: int = 3,
        return_attn: bool = False,
        r1_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        """Strictly independent single-modality forward pass (ZERO partner data!).

        Used for:
        - Emergent cross-modal retrieval (`V -> A`, `A -> V`, `RGB -> I`, `I -> RGB`)
        - Single-modality retrieval/classification (`V -> T`, `A -> T`, `I -> T`)
        - Missing-modality evaluation
        """
        enc = self.encoder_a if side == "a" else self.encoder_b

        if self.topology == "lora_late":
            if r1_cache is not None and not return_attn:
                out_lora = r1_cache
            else:
                adapter = self.lora_a if side == "a" else self.lora_b
                assert adapter is not None
                out_lora = adapter(enc, h_mid, return_attn=return_attn)
            return {
                "embeds": [out_lora["embed"]],
                "final_embed": out_lora["embed"],
                "attns": [out_lora.get("cls_attn")] if return_attn else [],
            }

        if r1_cache is not None and not return_attn:
            out1 = r1_cache
        else:
            with torch.no_grad():
                out1 = enc.encode_late(h_mid, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)  # type: ignore[operator]

        if self.topology == "zero_shot":
            return {
                "embeds": [out1["embed"]],
                "final_embed": out1["embed"],
                "attns": [out1.get("cls_attn")] if return_attn else [],
            }

        if self.topology == "late_fusion":
            assert self.late_fusion is not None
            e_ref = self.late_fusion.forward_single(side, out1["embed"])
            return {
                "embeds": [out1["embed"], e_ref],
                "final_embed": e_ref,
                "attns": [out1.get("cls_attn")] if return_attn else [],
            }

        if self.topology == "late_fusion_arb":
            assert self.late_fusion_arb is not None
            e_ref = self.late_fusion_arb.forward_single(side, out1["embed"])
            return {
                "embeds": [out1["embed"], e_ref],
                "final_embed": e_ref,
                "attns": [out1.get("cls_attn")] if return_attn else [],
            }

        # Topologies where `side` does not recurse
        can_recurse = (
            (side == "a" and self.topology in ("self_rec_a", "unidir_b2a", "bidir"))
            or (side == "b" and self.topology in ("self_rec_b", "unidir_a2b", "bidir"))
        )
        embeds = [out1["embed"]]
        attns = [out1.get("cls_attn")] if return_attn else []
        if not can_recurse or num_rounds <= 1:
            return {"embeds": embeds, "final_embed": out1["embed"], "attns": attns}

        pooler = self.pooler_a if side == "a" else self.pooler_b
        self_gate = self.self_gate_a if side == "a" else self.self_gate_b
        bridge = self.bridge_a2b if side == "a" else self.bridge_b2a
        outer_in = self.outer_b2a if side == "a" else self.outer_a2b
        assert pooler is not None and self_gate is not None

        cur_tokens = out1["tokens"]
        cur_embed = out1["embed"]
        thoughts_acc: Optional[torch.Tensor] = None

        for r in range(2, num_rounds + 1):
            s_self = pooler(cur_tokens, cur_embed)
            z_self = s_self * self_gate.view(1, 1, -1)

            # In cross-modal topologies, hallucinate partner thoughts via distilled CrossModalThoughtBridge
            if bridge is not None and outer_in is not None:
                s_virt_partner = bridge(s_self)
                z_partner = outer_in(s_virt_partner)
                z_step = z_self + z_partner
            else:
                z_step = z_self

            z_step = self._apply_inner(side, z_step, round_idx=r - 1)
            thoughts_acc = z_step if thoughts_acc is None else (0.5 * thoughts_acc + 0.5 * z_step)

            out_r = enc.encode_late(h_mid, thought_tokens=thoughts_acc, return_attn=return_attn)  # type: ignore[operator]
            cur_tokens = out_r["tokens"]
            cur_embed = out_r["embed"]
            embeds.append(cur_embed)
            if return_attn:
                attns.append(out_r.get("cls_attn"))

        return {"embeds": embeds, "final_embed": embeds[-1], "attns": attns}

    def forward_joint(
        self,
        h_mid_a: torch.Tensor,
        h_mid_b: torch.Tensor,
        text_anchors: Optional[torch.Tensor] = None,
        num_rounds: int = 3,
        halt_threshold: Optional[float] = None,
        return_attn: bool = False,
        return_thoughts: bool = False,
    ) -> Dict[str, object]:
        """Joint multi-modal forward pass (`A + B -> T`) with bidirectional latent recursion & optional halting."""
        if self.topology == "lora_late":
            assert self.lora_a is not None and self.lora_b is not None
            out_a = self.lora_a(self.encoder_a, h_mid_a, return_attn=return_attn)
            out_b = self.lora_b(self.encoder_b, h_mid_b, return_attn=return_attn)
            arb = self._fuse_embeddings(out_a["embed"], out_b["embed"], text_anchors=text_anchors)
            res: Dict[str, object] = {
                "embeds_a": [out_a["embed"]],
                "embeds_b": [out_b["embed"]],
                "embeds_fused": [arb["e_fused"]],
                "final_a": out_a["embed"],
                "final_b": out_b["embed"],
                "final_fused": arb["e_fused"],
                "arb_history": [arb],
                "rounds_executed": torch.ones(h_mid_a.shape[0], device=h_mid_a.device),
                "r1_a": out_a,
                "r1_b": out_b,
            }
            if return_attn:
                res["attns_a"] = [out_a.get("cls_attn")]
                res["attns_b"] = [out_b.get("cls_attn")]
            return res

        # Round 1: EXACT frozen backbone execution (zero trainable inputs -> strictly no_grad for speed & VRAM!)
        with torch.no_grad():
            out_a1 = self.encoder_a.encode_late(h_mid_a, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)  # type: ignore[operator]
            out_b1 = self.encoder_b.encode_late(h_mid_b, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)  # type: ignore[operator]

        if self.topology == "zero_shot":
            ef1 = F.normalize(0.5 * out_a1["embed"].float() + 0.5 * out_b1["embed"].float(), dim=-1).to(out_a1["embed"].dtype)
            return {
                "embeds_a": [out_a1["embed"]],
                "embeds_b": [out_b1["embed"]],
                "embeds_fused": [ef1],
                "final_a": out_a1["embed"],
                "final_b": out_b1["embed"],
                "final_fused": ef1,
                "rounds_executed": torch.ones(h_mid_a.shape[0], device=h_mid_a.device),
                "r1_a": out_a1,
                "r1_b": out_b1,
            }

        if self.topology == "late_fusion":
            assert self.late_fusion is not None
            lf = self.late_fusion.forward_joint(out_a1["embed"], out_b1["embed"])
            return {
                "embeds_a": [out_a1["embed"], lf["e_a"]],
                "embeds_b": [out_b1["embed"], lf["e_b"]],
                "embeds_fused": [
                    F.normalize(0.5 * out_a1["embed"].float() + 0.5 * out_b1["embed"].float(), dim=-1).to(out_a1["embed"].dtype),
                    lf["e_fused"],
                ],
                "final_a": lf["e_a"],
                "final_b": lf["e_b"],
                "final_fused": lf["e_fused"],
                "rounds_executed": torch.ones(h_mid_a.shape[0], device=h_mid_a.device),
                "r1_a": out_a1,
                "r1_b": out_b1,
            }

        if self.topology == "late_fusion_arb":
            assert self.late_fusion_arb is not None
            ef1 = F.normalize(0.5 * out_a1["embed"].float() + 0.5 * out_b1["embed"].float(), dim=-1).to(out_a1["embed"].dtype)
            ea_ref, eb_ref = self.late_fusion_arb.forward_pair(out_a1["embed"], out_b1["embed"])
            arb = self._fuse_embeddings(ea_ref, eb_ref, text_anchors=text_anchors)
            return {
                "embeds_a": [out_a1["embed"], ea_ref],
                "embeds_b": [out_b1["embed"], eb_ref],
                "embeds_fused": [ef1, arb["e_fused"]],
                "final_a": ea_ref,
                "final_b": eb_ref,
                "final_fused": arb["e_fused"],
                "arb_history": [arb],
                "rounds_executed": torch.ones(h_mid_a.shape[0], device=h_mid_a.device),
                "r1_a": out_a1,
                "r1_b": out_b1,
            }

        arb1 = self._fuse_embeddings(out_a1["embed"], out_b1["embed"], text_anchors=text_anchors)
        embeds_a = [out_a1["embed"]]
        embeds_b = [out_b1["embed"]]
        embeds_fused = [arb1["e_fused"]]
        arb_history = [arb1]
        attns_a = [out_a1.get("cls_attn")] if return_attn else []
        attns_b = [out_b1.get("cls_attn")] if return_attn else []
        thoughts_log: Dict[str, List[torch.Tensor]] = {"s_a": [], "s_b": [], "pred_b": [], "pred_a": []}

        cur_tok_a, cur_emb_a = out_a1["tokens"], out_a1["embed"]
        cur_tok_b, cur_emb_b = out_b1["tokens"], out_b1["embed"]
        cur_arb = arb1
        acc_z_a: Optional[torch.Tensor] = None
        acc_z_b: Optional[torch.Tensor] = None

        bsz = h_mid_a.shape[0]
        active_mask = torch.ones(bsz, dtype=torch.bool, device=h_mid_a.device)
        rounds_executed = torch.ones(bsz, dtype=torch.float32, device=h_mid_a.device)

        update_a = self.topology in ("self_rec_a", "unidir_b2a", "bidir")
        update_b = self.topology in ("self_rec_b", "unidir_a2b", "bidir")
        cross_b2a = self.topology in ("unidir_b2a", "bidir")
        cross_a2b = self.topology in ("unidir_a2b", "bidir")

        for r in range(2, num_rounds + 1):
            # Adaptive Test-Time Halting (eval-only sparse compute allocation!)
            if halt_threshold is not None and not self.training:
                still_uncertain = cur_arb["uncertainty"] >= halt_threshold
                active_mask = active_mask & still_uncertain
                if not active_mask.any():
                    embeds_a.append(cur_emb_a)
                    embeds_b.append(cur_emb_b)
                    embeds_fused.append(cur_arb["e_fused"])
                    arb_history.append(cur_arb)
                    continue

            s_a = self.pooler_a(cur_tok_a, cur_emb_a) if self.pooler_a is not None else None
            s_b = self.pooler_b(cur_tok_b, cur_emb_b) if self.pooler_b is not None else None
            if return_thoughts:
                if s_a is not None:
                    thoughts_log["s_a"].append(s_a)
                if s_b is not None:
                    thoughts_log["s_b"].append(s_b)
                if self.bridge_a2b is not None and s_a is not None:
                    thoughts_log["pred_b"].append(self.bridge_a2b(s_a))
                if self.bridge_b2a is not None and s_b is not None:
                    thoughts_log["pred_a"].append(self.bridge_b2a(s_b))

            next_tok_a, next_emb_a = cur_tok_a, cur_emb_a
            next_tok_b, next_emb_b = cur_tok_b, cur_emb_b
            attn_a_r, attn_b_r = None, None

            # Agent A latent update (B -> A cross-modal + A <-> A self-feedback)
            if update_a:
                assert s_a is not None and self.self_gate_a is not None
                z_a = s_a * self.self_gate_a.view(1, 1, -1)
                if cross_b2a:
                    assert self.outer_b2a is not None and s_b is not None
                    z_a = z_a + self.outer_b2a(s_b, scalar_gate=cur_arb["g_b2a"])
                z_a = self._apply_inner("a", z_a, round_idx=r - 1)
                acc_z_a = z_a if acc_z_a is None else (0.5 * acc_z_a + 0.5 * z_a)

                if halt_threshold is not None and not self.training and not active_mask.all():
                    idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                    sub_out = self.encoder_a.encode_late(  # type: ignore[operator]
                        h_mid_a[idx], thought_tokens=acc_z_a[idx], return_attn=return_attn
                    )
                    next_tok_a = cur_tok_a.clone()
                    next_emb_a = cur_emb_a.clone()
                    next_tok_a[idx] = sub_out["tokens"]
                    next_emb_a[idx] = sub_out["embed"]
                else:
                    out_a_r = self.encoder_a.encode_late(h_mid_a, thought_tokens=acc_z_a, return_attn=return_attn)  # type: ignore[operator]
                    next_tok_a, next_emb_a = out_a_r["tokens"], out_a_r["embed"]
                    attn_a_r = out_a_r.get("cls_attn")

            # Agent B latent update (A -> B cross-modal + B <-> B self-feedback)
            if update_b:
                assert s_b is not None and self.self_gate_b is not None
                z_b = s_b * self.self_gate_b.view(1, 1, -1)
                if cross_a2b:
                    assert self.outer_a2b is not None and s_a is not None
                    z_b = z_b + self.outer_a2b(s_a, scalar_gate=cur_arb["g_a2b"])
                z_b = self._apply_inner("b", z_b, round_idx=r - 1)
                acc_z_b = z_b if acc_z_b is None else (0.5 * acc_z_b + 0.5 * z_b)

                if halt_threshold is not None and not self.training and not active_mask.all():
                    idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                    sub_out = self.encoder_b.encode_late(  # type: ignore[operator]
                        h_mid_b[idx], thought_tokens=acc_z_b[idx], return_attn=return_attn
                    )
                    next_tok_b = cur_tok_b.clone()
                    next_emb_b = cur_emb_b.clone()
                    next_tok_b[idx] = sub_out["tokens"]
                    next_emb_b[idx] = sub_out["embed"]
                else:
                    out_b_r = self.encoder_b.encode_late(h_mid_b, thought_tokens=acc_z_b, return_attn=return_attn)  # type: ignore[operator]
                    next_tok_b, next_emb_b = out_b_r["tokens"], out_b_r["embed"]
                    attn_b_r = out_b_r.get("cls_attn")

            cur_tok_a, cur_emb_a = next_tok_a, next_emb_a
            cur_tok_b, cur_emb_b = next_tok_b, next_emb_b
            cur_arb = self._fuse_embeddings(cur_emb_a, cur_emb_b, text_anchors=text_anchors)
            rounds_executed = rounds_executed + active_mask.float()

            embeds_a.append(cur_emb_a)
            embeds_b.append(cur_emb_b)
            embeds_fused.append(cur_arb["e_fused"])
            arb_history.append(cur_arb)
            if return_attn:
                attns_a.append(attn_a_r)
                attns_b.append(attn_b_r)

        res = {
            "embeds_a": embeds_a,
            "embeds_b": embeds_b,
            "embeds_fused": embeds_fused,
            "final_a": embeds_a[-1],
            "final_b": embeds_b[-1],
            "final_fused": embeds_fused[-1],
            "arb_history": arb_history,
            "rounds_executed": rounds_executed,
            "r1_a": out_a1,
            "r1_b": out_b1,
        }
        if return_attn:
            res["attns_a"] = attns_a
            res["attns_b"] = attns_b
        if return_thoughts:
            res["thoughts"] = thoughts_log
        return res
