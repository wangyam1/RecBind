"""RecursiveMAS-inspired multimodal latent-space links & semantic arbitrator.

Faithfully generalizes NeurIPS 2026 RecursiveMAS (`Adapter`, `CrossModelAdapter`)
from 1D CausalLM agents to frozen N-modality LanguageBind ViT-L/14 agents:
1. `LatentThoughtPooler`: Distills spatio-temporal / spectrogram patch tokens into K compact
   latent thought states `S_m in R^{B x K x D}`.
2. `InnerLink`: Pre/Post-LN residual MLP keeping self-recursive states in-manifold.
3. `CrossModalOuterLink`: Pre/Post-LN cross-modality adapter with residual & channel gate
   mapping partner modality thoughts into target modality's layer-L_s manifold.
4. `CrossModalThoughtBridge`: Distilled cross-modal thought predictor enabling strictly
   independent single-modality encoding (zero leakage for emergent X->Y retrieval and
   missing-modality robustness).
5. `LanguageAnchoredArbitrator`: Zero-drift frozen-language-space critic computing per-modality
   semantic uncertainty, cross-modal disagreement, asymmetric communication gates, reliability-
   weighted fusion, and test-time adaptive halting scores.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentThoughtPooler(nn.Module):
    """Distills modality tokens `(B, T, N, D)` + global embed `(B, D_proj)` into `K` latent thoughts `(B, K, D)`."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        proj_dim: int = 768,
        num_thoughts: int = 4,
        bottleneck_dim: int = 256,
        num_heads: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_thoughts = num_thoughts
        self.bottleneck_dim = bottleneck_dim
        self.num_heads = num_heads
        self.head_dim = bottleneck_dim // num_heads

        self.queries = nn.Parameter(torch.randn(1, num_thoughts, bottleneck_dim) * 0.02)
        self.tok_norm = nn.LayerNorm(hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.out_proj = nn.Linear(bottleneck_dim, hidden_dim)
        self.emb_cond = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: `(B, T, N, D)` final-layer tokens from frozen ViT.
            embed: `(B, D_proj)` L2-normalized 768-d embedding.
        Returns:
            thoughts: `(B, K, D)` compact latent state tokens.
        """
        # Pool across temporal dim if T > 1 for lightweight cross-modal exchange, keeping CLS + patches
        if tokens.ndim == 4:
            x = tokens.mean(dim=1)  # (B, N, D)
        else:
            x = tokens
        target_dtype = self.tok_norm.weight.dtype
        x = x.to(dtype=target_dtype)
        embed = embed.to(dtype=target_dtype)
        bsz, seq_len, _ = x.shape
        x_n = self.tok_norm(x)

        q = self.queries.expand(bsz, -1, -1).view(bsz, self.num_thoughts, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_n).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_n).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)  # (B, H, K, Dh)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, self.num_thoughts, self.bottleneck_dim)
        pooled = self.out_proj(attn_out)

        # Residual anchor from CLS token + projected language-aligned semantics
        cls_res = x[:, 0:1, :].expand(-1, self.num_thoughts, -1)
        emb_bias = self.emb_cond(embed).unsqueeze(1).expand(-1, self.num_thoughts, -1)
        return self.out_norm(pooled + 0.5 * cls_res + 0.5 * emb_bias)


class InnerLink(nn.Module):
    """Faithful NeurIPS 2026 RecursiveMAS InnerLink (`2layer_ln_res` with bottleneck & round embedding)."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        bottleneck_ratio: float = 0.5,
        max_rounds: int = 5,
        init_scale: float = 0.1,
    ):
        super().__init__()
        mid = max(64, int(hidden_dim * bottleneck_ratio))
        self.pre_ln = nn.LayerNorm(hidden_dim)
        self.proj1 = nn.Linear(hidden_dim, mid)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(mid, hidden_dim)
        self.post_ln = nn.LayerNorm(hidden_dim)
        self.res_scale = nn.Parameter(torch.full((hidden_dim,), init_scale))
        self.round_embed = nn.Embedding(max_rounds, hidden_dim)
        nn.init.normal_(self.round_embed.weight, std=0.02)

    def forward(self, x: torch.Tensor, round_idx: int = 1) -> torch.Tensor:
        x = x.to(dtype=self.pre_ln.weight.dtype)
        r_idx = min(round_idx, self.round_embed.num_embeddings - 1)
        r_vec = self.round_embed.weight[r_idx].view(1, 1, -1)
        h = self.pre_ln(x + r_vec)
        delta = self.proj2(self.act(self.proj1(h)))
        return self.post_ln(x + self.res_scale * delta)


class CrossModalOuterLink(nn.Module):
    """Faithful NeurIPS 2026 RecursiveMAS CrossModelAdapter (`outer_ln_res_adapter`) with channel gate.

    Maps source modality latent thoughts `(B, K, D_in)` into target modality's layer-L_s manifold `(B, K, D_out)`.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        out_dim: int = 1024,
        bottleneck_ratio: float = 0.5,
        init_gate: float = 0.1,
    ):
        super().__init__()
        mid = max(64, int(out_dim * bottleneck_ratio))
        self.ln_source = nn.LayerNorm(in_dim)
        self.proj1 = nn.Linear(in_dim, mid)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(mid, out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim)
        self.ln_target = nn.LayerNorm(out_dim)
        self.gate = nn.Parameter(torch.full((out_dim,), init_gate))

    def forward_ungated(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=self.ln_source.weight.dtype)
        h = self.ln_source(x)
        out = self.proj2(self.act(self.proj1(h))) + self.residual_proj(x)
        return self.ln_target(out)

    def forward(self, x: torch.Tensor, scalar_gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        mapped = self.forward_ungated(x)
        gated = mapped * self.gate.view(1, 1, -1)
        if scalar_gate is not None:
            gated = gated * scalar_gate.view(-1, 1, 1)
        return gated


class CrossModalThoughtBridge(nn.Module):
    """Predicts missing/unobserved partner modality thoughts `S_other` from observed `S_self`.

    Supports both homogeneous (`in_dim == out_dim`, LanguageBind) and heterogeneous
    (`in_dim != out_dim`, e.g., ImageBind Vision 1280-d <-> Thermal/Audio 768-d) bridges!
    Trained via cosine + MSE distillation on paired `(A, B)` data; used strictly when partner
    modality is absent (missing-modality inference OR independent single-modal emergent retrieval).
    """

    def __init__(self, in_dim: int = 1024, out_dim: Optional[int] = None, bottleneck_ratio: float = 0.5):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        mid = max(64, int(out_dim * bottleneck_ratio))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid),
            nn.GELU(),
            nn.Linear(mid, out_dim),
        )
        self.skip: Optional[nn.Linear] = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None
        self.out_ln = nn.LayerNorm(out_dim)

    def forward(self, s_self: torch.Tensor) -> torch.Tensor:
        s_self = s_self.to(dtype=self.out_ln.weight.dtype)
        res = self.skip(s_self) if self.skip is not None else s_self
        return self.out_ln(res + self.net(s_self))


class LanguageAnchoredArbitrator(nn.Module):
    """Language-anchored uncertainty arbitrator, asymmetric router, & adaptive fusion/halting head.

    Uses the frozen LanguageBind text space as a zero-drift semantic critic:
    - Computes per-modality semantic entropy `H_A, H_B in [0, 1]` over frozen text prototypes.
    - Computes cross-modal disagreement `D_AB = 0.5 * (1 - cos(e_A, e_B))`.
    - Predicts asymmetric communication gates `(g_{B->A}, g_{A->B})` so a clean/confident
      modality strongly guides a noisy/dark partner while being shielded from reverse noise.
    - Predicts reliability-aware dynamic fusion weights `(alpha_A, alpha_B)` + residual
      calibration, resolving LanguageBind's negative fusion transfer (e.g., LLVIP 87.2 -> 79.3).
    """

    def __init__(
        self,
        proj_dim: int = 768,
        num_semantic_anchors: int = 64,
        hidden_dim: int = 256,
        temp: float = 14.2857,
        use_fusion_res: bool = False,
    ):
        super().__init__()
        self.proj_dim = proj_dim
        self.temp = temp
        self.use_fusion_res = use_fusion_res

        # Fallback learnable normalized text-space semantic probe anchors (for open retrieval when no class list)
        self.register_buffer(
            "default_anchors",
            F.normalize(torch.randn(num_semantic_anchors, proj_dim), dim=-1),
        )
        self.register_buffer(
            "anchors_initialized",
            torch.tensor(False, dtype=torch.bool),
        )

        # Compress pairwise signals cleanly via shared projection to stay ultra-lightweight!
        self.emb_compress = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, hidden_dim // 2),
            nn.GELU(),
        )
        in_feat = (hidden_dim // 2) * 3 + 6  # [c_A, c_B, |c_A - c_B|, H_A, H_B, H_A-H_B, maxP_A, maxP_B, D_AB]

        # Asymmetric communication gate head -> [g_{B->A}, g_{A->B}]
        self.comm_gate_head = nn.Sequential(
            nn.Linear(in_feat, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        # Dynamic modality reliability fusion weights -> [logit_A, logit_B]
        self.fusion_weight_head = nn.Sequential(
            nn.Linear(in_feat, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        # Optional residual semantic refinement (disabled by default so gains strictly prove ViT re-entry!)
        if use_fusion_res:
            self.fusion_res_head = nn.Sequential(
                nn.Linear(proj_dim * 2 + 6, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, proj_dim),
            )
            nn.init.zeros_(self.fusion_res_head[-1].weight)
            nn.init.zeros_(self.fusion_res_head[-1].bias)
            self.res_scale = nn.Parameter(torch.tensor(0.15))
        else:
            self.fusion_res_head = None
            self.res_scale = None

        # Learnable entropy vs disagreement weights for adaptive test-time halting
        self.halt_logits = nn.Parameter(torch.tensor([0.5, 0.5]))

    @torch.no_grad()
    def set_semantic_anchors(self, text_embeds: torch.Tensor) -> None:
        """Initializes frozen semantic probe anchors from real LanguageBind text embeddings."""
        anchors = F.normalize(text_embeds.detach().float(), dim=-1)
        if anchors.shape[0] > self.default_anchors.shape[0]:
            idx = torch.linspace(0, anchors.shape[0] - 1, self.default_anchors.shape[0]).long()
            anchors = anchors[idx]
        elif anchors.shape[0] < self.default_anchors.shape[0]:
            # Resize buffer to exact anchor count
            self.default_anchors = anchors.to(self.default_anchors.device)
            self.anchors_initialized.fill_(True)
            return
        self.default_anchors.copy_(anchors.to(self.default_anchors.device))
        self.anchors_initialized.fill_(True)

    def _semantic_uncertainty(
        self,
        embed: torch.Tensor,
        text_anchors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns normalized Shannon entropy `H in [0, 1]` and top-1 confidence `max_p in [0, 1]`."""
        anc = self.default_anchors if text_anchors is None else text_anchors
        anc = F.normalize(anc.to(device=embed.device, dtype=torch.float32), dim=-1)
        logits = self.temp * (F.normalize(embed.float(), dim=-1) @ anc.t())  # (B, P)
        probs = F.softmax(logits, dim=-1)
        max_p = probs.max(dim=-1).values
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1)
        ent_norm = ent / math.log(max(anc.shape[0], 2))
        return ent_norm.clamp(0.0, 1.0), max_p.clamp(0.0, 1.0)

    def forward(
        self,
        e_a: torch.Tensor,
        e_b: torch.Tensor,
        text_anchors: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ea = F.normalize(e_a.float(), dim=-1)
        eb = F.normalize(e_b.float(), dim=-1)

        h_a, p_a = self._semantic_uncertainty(ea, text_anchors)
        h_b, p_b = self._semantic_uncertainty(eb, text_anchors)
        cos_ab = (ea * eb).sum(dim=-1).clamp(-1.0, 1.0)
        d_ab = 0.5 * (1.0 - cos_ab)

        stats = torch.stack([h_a, h_b, h_a - h_b, p_a, p_b, d_ab], dim=-1)  # (B, 6)
        ca = self.emb_compress(ea)
        cb = self.emb_compress(eb)
        feat = torch.cat([ca, cb, (ca - cb).abs(), stats], dim=-1)

        # Asymmetric communication gates:
        # Prior bias favors B->A when H_A > H_B (A is uncertain, B is confident) and vice versa
        comm_logits = self.comm_gate_head(feat)
        asym_prior = torch.stack([h_a - h_b + 0.5 * d_ab, h_b - h_a + 0.5 * d_ab], dim=-1)
        comm_gates = torch.sigmoid(comm_logits + asym_prior)
        g_b2a = comm_gates[:, 0]
        g_a2b = comm_gates[:, 1]

        # Reliability-weighted fusion weights:
        # Prior bias favors lower-entropy modality directly (e.g., Infrared over Dark RGB on LLVIP!)
        w_logits = self.fusion_weight_head(feat)
        rel_prior = torch.stack([-2.0 * h_a, -2.0 * h_b], dim=-1)
        alphas = F.softmax(w_logits + rel_prior, dim=-1)  # (B, 2)
        alpha_a, alpha_b = alphas[:, 0], alphas[:, 1]

        base_fused = alpha_a.unsqueeze(-1) * ea + alpha_b.unsqueeze(-1) * eb
        if self.fusion_res_head is not None and self.res_scale is not None:
            res_delta = self.fusion_res_head(torch.cat([ea, eb, stats], dim=-1))
            e_fused = F.normalize(base_fused + self.res_scale * res_delta, dim=-1)
        else:
            e_fused = F.normalize(base_fused, dim=-1)

        # Adaptive test-time halting score u in [0, 1] (higher = harder / more conflicting -> keep recursing)
        hw = F.softmax(self.halt_logits, dim=0)
        uncertainty_score = hw[0] * torch.maximum(h_a, h_b) + hw[1] * d_ab

        return {
            "e_fused": e_fused.to(e_a.dtype),
            "alpha_a": alpha_a,
            "alpha_b": alpha_b,
            "g_b2a": g_b2a,
            "g_a2b": g_a2b,
            "h_a": h_a,
            "h_b": h_b,
            "d_ab": d_ab,
            "uncertainty": uncertainty_score,
        }
