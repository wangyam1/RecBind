"""RecBind: Bidirectional Latent-Space Multi-Agent Recursion over Frozen LanguageBind.

Supports ALL controlled communication topologies under a single unified API so every
ablation in the paper is apples-to-apples (identical frozen backbones, splits, seeds):
- `zero_shot`:  Frozen LanguageBind R=1 (0 trainable params; naive `Norm(e_A + e_B)` fusion)
- `late_fusion`: Matched-parameter 768-d output-level MLP/CrossAttn refiner (NO ViT re-entry!)
- `self_rec_a`: Homogeneous Agent A self-recursion (`A <-> A`)
- `self_rec_b`: Homogeneous Agent B self-recursion (`B <-> B`)
- `unidir_b2a`: Unidirectional recursion (`B -> A + A <-> A`; Agent B stays static)
- `unidir_a2b`: Unidirectional recursion (`A -> B + B <-> B`; Agent A stays static)
- `bidir`:      Full Bidirectional Multi-Agent Latent Recursion (`A <-> B`)

Supports BOTH official LanguageBind inference paradigms with ZERO leakage:
1. `forward_joint(h_mid_a, h_mid_b, ...)`: Both modalities present (`V+A->T`, `RGB+I->T`).
2. `forward_single(side, h_mid, ...)`: Strictly ONE modality present (independent emergent
   retrieval `V->A` / `RGB->I`, single-modal `V->T` / `A->T`, or missing-modality test).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backbones.languagebind_pure import PureLanguageBindVisionEncoder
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
    "self_rec_a",
    "self_rec_b",
    "unidir_b2a",
    "unidir_a2b",
    "bidir",
)


class LateFusionBaseline(nn.Module):
    """Controlled output-level 768-d refiner baseline (NO frozen ViT late-layer re-entry).

    Directly answers the reviewer question: "Why re-enter frozen ViT layers[18:24] instead of
    just stacking a multi-layer MLP / gated fusion head on top of the frozen 768-d outputs?"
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


class RecBindModel(nn.Module):
    """Full RecBind model wrapping two 100% frozen LanguageBind encoders + lightweight RecursiveLinks."""

    def __init__(
        self,
        encoder_a: PureLanguageBindVisionEncoder,
        encoder_b: PureLanguageBindVisionEncoder,
        topology: str = "bidir",
        num_thoughts: int = 4,
        bottleneck_ratio: float = 0.5,
        max_rounds: int = 4,
        use_inner_link: bool = True,
        use_arbitrator: bool = True,
        use_thought_bridge: bool = True,
        num_semantic_anchors: int = 64,
        init_gate: float = 0.1,
    ):
        super().__init__()
        if topology not in VALID_TOPOLOGIES:
            raise ValueError(f"Unsupported topology '{topology}', expected one of {VALID_TOPOLOGIES}")

        self.topology = topology
        self.num_thoughts = num_thoughts
        self.max_rounds = max_rounds
        self.use_inner_link = use_inner_link
        self.use_arbitrator = use_arbitrator
        self.use_thought_bridge = use_thought_bridge

        # 100% frozen foundation encoders
        self.encoder_a = encoder_a.freeze()
        self.encoder_b = encoder_b.freeze()
        dim_a = encoder_a.spec.hidden_size
        dim_b = encoder_b.spec.hidden_size
        proj_dim = encoder_a.spec.projection_dim
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.proj_dim = proj_dim

        # Learnable logit temperature (initialized from LanguageBind) for contrastive & classification heads
        self.logit_scale = nn.Parameter(encoder_a.logit_scale.detach().clone().float())
        self.arbitrator: Optional[LanguageAnchoredArbitrator] = None
        self.late_fusion: Optional[LateFusionBaseline] = None

        if topology == "late_fusion":
            self.late_fusion = LateFusionBaseline(proj_dim=proj_dim, hidden_dim=1024)
            return

        if topology == "zero_shot":
            return

        # Compact latent thought poolers (one per agent)
        self.pooler_a = LatentThoughtPooler(dim_a, proj_dim, num_thoughts=num_thoughts)
        self.pooler_b = LatentThoughtPooler(dim_b, proj_dim, num_thoughts=num_thoughts)

        # Stage-1 & Stage-2 InnerLinks (in-manifold self-recursion)
        self.inner_a = InnerLink(dim_a, bottleneck_ratio=bottleneck_ratio, max_rounds=max_rounds) if use_inner_link else nn.Identity()
        self.inner_b = InnerLink(dim_b, bottleneck_ratio=bottleneck_ratio, max_rounds=max_rounds) if use_inner_link else nn.Identity()

        # Cross-modal OuterLinks (B -> A and A -> B)
        self.outer_b2a = CrossModalOuterLink(dim_b, dim_a, bottleneck_ratio=bottleneck_ratio, init_gate=init_gate)
        self.outer_a2b = CrossModalOuterLink(dim_a, dim_b, bottleneck_ratio=bottleneck_ratio, init_gate=init_gate)

        # Self-recursion thought projection scale (for A<->A / B<->B)
        self.self_gate_a = nn.Parameter(torch.full((dim_a,), init_gate))
        self.self_gate_b = nn.Parameter(torch.full((dim_b,), init_gate))

        # Cross-Modal Thought Bridges (supports both homogeneous & heterogeneous dim_a != dim_b!)
        self.bridge_a2b = CrossModalThoughtBridge(dim_a, dim_b, bottleneck_ratio=bottleneck_ratio) if use_thought_bridge else None
        self.bridge_b2a = CrossModalThoughtBridge(dim_b, dim_a, bottleneck_ratio=bottleneck_ratio) if use_thought_bridge else None

        # Language-Anchored Uncertainty Arbitrator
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
        """Parameters trained during Stage-1 self-supervised Inner-Outer manifold alignment."""
        mods = [self.pooler_a, self.pooler_b, self.outer_b2a, self.outer_a2b]
        if isinstance(self.inner_a, nn.Module):
            mods.append(self.inner_a)
        if isinstance(self.inner_b, nn.Module):
            mods.append(self.inner_b)
        if self.bridge_a2b is not None:
            mods.extend([self.bridge_a2b, self.bridge_b2a])
        params: List[nn.Parameter] = []
        for m in mods:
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
    ) -> Dict[str, torch.Tensor]:
        """Stage-1 self-supervised Inner-Outer manifold warm-start (ZERO task labels needed).

        Extracts Round-1 frozen states from both agents, distills latent thoughts `S_A, S_B`,
        and maps `B -> A` and `A -> B` into the partner's layer-L_s manifold for cosine+MSE+rank
        alignment alongside ThoughtBridge distillation.
        """
        with torch.no_grad():
            out_a1 = self.encoder_a.encode_late(h_mid_a)
            out_b1 = self.encoder_b.encode_late(h_mid_b)
            # Layer-L_s target reference manifold summary (CLS + mean patch tokens)
            ref_a = h_mid_a.mean(dim=1)  # (B, N_a, D)
            ref_b = h_mid_b.mean(dim=1)  # (B, N_b, D)
            # Build K manifold target anchors per sample: CLS + (K-1) pooled spatial/spectral chunks
            tgt_a = self._manifold_targets(ref_a, self.num_thoughts)
            tgt_b = self._manifold_targets(ref_b, self.num_thoughts)

        s_a = self.pooler_a(out_a1["tokens"].detach(), out_a1["embed"].detach())
        s_b = self.pooler_b(out_b1["tokens"].detach(), out_b1["embed"].detach())

        proj_b2a = self.outer_b2a.forward_ungated(s_b)
        proj_a2b = self.outer_a2b.forward_ungated(s_a)

        in_a = self._apply_inner("a", 0.5 * tgt_a + 0.5 * proj_b2a, round_idx=1)
        in_b = self._apply_inner("b", 0.5 * tgt_b + 0.5 * proj_a2b, round_idx=1)

        pred_b_from_a = self.bridge_a2b(s_a) if self.bridge_a2b is not None else None
        pred_a_from_b = self.bridge_b2a(s_b) if self.bridge_b2a is not None else None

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
        if r1_cache is not None and not return_attn:
            out1 = r1_cache
        else:
            with torch.no_grad():
                out1 = enc.encode_late(h_mid, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)

        if self.topology == "zero_shot":
            return {
                "embeds": [out1["embed"]],
                "final_embed": out1["embed"],
                "attns": [out1.get("cls_attn")] if return_attn else [],
            }

        if self.topology == "late_fusion":
            e_ref = self.late_fusion.forward_single(side, out1["embed"])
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

        cur_tokens = out1["tokens"]
        cur_embed = out1["embed"]
        thoughts_acc: Optional[torch.Tensor] = None

        for r in range(2, num_rounds + 1):
            s_self = pooler(cur_tokens, cur_embed)
            z_self = s_self * self_gate.view(1, 1, -1)

            # In cross-modal topologies, hallucinate partner thoughts via distilled CrossModalThoughtBridge
            if bridge is not None and self.topology in ("unidir_b2a", "unidir_a2b", "bidir"):
                s_virt_partner = bridge(s_self)
                z_partner = outer_in(s_virt_partner)
                z_step = z_self + z_partner
            else:
                z_step = z_self

            z_step = self._apply_inner(side, z_step, round_idx=r - 1)
            thoughts_acc = z_step if thoughts_acc is None else (0.5 * thoughts_acc + 0.5 * z_step)

            out_r = enc.encode_late(h_mid, thought_tokens=thoughts_acc, return_attn=return_attn)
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
        # Round 1: EXACT frozen LanguageBind execution (zero trainable inputs -> strictly no_grad for speed & VRAM!)
        with torch.no_grad():
            out_a1 = self.encoder_a.encode_late(h_mid_a, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)
            out_b1 = self.encoder_b.encode_late(h_mid_b, thought_tokens=None, return_attn=return_attn, use_checkpoint=False)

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
            }

        if self.topology == "late_fusion":
            lf = self.late_fusion.forward_joint(out_a1["embed"], out_b1["embed"])
            return {
                "embeds_a": [out_a1["embed"], lf["e_a"]],
                "embeds_b": [out_b1["embed"], lf["e_b"]],
                "embeds_fused": [
                    F.normalize(0.5 * out_a1["embed"].float() + 0.5 * out_b1["embed"].float(), dim=-1),
                    lf["e_fused"],
                ],
                "final_a": lf["e_a"],
                "final_b": lf["e_b"],
                "final_fused": lf["e_fused"],
                "rounds_executed": torch.ones(h_mid_a.shape[0], device=h_mid_a.device),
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

            s_a = self.pooler_a(cur_tok_a, cur_emb_a)
            s_b = self.pooler_b(cur_tok_b, cur_emb_b)
            if return_thoughts:
                thoughts_log["s_a"].append(s_a)
                thoughts_log["s_b"].append(s_b)
                if self.bridge_a2b is not None:
                    thoughts_log["pred_b"].append(self.bridge_a2b(s_a))
                    thoughts_log["pred_a"].append(self.bridge_b2a(s_b))

            next_tok_a, next_emb_a = cur_tok_a, cur_emb_a
            next_tok_b, next_emb_b = cur_tok_b, cur_emb_b
            attn_a_r, attn_b_r = None, None

            # Agent A latent update (B -> A cross-modal + A <-> A self-feedback)
            if update_a:
                z_a = s_a * self.self_gate_a.view(1, 1, -1)
                if cross_b2a:
                    z_a = z_a + self.outer_b2a(s_b, scalar_gate=cur_arb["g_b2a"])
                z_a = self._apply_inner("a", z_a, round_idx=r - 1)
                acc_z_a = z_a if acc_z_a is None else (0.5 * acc_z_a + 0.5 * z_a)

                if halt_threshold is not None and not self.training and not active_mask.all():
                    # Only execute frozen late ViT blocks for active (uncertain) samples!
                    idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                    sub_out = self.encoder_a.encode_late(
                        h_mid_a[idx], thought_tokens=acc_z_a[idx], return_attn=return_attn
                    )
                    next_tok_a = cur_tok_a.clone()
                    next_emb_a = cur_emb_a.clone()
                    next_tok_a[idx] = sub_out["tokens"]
                    next_emb_a[idx] = sub_out["embed"]
                else:
                    out_a_r = self.encoder_a.encode_late(h_mid_a, thought_tokens=acc_z_a, return_attn=return_attn)
                    next_tok_a, next_emb_a = out_a_r["tokens"], out_a_r["embed"]
                    attn_a_r = out_a_r.get("cls_attn")

            # Agent B latent update (A -> B cross-modal + B <-> B self-feedback)
            if update_b:
                z_b = s_b * self.self_gate_b.view(1, 1, -1)
                if cross_a2b:
                    z_b = z_b + self.outer_a2b(s_a, scalar_gate=cur_arb["g_a2b"])
                z_b = self._apply_inner("b", z_b, round_idx=r - 1)
                acc_z_b = z_b if acc_z_b is None else (0.5 * acc_z_b + 0.5 * z_b)

                if halt_threshold is not None and not self.training and not active_mask.all():
                    idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                    sub_out = self.encoder_b.encode_late(
                        h_mid_b[idx], thought_tokens=acc_z_b[idx], return_attn=return_attn
                    )
                    next_tok_b = cur_tok_b.clone()
                    next_emb_b = cur_emb_b.clone()
                    next_tok_b[idx] = sub_out["tokens"]
                    next_emb_b[idx] = sub_out["embed"]
                else:
                    out_b_r = self.encoder_b.encode_late(h_mid_b, thought_tokens=acc_z_b, return_attn=return_attn)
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

        res: Dict[str, object] = {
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
