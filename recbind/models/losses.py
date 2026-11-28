"""Contrastive learning & manifold alignment losses for RecBind.

Implements our 3 key contrastive innovations (each cleanly toggleable for ablation):
1. `TriGeoContrastiveLoss` (`Rec-TriGeoNCE`):
   - Direct non-language cross-modal InfoNCE (`A <-> B`) to close the Modality Gap.
   - Language-anchored contrastive alignment (`A <-> T`, `B <-> T`, `AB <-> T`).
   - Exact closed-form **Tri-Modal Gramian Simplex Volume InfoNCE** over `(A, B, T)` triplets
     (`det G(a,b,t) = 1 + 2(a.b)(b.t)(a.t) - (a.b)^2 - (b.t)^2 - (a.t)^2`), pulling all three
     modalities onto a shared ray simultaneously without unstable SVD/det backward passes.
2. `RecursiveMarginLoss` (`Rec-MarginNCE`):
   - Enforces monotonic round-over-round hard-negative margin improvement across depth
     `r = 1 -> 2 -> ... -> R` using stop-gradient on round `r-1` so recursion never degrades
     the frozen Round-1 LanguageBind anchor.
3. `CorruptionConsistencyLoss`:
   - Training-only stochastic modality corruption denoising: contrasts recursively recovered
     embeddings from corrupted inputs against clean detached anchors & language targets.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def symmetric_infonce(
    emb_x: torch.Tensor,
    emb_y: torch.Tensor,
    logit_scale: torch.Tensor | float = 14.2857,
) -> torch.Tensor:
    """Standard symmetric CLIP/LanguageBind InfoNCE loss over L2-normalized `(B, D)` embeddings."""
    x = F.normalize(emb_x.float(), dim=-1)
    y = F.normalize(emb_y.float(), dim=-1)
    scale = logit_scale.exp().clamp(max=100.0) if torch.is_tensor(logit_scale) else float(logit_scale)
    logits = scale * (x @ y.t())
    targets = torch.arange(x.shape[0], device=x.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


def compute_gram_volume_matrix(
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    candidates_c: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact closed-form 3-modal Gramian parallelotope volume matrix `V[i, j] = Vol(a_i, b_i, c_j)`.

    For unit vectors (a, b, c) in S^{D-1}:
        det G(a, b, c) = 1 + 2 (a·b)(b·c)(a·c) - (a·b)^2 - (b·c)^2 - (a·c)^2 >= 0
        V(a, b, c)     = sqrt(max(det G, 0) + eps)

    Lower volume => tighter simultaneous 3-way collinearity!
    Shape: `(B, M)` where `B = anchor_a.shape[0]`, `M = candidates_c.shape[0]`.
    """
    a = F.normalize(anchor_a.float(), dim=-1)  # (B, D)
    b = F.normalize(anchor_b.float(), dim=-1)  # (B, D)
    c = F.normalize(candidates_c.float(), dim=-1)  # (M, D)

    ab = (a * b).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)  # (B, 1)
    ac = (a @ c.t()).clamp(-1.0, 1.0)  # (B, M)
    bc = (b @ c.t()).clamp(-1.0, 1.0)  # (B, M)

    det_g = 1.0 + 2.0 * ab * ac * bc - ab.pow(2) - ac.pow(2) - bc.pow(2)
    return torch.sqrt(det_g.clamp(min=0.0) + eps)


def tri_modal_gram_loss(
    e_a: torch.Tensor,
    e_b: torch.Tensor,
    e_t: torch.Tensor,
    volume_scale: float = 10.0,
) -> torch.Tensor:
    """Symmetric 3-way Tri-Modal Gramian Volume InfoNCE over `(e_a, e_b, e_t)` in a batch.

    Minimizes the parallelotope volume of matched triplets `(i, i, i)` while pushing apart
    mismatched `(i, i, j)` (wrong text), `(i, j, i)` (wrong B), and `(j, i, i)` (wrong A).
    """
    bsz = e_a.shape[0]
    targets = torch.arange(bsz, device=e_a.device)

    # 1) Fix (A_i, B_i), contrast over all T_j
    vol_ab_t = compute_gram_volume_matrix(e_a, e_b, e_t)  # (B, B)
    loss_t = F.cross_entropy(-volume_scale * vol_ab_t, targets)

    # 2) Fix (A_i, T_i), contrast over all B_j
    vol_at_b = compute_gram_volume_matrix(e_a, e_t, e_b)  # (B, B)
    loss_b = F.cross_entropy(-volume_scale * vol_at_b, targets)

    # 3) Fix (B_i, T_i), contrast over all A_j
    vol_bt_a = compute_gram_volume_matrix(e_b, e_t, e_a)  # (B, B)
    loss_a = F.cross_entropy(-volume_scale * vol_bt_a, targets)

    return (loss_t + loss_b + loss_a) / 3.0


def supervised_contrastive_loss(
    emb_x: torch.Tensor,
    emb_y: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Class-aware multi-positive cross-modal contrastive loss (useful for classification benchmarks like AVE/LLVIP)."""
    x = F.normalize(emb_x.float(), dim=-1)
    y = F.normalize(emb_y.float(), dim=-1)
    logits = (x @ y.t()) / temperature  # (B, B)
    pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()  # (B, B)
    log_prob = F.log_softmax(logits, dim=-1)
    mean_log_pos = (pos_mask * log_prob).sum(dim=-1) / pos_mask.sum(dim=-1).clamp(min=1.0)
    return -mean_log_pos.mean()


def _variance_covariance_reg(x: torch.Tensor, target_std: float = 0.5) -> torch.Tensor:
    """VICReg-style spectral-rank preservation preventing low-rank collapse in Stage-1 projection."""
    flat = x.reshape(-1, x.shape[-1]).float()
    if flat.shape[0] < 4:
        return flat.new_zeros(())
    flat = flat - flat.mean(dim=0, keepdim=True)
    std = torch.sqrt(flat.var(dim=0) + 1e-4)
    var_loss = F.relu(target_std - std).mean()
    cov = (flat.t() @ flat) / (flat.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).mean()
    return var_loss + 0.05 * cov_loss


class Stage1ManifoldAlignmentLoss(nn.Module):
    """Self-supervised Stage-1 Inner-Outer alignment loss (ZERO task labels).

    Directly mirrors NeurIPS 2026 RecursiveMAS inner loss (`Cosine + 0.1 * MSE`), augmented with:
    - Spectral-rank preservation (`var_cov_weight`) to avoid the low-rank collapse observed in raw OuterLinks.
    - Cross-modal ThoughtBridge distillation so independent single-modal retrieval works out of the box.
    """

    def __init__(
        self,
        cos_weight: float = 1.0,
        mse_weight: float = 0.1,
        rank_weight: float = 0.05,
        bridge_weight: float = 0.5,
    ):
        super().__init__()
        self.cos_weight = cos_weight
        self.mse_weight = mse_weight
        self.rank_weight = rank_weight
        self.bridge_weight = bridge_weight

    def _align_pair(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p = pred.float()
        t = target.detach().float()
        cos_l = (1.0 - F.cosine_similarity(p, t, dim=-1)).mean()
        mse_l = F.mse_loss(p, t)
        return cos_l, mse_l

    def forward(self, out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        c_oa, m_oa = self._align_pair(out["proj_b2a"], out["tgt_a"])
        c_ob, m_ob = self._align_pair(out["proj_a2b"], out["tgt_b"])
        c_ia, m_ia = self._align_pair(out["in_a"], out["tgt_a"])
        c_ib, m_ib = self._align_pair(out["in_b"], out["tgt_b"])

        cos_loss = 0.25 * (c_oa + c_ob + c_ia + c_ib)
        mse_loss = 0.25 * (m_oa + m_ob + m_ia + m_ib)
        rank_loss = 0.5 * (_variance_covariance_reg(out["in_a"]) + _variance_covariance_reg(out["in_b"]))

        bridge_loss = cos_loss.new_zeros(())
        if out.get("pred_b_from_a") is not None:
            cb1, mb1 = self._align_pair(out["pred_b_from_a"], out["s_b"])
            cb2, mb2 = self._align_pair(out["pred_a_from_b"], out["s_a"])
            bridge_loss = 0.5 * (cb1 + cb2) + 0.1 * 0.5 * (mb1 + mb2)

        total = (
            self.cos_weight * cos_loss
            + self.mse_weight * mse_loss
            + self.rank_weight * rank_loss
            + self.bridge_weight * bridge_loss
        )
        return {
            "loss": total,
            "cos_loss": cos_loss.detach(),
            "mse_loss": mse_loss.detach(),
            "rank_loss": rank_loss.detach(),
            "bridge_loss": bridge_loss.detach(),
        }


class RecBindCompositeLoss(nn.Module):
    """Unified Stage-2 Recursive Contrastive Objective supporting Retrieval & Classification benchmarks."""

    def __init__(
        self,
        task_type: str = "retrieval",  # "retrieval" | "classification"
        w_cross: float = 1.0,
        w_lang: float = 1.0,
        w_tri_geo: float = 0.5,
        w_mono: float = 0.3,
        w_corr: float = 0.4,
        w_bridge: float = 0.25,
        w_anchor: float = 0.05,
        w_inter_round: float = 0.25,
        mono_margin: float = 0.02,
        gram_scale: float = 10.0,
    ):
        super().__init__()
        assert task_type in ("retrieval", "classification")
        self.task_type = task_type
        self.w_cross = w_cross
        self.w_lang = w_lang
        self.w_tri_geo = w_tri_geo
        self.w_mono = w_mono
        self.w_corr = w_corr
        self.w_bridge = w_bridge
        self.w_anchor = w_anchor
        self.w_inter_round = w_inter_round
        self.mono_margin = mono_margin
        self.gram_scale = gram_scale

    def _hard_neg_margin_retrieval(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        sim = F.normalize(x.float(), dim=-1) @ F.normalize(y.float(), dim=-1).t()
        pos = sim.diag()
        mask = torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
        hard_neg = sim.masked_fill(mask, -2.0).max(dim=-1).values
        return pos - hard_neg

    def _hard_neg_margin_cls(self, emb: torch.Tensor, class_protos: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = F.normalize(emb.float(), dim=-1) @ F.normalize(class_protos.float(), dim=-1).t()
        pos = sim[torch.arange(sim.shape[0], device=sim.device), labels]
        mask = F.one_hot(labels, num_classes=class_protos.shape[0]).bool()
        hard_neg = sim.masked_fill(mask, -2.0).max(dim=-1).values
        return pos - hard_neg

    def _round_contrastive_loss(
        self,
        e_a: torch.Tensor,
        e_b: torch.Tensor,
        e_f: torch.Tensor,
        logit_scale: torch.Tensor,
        text_embeds: Optional[torch.Tensor] = None,
        class_protos: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        scale = logit_scale.exp().clamp(max=100.0)
        # 1. Direct Cross-Modal Contrastive Loss (A <-> B)
        l_cross = symmetric_infonce(e_a, e_b, scale)

        # 2. Language-Anchored Alignment + 3. Tri-Modal Gramian Volume Loss
        if self.task_type == "retrieval":
            has_distinct_text = text_embeds is not None and float(text_embeds.float().std(dim=0).mean().item()) > 1e-4
            if has_distinct_text:
                assert text_embeds is not None
                l_lang = (
                    symmetric_infonce(e_f, text_embeds, scale)
                    + 0.5 * symmetric_infonce(e_a, text_embeds, scale)
                    + 0.5 * symmetric_infonce(e_b, text_embeds, scale)
                ) / 2.0
                l_geo = (
                    tri_modal_gram_loss(e_a, e_b, text_embeds, volume_scale=self.gram_scale)
                    if self.w_tri_geo > 0
                    else l_cross.new_zeros(())
                )
            else:
                # Pure paired cross-modal retrieval (e.g., LLVIP RGB<->Thermal without per-image captions)
                l_lang = l_cross.new_zeros(())
                l_geo = l_cross.new_zeros(())
        else:
            assert class_protos is not None and labels is not None
            protos = F.normalize(class_protos.float(), dim=-1)
            logits_f = scale * (F.normalize(e_f.float(), dim=-1) @ protos.t())
            logits_a = scale * (F.normalize(e_a.float(), dim=-1) @ protos.t())
            logits_b = scale * (F.normalize(e_b.float(), dim=-1) @ protos.t())
            l_lang = (
                F.cross_entropy(logits_f, labels)
                + 0.35 * F.cross_entropy(logits_a, labels)
                + 0.35 * F.cross_entropy(logits_b, labels)
            ) / 1.7
            # Tri-modal Gramian volume against ground-truth class text prototypes!
            if self.w_tri_geo > 0:
                gt_text = protos[labels]
                # Contrast matched (a_i, b_i, proto_y) against all class prototypes C
                vol_ab_c = compute_gram_volume_matrix(e_a, e_b, protos)  # (B, C)
                l_geo_cls = F.cross_entropy(-self.gram_scale * vol_ab_c, labels)
                # Plus in-batch instance-level tri-modal volume
                l_geo_inst = tri_modal_gram_loss(e_a, e_b, gt_text, volume_scale=self.gram_scale)
                l_geo = 0.7 * l_geo_cls + 0.3 * l_geo_inst
            else:
                l_geo = l_cross.new_zeros(())

        return {"l_cross": l_cross, "l_lang": l_lang, "l_geo": l_geo}

    def forward(
        self,
        out_joint: Dict[str, object],
        logit_scale: torch.Tensor,
        text_embeds: Optional[torch.Tensor] = None,
        class_protos: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        out_single_a: Optional[Dict[str, object]] = None,
        out_single_b: Optional[Dict[str, object]] = None,
        out_corrupted: Optional[Dict[str, object]] = None,
    ) -> Dict[str, torch.Tensor]:
        embeds_a: List[torch.Tensor] = out_joint["embeds_a"]  # type: ignore[assignment]
        embeds_b: List[torch.Tensor] = out_joint["embeds_b"]  # type: ignore[assignment]
        embeds_f: List[torch.Tensor] = out_joint["embeds_fused"]  # type: ignore[assignment]
        num_r = len(embeds_f)

        # Final round primary contrastive objective
        final_terms = self._round_contrastive_loss(
            embeds_a[-1], embeds_b[-1], embeds_f[-1], logit_scale, text_embeds, class_protos, labels
        )
        l_cross = final_terms["l_cross"]
        l_lang = final_terms["l_lang"]
        l_geo = final_terms["l_geo"]

        # Lightly supervise intermediate rounds r = 2 .. R-1 (mirrors RecursiveMAS multi-round credit assignment)
        if num_r > 2 and self.w_inter_round > 0:
            inter_c, inter_l, inter_g = 0.0, 0.0, 0.0
            for r_idx in range(1, num_r - 1):
                rt = self._round_contrastive_loss(
                    embeds_a[r_idx], embeds_b[r_idx], embeds_f[r_idx], logit_scale, text_embeds, class_protos, labels
                )
                inter_c = inter_c + rt["l_cross"]
                inter_l = inter_l + rt["l_lang"]
                inter_g = inter_g + rt["l_geo"]
            denom = float(num_r - 2)
            l_cross = l_cross + self.w_inter_round * (inter_c / denom)
            l_lang = l_lang + self.w_inter_round * (inter_l / denom)
            l_geo = l_geo + self.w_inter_round * (inter_g / denom)

        # Innovation 2: Monotonic Recursive Hard-Negative Margin Loss (r=2..R beats sg(r-1))
        has_distinct_text = text_embeds is not None and float(text_embeds.float().std(dim=0).mean().item()) > 1e-4
        l_mono = l_cross.new_zeros(())
        if num_r >= 2 and self.w_mono > 0:
            mono_acc = l_cross.new_zeros(())
            for r_idx in range(1, num_r):
                if self.task_type == "retrieval" and has_distinct_text and text_embeds is not None:
                    m_cur = self._hard_neg_margin_retrieval(embeds_f[r_idx], text_embeds)
                    m_prev = self._hard_neg_margin_retrieval(embeds_f[r_idx - 1].detach(), text_embeds)
                elif class_protos is not None and labels is not None:
                    m_cur = self._hard_neg_margin_cls(embeds_f[r_idx], class_protos, labels)
                    m_prev = self._hard_neg_margin_cls(embeds_f[r_idx - 1].detach(), class_protos, labels)
                else:
                    m_cur = self._hard_neg_margin_retrieval(embeds_a[r_idx], embeds_b[r_idx])
                    m_prev = self._hard_neg_margin_retrieval(embeds_a[r_idx - 1].detach(), embeds_b[r_idx - 1].detach())
                mono_acc = mono_acc + F.relu(self.mono_margin - (m_cur - m_prev)).mean()
            l_mono = mono_acc / float(num_r - 1)

        # Bridge distillation + independent single-modal emergent alignment (`V -> A`, `RGB -> I`!)
        l_bridge = l_cross.new_zeros(())
        if self.w_bridge > 0:
            thoughts = out_joint.get("thoughts")
            if isinstance(thoughts, dict) and thoughts.get("pred_b"):
                b_acc = l_cross.new_zeros(())
                n_t = len(thoughts["pred_b"])
                for sa, sb, pb, pa in zip(thoughts["s_a"], thoughts["s_b"], thoughts["pred_b"], thoughts["pred_a"]):
                    b_acc = b_acc + 0.5 * (
                        (1.0 - F.cosine_similarity(pb.float(), sb.detach().float(), dim=-1)).mean()
                        + (1.0 - F.cosine_similarity(pa.float(), sa.detach().float(), dim=-1)).mean()
                    )
                l_bridge = l_bridge + b_acc / float(n_t)

            if out_single_a is not None and out_single_b is not None:
                sa_emb: torch.Tensor = out_single_a["final_embed"]  # type: ignore[assignment]
                sb_emb: torch.Tensor = out_single_b["final_embed"]  # type: ignore[assignment]
                scale = logit_scale.exp().clamp(max=100.0)
                l_bridge = l_bridge + symmetric_infonce(sa_emb, sb_emb, scale)
                if self.task_type == "retrieval" and has_distinct_text and text_embeds is not None:
                    l_bridge = l_bridge + 0.5 * (
                        symmetric_infonce(sa_emb, text_embeds, scale) + symmetric_infonce(sb_emb, text_embeds, scale)
                    )
                elif class_protos is not None and labels is not None:
                    protos = F.normalize(class_protos.float(), dim=-1)
                    l_bridge = l_bridge + 0.5 * (
                        F.cross_entropy(scale * (F.normalize(sa_emb.float(), dim=-1) @ protos.t()), labels)
                        + F.cross_entropy(scale * (F.normalize(sb_emb.float(), dim=-1) @ protos.t()), labels)
                    )

        # Innovation 3: Training-only Corruption-Consistency Contrastive Denoising
        l_corr = l_cross.new_zeros(())
        if out_corrupted is not None and self.w_corr > 0:
            cf = out_corrupted["final_fused"]  # type: ignore[assignment]
            ca = out_corrupted["final_a"]  # type: ignore[assignment]
            cb = out_corrupted["final_b"]  # type: ignore[assignment]
            # Pull recursively denoised corrupted embeddings toward clean detached final embeddings + text
            l_corr = (
                (1.0 - F.cosine_similarity(cf.float(), embeds_f[-1].detach().float(), dim=-1)).mean()
                + 0.5 * (1.0 - F.cosine_similarity(ca.float(), embeds_a[-1].detach().float(), dim=-1)).mean()
                + 0.5 * (1.0 - F.cosine_similarity(cb.float(), embeds_b[-1].detach().float(), dim=-1)).mean()
            )
            if self.task_type == "classification" and class_protos is not None and labels is not None:
                scale = logit_scale.exp().clamp(max=100.0)
                protos = F.normalize(class_protos.float(), dim=-1)
                l_corr = l_corr + 0.5 * F.cross_entropy(scale * (F.normalize(cf.float(), dim=-1) @ protos.t()), labels)
            elif self.task_type == "retrieval" and has_distinct_text and text_embeds is not None:
                l_corr = l_corr + 0.5 * symmetric_infonce(cf, text_embeds, logit_scale)

        # Anchor preservation (prevents catastrophic drift from LanguageBind's zero-shot semantic manifold)
        l_anchor = l_cross.new_zeros(())
        if self.w_anchor > 0 and num_r >= 2:
            l_anchor = 0.5 * (
                (1.0 - F.cosine_similarity(embeds_a[-1].float(), embeds_a[0].detach().float(), dim=-1)).mean()
                + (1.0 - F.cosine_similarity(embeds_b[-1].float(), embeds_b[0].detach().float(), dim=-1)).mean()
            )

        total = (
            self.w_cross * l_cross
            + self.w_lang * l_lang
            + self.w_tri_geo * l_geo
            + self.w_mono * l_mono
            + self.w_corr * l_corr
            + self.w_bridge * l_bridge
            + self.w_anchor * l_anchor
        )
        return {
            "loss": total,
            "l_cross": l_cross.detach(),
            "l_lang": l_lang.detach(),
            "l_geo": l_geo.detach(),
            "l_mono": l_mono.detach(),
            "l_corr": l_corr.detach(),
            "l_bridge": l_bridge.detach(),
            "l_anchor": l_anchor.detach(),
        }
