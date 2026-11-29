"""PCA Spectral-Rank, Top-k Grassmann Subspace Overlap, & Modality-Gap Diagnostics."""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def _pca_basis(x: torch.Tensor, q: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns top-q singular values and right singular vectors `(D, q)` of zero-centered `x`."""
    xc = x.detach().cpu().float()
    if xc.ndim > 2:
        xc = xc.reshape(-1, xc.shape[-1])
    xc = xc - xc.mean(dim=0, keepdim=True)
    q_eff = min(q, xc.shape[0] - 1, xc.shape[1])
    _, s, v = torch.svd_lowrank(xc, q=q_eff, niter=4)
    return s, v  # s: (q,), v: (D, q)


def compute_effective_rank(x: torch.Tensor, q: int = 64) -> Dict[str, float]:
    """Roy-Vetterli effective rank `erank(X) = exp(-sum p_i log p_i)` & cumulative top-k variance."""
    s, _ = _pca_basis(x, q=q)
    eig = s.pow(2)
    p = eig / eig.sum().clamp(min=1e-12)
    erank = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item())
    cum = torch.cumsum(p, dim=0)
    return {
        "erank": erank,
        "top3_var_pct": float(cum[min(2, len(cum) - 1)].item() * 100.0),
        "top16_var_pct": float(cum[min(15, len(cum) - 1)].item() * 100.0),
        "top32_var_pct": float(cum[min(31, len(cum) - 1)].item() * 100.0),
    }


def compute_grassmann_overlap(x_a: torch.Tensor, x_b: torch.Tensor, k: int = 16) -> float:
    """Top-k Grassmann subspace overlap `Omega_k = (1/k) ||U_A^T U_B||_F^2 in [0, 1]`.

    If ambient dimensions differ (e.g., ImageBind Vision 1280-d vs Thermal/Audio 768-d),
    returns `float('nan')` because subspaces do not live in the same ambient space.
    """
    if x_a.shape[-1] != x_b.shape[-1]:
        return float("nan")
    _, ua = _pca_basis(x_a, q=max(k, 32))
    _, ub = _pca_basis(x_b, q=max(k, 32))
    k_eff = min(k, ua.shape[1], ub.shape[1])
    overlap = (ua[:, :k_eff].t() @ ub[:, :k_eff]).pow(2).sum().item() / float(k_eff)
    return float(overlap)


def run_spectral_diagnostics(
    feats_a: torch.Tensor,
    feats_b: torch.Tensor,
    k: int = 16,
    q: int = 64,
) -> Dict[str, object]:
    """Computes full spectral-rank and cross-modal subspace orthogonality profile."""
    rank_a = compute_effective_rank(feats_a, q=q)
    rank_b = compute_effective_rank(feats_b, q=q)
    same_dim = feats_a.shape[-1] == feats_b.shape[-1]
    omega = compute_grassmann_overlap(feats_a, feats_b, k=k) if same_dim else None
    raw_cos = None
    if same_dim:
        a_flat = feats_a.detach().cpu().float().reshape(-1, feats_a.shape[-1])
        b_flat = feats_b.detach().cpu().float().reshape(-1, feats_b.shape[-1])
        n = min(a_flat.shape[0], b_flat.shape[0])
        raw_cos = float(torch.nn.functional.cosine_similarity(a_flat[:n], b_flat[:n], dim=-1).mean().item())
    return {
        "rank_a": rank_a,
        "rank_b": rank_b,
        f"grassmann_omega_{k}": omega,
        "raw_cosine": raw_cos,
    }
