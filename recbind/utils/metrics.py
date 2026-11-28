"""Official LanguageBind retrieval, classification, and Modality-Gap metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def compute_retrieval_metrics(sim_matrix: np.ndarray | torch.Tensor) -> Dict[str, float]:
    """Exact official LanguageBind retrieval metrics (R@1, R@5, R@10, MedR, MeanR).

    Matches `LanguageBind/vl_ret/metrics.py:compute_metrics` on an `(N, N)` similarity matrix.
    """
    if torch.is_tensor(sim_matrix):
        x = sim_matrix.detach().cpu().float().numpy()
    else:
        x = np.asarray(sim_matrix, dtype=np.float32)

    sx = np.sort(-x, axis=1)
    d = np.diag(-x)[:, np.newaxis]
    # Use first occurrence per row in case of ties
    ranks = np.argmax((sx - d) == 0, axis=1)
    n = len(ranks)
    return {
        "R@1": float(np.sum(ranks == 0) * 100.0 / n),
        "R@5": float(np.sum(ranks < 5) * 100.0 / n),
        "R@10": float(np.sum(ranks < 10) * 100.0 / n),
        "MedR": float(np.median(ranks) + 1.0),
        "MeanR": float(np.mean(ranks) + 1.0),
    }


def compute_classification_metrics(
    embeds: torch.Tensor,
    class_protos: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, float]:
    """Zero-shot / language-anchored classification Top-1, Top-5, Macro-F1."""
    e = F.normalize(embeds.detach().cpu().float(), dim=-1)
    p = F.normalize(class_protos.detach().cpu().float(), dim=-1)
    y = labels.detach().cpu().long()
    logits = e @ p.t()  # (N, C)
    num_classes = p.shape[0]
    preds = logits.argmax(dim=-1)
    top1 = float((preds == y).float().mean().item() * 100.0)

    k = min(5, num_classes)
    topk = logits.topk(k, dim=-1).indices
    top5 = float((topk == y.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0)

    # Macro F1 without sklearn dependency requirement
    f1s = []
    for c in range(num_classes):
        tp = float(((preds == c) & (y == c)).sum().item())
        fp = float(((preds == c) & (y != c)).sum().item())
        fn = float(((preds != c) & (y == c)).sum().item())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2 * tp / denom)
    macro_f1 = float(np.mean(f1s) * 100.0) if f1s else 0.0
    return {"Top1": top1, "Top5": top5, "MacroF1": macro_f1}


def compute_modality_gap(emb_a: torch.Tensor, emb_b: torch.Tensor) -> Dict[str, float]:
    """Quantifies the Modality Gap (Liang et al., NeurIPS 2022) & mean paired cosine alignment."""
    a = F.normalize(emb_a.detach().cpu().float(), dim=-1)
    b = F.normalize(emb_b.detach().cpu().float(), dim=-1)
    gap_l2 = float((a.mean(dim=0) - b.mean(dim=0)).norm(p=2).item())
    paired_cos = float((a * b).sum(dim=-1).mean().item())
    # Alignment vs Uniformity diagnostics (Wang & Isola, ICML 2020)
    align_l2 = float((a - b).pow(2).sum(dim=-1).mean().item())
    return {
        "modality_gap_l2": gap_l2,
        "paired_cosine": paired_cos,
        "alignment_l2": align_l2,
    }
