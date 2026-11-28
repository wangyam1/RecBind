"""Evaluation metrics and spectral-geometric diagnostics."""

from .metrics import compute_classification_metrics, compute_modality_gap, compute_retrieval_metrics
from .spectral import compute_effective_rank, compute_grassmann_overlap, run_spectral_diagnostics

__all__ = [
    "compute_retrieval_metrics",
    "compute_classification_metrics",
    "compute_modality_gap",
    "compute_effective_rank",
    "compute_grassmann_overlap",
    "run_spectral_diagnostics",
]
