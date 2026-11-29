"""Unified backbone factory supporting both LanguageBind (ICLR 2024) and ImageBind (CVPR 2023)."""

from __future__ import annotations

import os
from typing import Optional

import torch

from .imagebind_pure import PureImageBindSuite
from .languagebind_pure import PureLanguageBindSuite


def load_backbone_suite(
    cfg: dict,
    cache_dir: str,
    dtype: torch.dtype,
    device: torch.device,
    split_layer_override: Optional[int] = None,
    split_layer_b_override: Optional[int] = None,
):
    """Instantiates either `PureLanguageBindSuite` or `PureImageBindSuite` from a YAML config."""
    backbone = str(cfg.get("backbone", "languagebind")).lower()
    mod_a, mod_b = cfg["modality_a"], cfg["modality_b"]

    if backbone == "imagebind":
        sl_a = int(cfg.get("split_layer_a", 24 if mod_a in ("image", "video") else 8))
        sl_b = int(cfg.get("split_layer_b", 8 if mod_b in ("thermal", "audio") else 24))
        if split_layer_override is not None:
            sl_a = int(split_layer_override)
        if split_layer_b_override is not None:
            sl_b = int(split_layer_b_override)
        return PureImageBindSuite(
            modalities=[mod_a, mod_b],
            split_layers={mod_a: sl_a, mod_b: sl_b},
            cache_dir=cache_dir,
            dtype=dtype,
            device=device,
        )

    if backbone == "languagebind":
        sl = int(split_layer_override) if split_layer_override is not None else int(cfg.get("split_layer", 18))
        return PureLanguageBindSuite(
            modalities=[mod_a, mod_b],
            repo_overrides={mod_a: cfg["hf_repo_a"], mod_b: cfg["hf_repo_b"]},
            split_layer=sl,
            cache_dir=os.path.join(cache_dir, "hf_models"),
            dtype=dtype,
            device=device,
        )

    raise ValueError(f"Unsupported backbone '{backbone}', expected 'languagebind' or 'imagebind'")
