#!/usr/bin/env python3
"""Diagnostic script for Frozen LanguageBind (Spectral Rank, Grassmann Overlap, Modality Gap & Zero-Shot Baselines).

Measures the empirical phenomena motivating RecBind directly on official LanguageBind benchmarks:
1. Mid-layer (`layers[split_layer]`) Roy-Vetterli Effective Rank (`erank`) & Top-16 Grassmann Overlap (`Omega_16`).
2. Final 768-d output Modality Gap (`||mu_A - mu_B||_2`) & paired cosine alignment.
3. Exact Frozen LanguageBind Zero-Shot performance across:
   - Single-modal `A -> T`, `B -> T`
   - Naive fusion `A + B -> T` (exposing negative fusion interference, e.g., on LLVIP!)
   - Emergent cross-modal retrieval `A -> B`, `B -> A` (exposing the cross-modal gap!)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from recbind.backbones.factory import load_backbone_suite
from recbind.data.ave_dataset import AVEDataset, build_ave_prompts, prepare_ave_dataset
from recbind.data.llvip_dataset import LLVIPDataset, build_llvip_prompts, prepare_llvip_dataset
from recbind.data.msrvtt_dataset import MSRVTTDataset, prepare_msrvtt_dataset
from recbind.utils.metrics import compute_classification_metrics, compute_modality_gap, compute_retrieval_metrics
from recbind.utils.spectral import run_spectral_diagnostics


@torch.no_grad()
def encode_class_prototypes(suite, prompt_groups: List[List[str]], device: torch.device) -> torch.Tensor:
    protos = []
    for prompts in prompt_groups:
        embs = suite.encode_texts(prompts, device=device)
        proto = F.normalize(embs.mean(dim=0, keepdim=True), dim=-1)
        protos.append(proto)
    return torch.cat(protos, dim=0)  # (C, proj_dim)


def build_eval_dataset(cfg: dict, cache_dir: str, split: str, max_samples: int | None, llvip_mode: str = "cls",
                       corr_a: str | None = None, sev_a: float = 0.0, corr_b: str | None = None, sev_b: float = 0.0):
    ds_name = cfg["dataset"]
    if ds_name == "ave":
        root = prepare_ave_dataset(cache_dir)
        return AVEDataset(
            root, split=split, num_frames=int(cfg.get("num_frames", 8)), max_samples=max_samples,
            video_corruption=corr_a, video_severity=sev_a, audio_corruption=corr_b, audio_severity=sev_b,
            audio_mode=str(cfg.get("audio_mode", "languagebind")),
        ), build_ave_prompts()
    if ds_name == "llvip":
        root = prepare_llvip_dataset(cache_dir)
        sp = "test" if split in ("val", "test") else "train"
        return LLVIPDataset(
            root, split=sp, mode=llvip_mode, max_samples=max_samples,
            rgb_corruption=corr_a, rgb_severity=sev_a, thermal_corruption=corr_b, thermal_severity=sev_b,
            thermal_mode=str(cfg.get("thermal_mode", "rgb_clip")),
        ), build_llvip_prompts()
    if ds_name == "msrvtt":
        root = prepare_msrvtt_dataset(cache_dir, download_train=(split == "train"))
        return MSRVTTDataset(
            root, split=split, num_frames=int(cfg.get("num_frames", 8)), max_samples=max_samples,
            video_corruption=corr_a, video_severity=sev_a, audio_corruption=corr_b, audio_severity=sev_b,
        ), None
    raise ValueError(f"Unknown dataset: {ds_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="./recbind_cache")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--llvip_mode", type=str, default="cls", choices=["cls", "retrieval"])
    parser.add_argument("--thermal_mode", type=str, default=None, choices=["rgb_clip", "gray_raw", "gray_clip"])
    parser.add_argument("--max_samples", type=int, default=402)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--corr_a", type=str, default=None)
    parser.add_argument("--sev_a", type=float, default=0.0)
    parser.add_argument("--corr_b", type=str, default=None)
    parser.add_argument("--sev_b", type=float, default=0.0)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.thermal_mode is not None:
        cfg["thermal_mode"] = args.thermal_mode

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if device.type == "cpu":
        dtype = torch.float32

    mod_a, mod_b = cfg["modality_a"], cfg["modality_b"]
    suite = load_backbone_suite(
        cfg=cfg,
        cache_dir=args.cache_dir,
        dtype=dtype,
        device=device,
    )

    ds, prompt_groups = build_eval_dataset(
        cfg, os.path.join(args.cache_dir, "datasets"), args.split, args.max_samples, args.llvip_mode,
        args.corr_a, args.sev_a, args.corr_b, args.sev_b,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    enc_a = suite.encoders[mod_a]
    enc_b = suite.encoders[mod_b]

    embs_a, embs_b, labels, captions = [], [], [], []
    mid_a_samples, mid_b_samples = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Diagnosing frozen LanguageBind ({cfg['dataset']})"):
            xa = batch["mod_a"].to(device=device, dtype=dtype)
            xb = batch["mod_b"].to(device=device, dtype=dtype)
            ha = enc_a.encode_early(xa)
            hb = enc_b.encode_early(xb)
            oa = enc_a.encode_late(ha)
            ob = enc_b.encode_late(hb)

            embs_a.append(oa["embed"].float().cpu())
            embs_b.append(ob["embed"].float().cpu())
            labels.append(batch["label"].long())
            captions.extend(list(batch["caption"]))

            # Collect representative mid-layer tokens (CLS + 15 patches per sample, up to 256 samples)
            if len(mid_a_samples) < 16:
                ma = ha.mean(dim=1)[:, :16, :].float().cpu()  # (B, 16, 1024)
                mb = hb.mean(dim=1)[:, :16, :].float().cpu()  # (B, 16, 1024)
                mid_a_samples.append(ma)
                mid_b_samples.append(mb)

    ea = torch.cat(embs_a, dim=0)
    eb = torch.cat(embs_b, dim=0)
    ef_naive = F.normalize(0.5 * ea + 0.5 * eb, dim=-1)
    y = torch.cat(labels, dim=0)

    mid_a_cat = torch.cat(mid_a_samples, dim=0)
    mid_b_cat = torch.cat(mid_b_samples, dim=0)

    results: Dict[str, object] = {
        "dataset": cfg["dataset"],
        "split": args.split,
        "num_samples": len(ds),
        "modalities": [mod_a, mod_b],
        "corruption": {"a": args.corr_a, "sev_a": args.sev_a, "b": args.corr_b, "sev_b": args.sev_b},
        "mid_layer_spectral": run_spectral_diagnostics(mid_a_cat, mid_b_cat, k=16, q=64),
        "output_spectral": run_spectral_diagnostics(ea, eb, k=16, q=64),
        "modality_gap": compute_modality_gap(ea, eb),
        "emergent_retrieval": {
            f"{mod_a}_to_{mod_b}": compute_retrieval_metrics(ea @ eb.t()),
            f"{mod_b}_to_{mod_a}": compute_retrieval_metrics(eb @ ea.t()),
        },
    }

    if prompt_groups is not None and (cfg["dataset"] != "llvip" or args.llvip_mode == "cls"):
        class_protos = encode_class_prototypes(suite, prompt_groups, device=device).cpu()
        results["zero_shot_classification"] = {
            f"{mod_a}_to_text": compute_classification_metrics(ea, class_protos, y),
            f"{mod_b}_to_text": compute_classification_metrics(eb, class_protos, y),
            f"{mod_a}+{mod_b}_naive_to_text": compute_classification_metrics(ef_naive, class_protos, y),
        }
        # Also evaluate zero-shot language-anchored entropy weighting (training-free sanity check!)
        temp = 14.2857
        pa = F.softmax(temp * (ea @ class_protos.t()), dim=-1)
        pb = F.softmax(temp * (eb @ class_protos.t()), dim=-1)
        ha_ent = -(pa * pa.clamp(min=1e-8).log()).sum(dim=-1, keepdim=True)
        hb_ent = -(pb * pb.clamp(min=1e-8).log()).sum(dim=-1, keepdim=True)
        w = F.softmax(torch.cat([-2.0 * ha_ent, -2.0 * hb_ent], dim=-1), dim=-1)
        ef_ent = F.normalize(w[:, 0:1] * ea + w[:, 1:2] * eb, dim=-1)
        results["zero_shot_classification"][f"{mod_a}+{mod_b}_entropy_weighted_to_text"] = compute_classification_metrics(
            ef_ent, class_protos, y
        )

    if cfg["task_type"] == "retrieval":
        et = suite.encode_texts(captions, device=device).cpu()
        results["text_retrieval"] = {
            f"{mod_a}_to_text": compute_retrieval_metrics(ea @ et.t()),
            f"text_to_{mod_a}": compute_retrieval_metrics(et @ ea.t()),
            f"{mod_b}_to_text": compute_retrieval_metrics(eb @ et.t()),
            f"text_to_{mod_b}": compute_retrieval_metrics(et @ eb.t()),
            f"{mod_a}+{mod_b}_naive_to_text": compute_retrieval_metrics(ef_naive @ et.t()),
            f"text_to_{mod_a}+{mod_b}_naive": compute_retrieval_metrics(et @ ef_naive.t()),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
