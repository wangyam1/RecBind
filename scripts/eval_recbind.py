#!/usr/bin/env python3
"""Comprehensive Evaluation, Adaptive Halting Pareto, & Authentic Raw-Input Corruption Stress Tests."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from recbind.backbones.factory import load_backbone_suite
from recbind.data.ave_dataset import AVEDataset, build_ave_prompts, prepare_ave_dataset
from recbind.data.llvip_dataset import LLVIPDataset, build_llvip_prompts, prepare_llvip_dataset
from recbind.data.msrvtt_dataset import MSRVTTDataset, prepare_msrvtt_dataset
from recbind.models.recbind import NON_RECURSIVE_TOPOLOGIES, RecBindModel
from scripts.train_recbind import encode_class_prototypes, evaluate_recbind


def build_test_ds(cfg: dict, cache_dir: str, llvip_mode: str, max_samples: Optional[int],
                  corr_a: Optional[str], sev_a: float, corr_b: Optional[str], sev_b: float):
    ds_name = cfg["dataset"]
    ds_root = os.path.join(cache_dir, "datasets")
    if ds_name == "ave":
        root = prepare_ave_dataset(ds_root)
        return AVEDataset(
            root, split="test", num_frames=int(cfg.get("num_frames", 8)), max_samples=max_samples,
            video_corruption=corr_a, video_severity=sev_a, audio_corruption=corr_b, audio_severity=sev_b,
            audio_mode=str(cfg.get("audio_mode", "languagebind")),
        ), build_ave_prompts()
    if ds_name == "llvip":
        root = prepare_llvip_dataset(ds_root)
        return LLVIPDataset(
            root, split="test", mode=llvip_mode, max_samples=max_samples,
            rgb_corruption=corr_a, rgb_severity=sev_a, thermal_corruption=corr_b, thermal_severity=sev_b,
            thermal_mode=str(cfg.get("thermal_mode", "rgb_clip")),
        ), (build_llvip_prompts() if llvip_mode == "cls" else None)
    if ds_name == "msrvtt":
        root = prepare_msrvtt_dataset(ds_root, download_train=False)
        return MSRVTTDataset(
            root, split="test", num_frames=int(cfg.get("num_frames", 8)), max_samples=max_samples,
            video_corruption=corr_a, video_severity=sev_a, audio_corruption=corr_b, audio_severity=sev_b,
        ), None
    raise ValueError(f"Unknown dataset: {ds_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None, help="Path to recbind_best.pt (omit for zero_shot)")
    parser.add_argument("--cache_dir", type=str, default="./recbind_cache")
    parser.add_argument("--llvip_mode", type=str, default="cls", choices=["cls", "retrieval"])
    parser.add_argument("--thermal_mode", type=str, default=None, choices=["rgb_clip", "gray_raw", "gray_clip"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--halt_sweep", action="store_true")
    parser.add_argument("--stress_suite", action="store_true")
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

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt else None
    if ckpt is not None and ckpt.get("thermal_mode") and args.thermal_mode is None:
        cfg["thermal_mode"] = ckpt["thermal_mode"]
    topology = ckpt["topology"] if ckpt else "zero_shot"
    split_layer = ckpt.get("split_layer_a", ckpt["split_layer"]) if ckpt else int(cfg.get("split_layer", 18))
    split_layer_b = ckpt.get("split_layer_b") if ckpt else None
    num_rounds = ckpt["num_rounds"] if ckpt else 1
    num_thoughts = ckpt["num_thoughts"] if ckpt else int(cfg.get("num_thoughts", 4))
    task_type = "retrieval" if (cfg["dataset"] == "llvip" and args.llvip_mode == "retrieval") else cfg["task_type"]

    mod_a, mod_b = cfg["modality_a"], cfg["modality_b"]
    suite = load_backbone_suite(
        cfg=cfg,
        cache_dir=args.cache_dir,
        dtype=dtype,
        device=device,
        split_layer_override=(split_layer if ckpt else None),
        split_layer_b_override=split_layer_b,
    )

    clean_ds, prompt_groups = build_test_ds(cfg, args.cache_dir, args.llvip_mode, args.max_samples, None, 0.0, None, 0.0)
    clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    class_protos = encode_class_prototypes(suite, prompt_groups, device=device) if (prompt_groups and task_type == "classification") else None
    # Strictly leak-free anchor policy:
    # - Classification (LLVIP cls, AVE): fixed class-name text prototypes (`class_protos`).
    # - Open retrieval (MSR-VTT, LLVIP retrieval): `text_anchors=None` so the arbitrator strictly uses
    #   its saved training-derived `default_anchors` buffer (NEVER reads captions from test `clean_ds`!).
    text_anchors = class_protos if task_type == "classification" else None

    if ckpt is not None and ckpt.get("num_semantic_anchors") is not None:
        num_sem_anchors = int(ckpt["num_semantic_anchors"])
    elif ckpt is not None and "arbitrator.default_anchors" in ckpt["trainable_state_dict"]:
        num_sem_anchors = int(ckpt["trainable_state_dict"]["arbitrator.default_anchors"].shape[0])
    elif class_protos is not None:
        num_sem_anchors = int(class_protos.shape[0])
    else:
        num_sem_anchors = 64

    model = RecBindModel(
        encoder_a=suite.encoders[mod_a],
        encoder_b=suite.encoders[mod_b],
        topology=topology,
        num_thoughts=num_thoughts,
        bottleneck_ratio=float(ckpt.get("bottleneck_ratio", cfg.get("bottleneck_ratio", 0.5))) if ckpt else float(cfg.get("bottleneck_ratio", 0.5)),
        max_rounds=max(num_rounds, 4),
        use_inner_link=ckpt.get("use_inner_link", True) if ckpt else True,
        use_arbitrator=ckpt.get("use_arbitrator", True) if ckpt else True,
        use_thought_bridge=ckpt.get("use_thought_bridge", True) if ckpt else True,
        num_semantic_anchors=num_sem_anchors,
        late_fusion_hidden_dim=ckpt.get("late_fusion_hidden_dim") if ckpt else None,
        lora_rank=ckpt.get("lora_rank") if ckpt else None,
    ).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    if model.arbitrator is not None and class_protos is not None and not bool(model.arbitrator.anchors_initialized.item()):
        model.arbitrator.set_semantic_anchors(class_protos)

    print(f"[Eval] Running clean evaluation ({topology}, R={num_rounds})...", flush=True)
    out: Dict[str, object] = {
        "dataset": cfg["dataset"],
        "topology": topology,
        "num_rounds": num_rounds,
        "params": model.parameter_summary(),
        "clean": evaluate_recbind(model, suite, clean_loader, task_type, class_protos, text_anchors, num_rounds, device, dtype),
    }

    if args.halt_sweep and topology not in NON_RECURSIVE_TOPOLOGIES:
        # Cache mid features in memory once across all 7 halt thresholds (7x faster!)
        print("[Eval] Caching mid-layer features for adaptive halting Pareto sweep...", flush=True)
        cached_batches = []
        with torch.no_grad():
            for batch in clean_loader:
                ha = suite.encoders[mod_a].encode_early(batch["mod_a"].to(device=device, dtype=dtype)).cpu()
                hb = suite.encoders[mod_b].encode_early(batch["mod_b"].to(device=device, dtype=dtype)).cpu()
                cached_batches.append({
                    "h_mid_a": ha,
                    "h_mid_b": hb,
                    "label": batch["label"],
                    "caption": batch["caption"],
                    "sample_id": batch["sample_id"],
                })
        pareto = {}
        for tau in (0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 1.01):
            print(f"  [Halt sweep] tau={tau:.2f}...", flush=True)
            pareto[f"tau={tau:.2f}"] = evaluate_recbind(
                model, suite, cached_batches, task_type, class_protos, text_anchors, num_rounds, device, dtype, halt_threshold=tau
            )
        out["adaptive_halting_pareto"] = pareto

    if args.stress_suite:
        stress = {}
        if cfg["dataset"] in ("ave", "msrvtt"):
            scenarios = [
                ("vid_darken_0.8", "darken", 0.8, None, 0.0),
                ("vid_occlude_0.75", "occlude", 0.75, None, 0.0),
                ("vid_missing", "zero", 1.0, None, 0.0),
                ("aud_noise_0.8", None, 0.0, "noise", 0.8),
                ("aud_missing", None, 0.0, "silence", 1.0),
            ]
        else:
            scenarios = [
                ("rgb_darken_0.9", "darken", 0.9, None, 0.0),
                ("rgb_noise_0.8", "noise", 0.8, None, 0.0),
                ("rgb_missing", "zero", 1.0, None, 0.0),
                ("ir_blur_0.8", None, 0.0, "blur", 0.8),
                ("ir_noise_0.8", None, 0.0, "noise", 0.8),
                ("ir_missing", None, 0.0, "zero", 1.0),
            ]
        for sname, ca, sa, cb, sb in scenarios:
            print(f"  [Stress] {sname}...", flush=True)
            sds, _ = build_test_ds(cfg, args.cache_dir, args.llvip_mode, args.max_samples, ca, sa, cb, sb)
            sloader = DataLoader(sds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            stress[sname] = evaluate_recbind(model, suite, sloader, task_type, class_protos, text_anchors, num_rounds, device, dtype)
        out["stress_suite"] = stress

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
