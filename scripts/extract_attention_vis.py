#!/usr/bin/env python3
"""Extracts Round 1 vs Round 3 Cross-Modal Attention Refocusing maps for qualitative ICME figures.

Runs frozen LanguageBind + trained RecBind (`return_attn=True`) on real test pairs and saves
the top samples where Round 1 was uncertain/wrong and Round 3 corrected the prediction via
bidirectional latent thought re-entry into `layers[18:24]`.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from recbind.backbones.languagebind_pure import PureLanguageBindSuite
from recbind.data.ave_dataset import AVE_CLASSES, AVEDataset, build_ave_prompts, prepare_ave_dataset
from recbind.data.llvip_dataset import LLVIP_CLASSES, LLVIPDataset, build_llvip_prompts, prepare_llvip_dataset
from recbind.models.recbind import RecBindModel
from scripts.train_recbind import encode_class_prototypes


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="./recbind_cache")
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--top_k_cases", type=int, default=8)
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if device.type == "cpu":
        dtype = torch.float32

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mod_a, mod_b = cfg["modality_a"], cfg["modality_b"]
    suite = PureLanguageBindSuite(
        modalities=[mod_a, mod_b],
        repo_overrides={mod_a: cfg["hf_repo_a"], mod_b: cfg["hf_repo_b"]},
        split_layer=int(ckpt["split_layer"]),
        cache_dir=os.path.join(args.cache_dir, "hf_models"),
        dtype=dtype,
        device=device,
    )

    if cfg["dataset"] == "ave":
        ds = AVEDataset(prepare_ave_dataset(os.path.join(args.cache_dir, "datasets")), split="test", max_samples=args.max_samples)
        prompts = build_ave_prompts()
        class_names = AVE_CLASSES
    else:
        ds = LLVIPDataset(prepare_llvip_dataset(os.path.join(args.cache_dir, "datasets")), split="test", mode="cls", max_samples=args.max_samples)
        prompts = build_llvip_prompts()
        class_names = LLVIP_CLASSES

    class_protos = encode_class_prototypes(suite, prompts, device=device)
    model = RecBindModel(
        encoder_a=suite.encoders[mod_a],
        encoder_b=suite.encoders[mod_b],
        topology=ckpt["topology"],
        num_thoughts=int(ckpt["num_thoughts"]),
        max_rounds=max(int(ckpt["num_rounds"]), 4),
        use_inner_link=ckpt.get("use_inner_link", True),
        use_arbitrator=ckpt.get("use_arbitrator", True),
        use_thought_bridge=ckpt.get("use_thought_bridge", True),
        num_semantic_anchors=class_protos.shape[0],
    ).to(device)
    model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    model.eval()

    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
    cases: List[Dict[str, object]] = []

    for batch in loader:
        xa = batch["mod_a"].to(device=device, dtype=dtype)
        xb = batch["mod_b"].to(device=device, dtype=dtype)
        y = batch["label"].long()

        ha = suite.encoders[mod_a].encode_early(xa)
        hb = suite.encoders[mod_b].encode_early(xb)
        out = model.forward_joint(ha, hb, text_anchors=class_protos, num_rounds=int(ckpt["num_rounds"]), return_attn=True)

        ea1 = F.normalize(out["embeds_a"][0].float(), dim=-1)
        ea3 = F.normalize(out["embeds_a"][-1].float(), dim=-1)
        ef1 = F.normalize(out["embeds_fused"][0].float(), dim=-1)
        ef3 = F.normalize(out["embeds_fused"][-1].float(), dim=-1)
        protos = F.normalize(class_protos.float(), dim=-1)

        s_a1 = (ea1 @ protos.t()).cpu()
        s_a3 = (ea3 @ protos.t()).cpu()
        s_f1 = (ef1 @ protos.t()).cpu()
        s_f3 = (ef3 @ protos.t()).cpu()

        attn_a1 = out["attns_a"][0].float().cpu()  # (B, T, N-1)
        attn_a3 = out["attns_a"][-1].float().cpu()
        attn_b1 = out["attns_b"][0].float().cpu()
        attn_b3 = out["attns_b"][-1].float().cpu()

        for i in range(xa.shape[0]):
            yi = int(y[i].item())
            pa1, pa3 = int(s_a1[i].argmax().item()), int(s_a3[i].argmax().item())
            pf1, pf3 = int(s_f1[i].argmax().item()), int(s_f3[i].argmax().item())
            # Score by confidence gain on ground truth + flip from wrong -> right
            gain = float((s_a3[i, yi] - s_a1[i, yi]).item() + (s_f3[i, yi] - s_f1[i, yi]).item())
            flipped = (pa1 != yi and pa3 == yi) or (pf1 != yi and pf3 == yi)
            priority = (2.0 if flipped else 0.0) + gain
            cases.append(
                {
                    "priority": priority,
                    "sample_id": str(batch["sample_id"][i]),
                    "label_idx": yi,
                    "label_name": class_names[yi],
                    "pred_a_r1": class_names[pa1],
                    "pred_a_r3": class_names[pa3],
                    "pred_f_r1": class_names[pf1],
                    "pred_f_r3": class_names[pf3],
                    "gt_cos_a_r1": float(s_a1[i, yi].item()),
                    "gt_cos_a_r3": float(s_a3[i, yi].item()),
                    "gt_cos_f_r1": float(s_f1[i, yi].item()),
                    "gt_cos_f_r3": float(s_f3[i, yi].item()),
                    "attn_l1_shift_a": float((attn_a3[i] - attn_a1[i]).abs().mean().item()),
                    "attn_l1_shift_b": float((attn_b3[i] - attn_b1[i]).abs().mean().item()),
                    "mod_a": batch["mod_a"][i].cpu(),
                    "mod_b": batch["mod_b"][i].cpu(),
                    "attn_a_r1": attn_a1[i],
                    "attn_a_r3": attn_a3[i],
                    "attn_b_r1": attn_b1[i],
                    "attn_b_r3": attn_b3[i],
                }
            )

    cases.sort(key=lambda c: float(c["priority"]), reverse=True)
    top = cases[: args.top_k_cases]
    meta = [{k: v for k, v in c.items() if not torch.is_tensor(v)} for c in top]
    with open(os.path.join(args.output_dir, "top_cases_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    torch.save(top, os.path.join(args.output_dir, "top_cases_tensors.pt"))
    print(f"Saved top {len(top)} attention-refocusing cases to {args.output_dir}")
    print(json.dumps(meta[:4], indent=2))


if __name__ == "__main__":
    main()
