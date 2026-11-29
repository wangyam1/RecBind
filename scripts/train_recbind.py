#!/usr/bin/env python3
"""Unified Stage-1 + Stage-2 Trainer for RecBind over 100% Frozen LanguageBind.

Supports:
- Fast on-disk raw-tensor precaching (`--precache_dir`) so video/audio decoding happens ONCE.
- Stage-1 Self-Supervised Inner-Outer Manifold Alignment (ZERO labels) with PCA/Grassmann logging.
- Stage-2 Recursive Tri-Modal Geometric & Monotonic Margin Contrastive Learning (`Rec-TriGeoNCE` + `Rec-MarginNCE`
  + `CorruptionConsistency` + `ThoughtBridge`) across ALL 7 controlled communication topologies!
- Strict leak-free evaluation of BOTH Joint (`A+B -> T`) AND Independent Single-Modal / Emergent (`A <-> B`, `A -> T`, `B -> T`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml

from recbind.backbones.factory import load_backbone_suite
from recbind.backbones.languagebind_pure import PureLanguageBindSuite
from recbind.data.ave_dataset import AVEDataset, build_ave_prompts, prepare_ave_dataset
from recbind.data.llvip_dataset import LLVIPDataset, build_llvip_prompts, prepare_llvip_dataset
from recbind.data.msrvtt_dataset import MSRVTTDataset, prepare_msrvtt_dataset
from recbind.models.losses import RecBindCompositeLoss, Stage1ManifoldAlignmentLoss
from recbind.models.recbind import NON_RECURSIVE_TOPOLOGIES, RecBindModel, VALID_TOPOLOGIES
from recbind.utils.metrics import compute_classification_metrics, compute_modality_gap, compute_retrieval_metrics
from recbind.utils.spectral import compute_effective_rank, compute_grassmann_overlap


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def encode_class_prototypes(suite: PureLanguageBindSuite, prompt_groups: List[List[str]], device: torch.device) -> torch.Tensor:
    protos = []
    for prompts in prompt_groups:
        embs = suite.encode_texts(prompts, device=device)
        protos.append(F.normalize(embs.mean(dim=0, keepdim=True), dim=-1))
    return torch.cat(protos, dim=0)


class PrecachedTensorDataset(Dataset):
    """Caches decoded `(mod_a, mod_b)` fp16 tensors on disk once so epochs run at full GPU throughput."""

    def __init__(self, base_ds: Dataset, cache_path: str, batch_workers: int = 4):
        self.cache_path = cache_path
        if os.path.isfile(cache_path):
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            loader = DataLoader(base_ds, batch_size=16, shuffle=False, num_workers=batch_workers)
            all_a, all_b, all_y, all_caps, all_ids = [], [], [], [], []
            for batch in tqdm(loader, desc=f"Precaching {os.path.basename(cache_path)}"):
                all_a.append(batch["mod_a"].to(torch.float16))
                all_b.append(batch["mod_b"].to(torch.float16))
                all_y.append(batch["label"].long())
                all_caps.extend(list(batch["caption"]))
                all_ids.extend(list(batch["sample_id"]))
            blob = {
                "mod_a": torch.cat(all_a, dim=0),
                "mod_b": torch.cat(all_b, dim=0),
                "label": torch.cat(all_y, dim=0),
                "caption": all_caps,
                "sample_id": all_ids,
            }
            tmp = cache_path + ".tmp"
            torch.save(blob, tmp)
            os.replace(tmp, cache_path)

        self.mod_a = blob["mod_a"]
        self.mod_b = blob["mod_b"]
        self.labels = blob["label"]
        self.captions = blob["caption"]
        self.sample_ids = blob["sample_id"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "mod_a": self.mod_a[idx],
            "mod_b": self.mod_b[idx],
            "label": int(self.labels[idx].item()),
            "caption": self.captions[idx],
            "sample_id": self.sample_ids[idx],
        }


class MidFeatureCacheDataset(Dataset):
    """Caches frozen early-trunk `layers[0:split_layer]` outputs (`H_mid_a`, `H_mid_b`) once in fp16.

    Skips 75% of both frozen ViT-L/14 backbones across all epochs & ablation topologies (5-10x speedup!).
    """

    def __init__(
        self,
        base_ds: Dataset,
        enc_a: nn.Module,
        enc_b: nn.Module,
        cache_path: str,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int = 24,
        num_workers: int = 0,
    ):
        self.cache_path = cache_path
        if os.path.isfile(cache_path):
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            loader = DataLoader(base_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            all_ha, all_hb, all_y, all_caps, all_ids = [], [], [], [], []
            with torch.no_grad():
                for batch in tqdm(loader, desc=f"Mid-caching {os.path.basename(cache_path)}"):
                    xa = batch["mod_a"].to(device=device, dtype=dtype)
                    xb = batch["mod_b"].to(device=device, dtype=dtype)
                    all_ha.append(enc_a.encode_early(xa).to(torch.float16).cpu())
                    all_hb.append(enc_b.encode_early(xb).to(torch.float16).cpu())
                    all_y.append(batch["label"].long())
                    all_caps.extend(list(batch["caption"]))
                    all_ids.extend(list(batch["sample_id"]))
            blob = {
                "h_mid_a": torch.cat(all_ha, dim=0),
                "h_mid_b": torch.cat(all_hb, dim=0),
                "label": torch.cat(all_y, dim=0),
                "caption": all_caps,
                "sample_id": all_ids,
            }
            tmp = cache_path + ".tmp"
            torch.save(blob, tmp)
            os.replace(tmp, cache_path)

        self.h_mid_a = blob["h_mid_a"]
        self.h_mid_b = blob["h_mid_b"]
        self.labels = blob["label"]
        self.captions = blob["caption"]
        self.sample_ids = blob["sample_id"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "h_mid_a": self.h_mid_a[idx],
            "h_mid_b": self.h_mid_b[idx],
            "label": int(self.labels[idx].item()),
            "caption": self.captions[idx],
            "sample_id": self.sample_ids[idx],
        }


def _extract_mid_pair(
    batch: Dict[str, object],
    enc_a: nn.Module,
    enc_b: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if "h_mid_a" in batch:
        return (
            batch["h_mid_a"].to(device=device, dtype=dtype, non_blocking=True),  # type: ignore[union-attr]
            batch["h_mid_b"].to(device=device, dtype=dtype, non_blocking=True),  # type: ignore[union-attr]
        )
    xa = batch["mod_a"].to(device=device, dtype=dtype, non_blocking=True)  # type: ignore[union-attr]
    xb = batch["mod_b"].to(device=device, dtype=dtype, non_blocking=True)  # type: ignore[union-attr]
    return enc_a.encode_early(xa), enc_b.encode_early(xb)


def corrupt_mid_features(
    h_mid_a: torch.Tensor,
    h_mid_b: torch.Tensor,
    drop_prob: float = 0.5,
    noise_std: float = 0.65,
    token_mask_ratio: float = 0.55,
    return_mask: bool = False,
):
    """Stochastic training-only modality corruption on mid-layer hidden states.

    For each sample in batch, corrupts EXACTLY ONE modality (50% A, 50% B):
    - 30% blank/constant-input simulation (spatially collapsed mean tokens + 0.02 * randn),
      faithfully mirroring raw blank/missing image or silent audio tokens after `encode_early`!
    - 30% full zero drop.
    - 40% heavy patch token masking + Gaussian noise.
    """
    bsz = h_mid_a.shape[0]
    ha_c = h_mid_a.clone()
    hb_c = h_mid_b.clone()

    choose_a = torch.rand(bsz, device=h_mid_a.device) < drop_prob
    for side_mask, tensor in ((choose_a, ha_c), (~choose_a, hb_c)):
        if not side_mask.any():
            continue
        sub = tensor[side_mask]  # (Bs, T, N, D)
        n_sub = sub.shape[0]
        u = torch.rand(n_sub, 1, 1, 1, device=sub.device)
        blank_mask = u < 0.30
        zero_mask = (u >= 0.30) & (u < 0.60)

        keep_tok = (torch.rand(sub.shape[0], sub.shape[1], sub.shape[2], 1, device=sub.device) > token_mask_ratio).to(sub.dtype)
        std_scale = sub.float().std(dim=-1, keepdim=True).clamp(min=0.1).to(sub.dtype)
        noisy = sub * keep_tok + torch.randn_like(sub) * (noise_std * std_scale)
        blank = sub.mean(dim=(1, 2), keepdim=True).expand_as(sub) + (0.02 * torch.randn_like(sub))
        zeros = torch.zeros_like(sub)
        tensor[side_mask] = torch.where(blank_mask, blank, torch.where(zero_mask, zeros, noisy))

    if return_mask:
        return ha_c, hb_c, choose_a
    return ha_c, hb_c


@torch.no_grad()
def evaluate_recbind(
    model: RecBindModel,
    suite: PureLanguageBindSuite,
    loader: DataLoader,
    task_type: str,
    class_protos: Optional[torch.Tensor],
    text_anchors: Optional[torch.Tensor],
    num_rounds: int,
    device: torch.device,
    dtype: torch.dtype,
    halt_threshold: Optional[float] = None,
) -> Dict[str, object]:
    model.eval()
    mod_a, mod_b = suite.modalities[0], suite.modalities[1]
    enc_a, enc_b = model.encoder_a, model.encoder_b

    # Collect per-round joint embeddings AND strictly independent single-modal embeddings!
    joint_a_r: List[List[torch.Tensor]] = [[] for _ in range(num_rounds)]
    joint_b_r: List[List[torch.Tensor]] = [[] for _ in range(num_rounds)]
    joint_f_r: List[List[torch.Tensor]] = [[] for _ in range(num_rounds)]
    single_a_r: List[List[torch.Tensor]] = [[] for _ in range(num_rounds)]
    single_b_r: List[List[torch.Tensor]] = [[] for _ in range(num_rounds)]
    labels_all: List[torch.Tensor] = []
    captions_all: List[str] = []
    rounds_exec_all: List[torch.Tensor] = []

    t0 = time.perf_counter()
    n_total = 0

    for batch in loader:
        ha, hb = _extract_mid_pair(batch, enc_a, enc_b, device, dtype)
        n_total += ha.shape[0]

        out_j = model.forward_joint(ha, hb, text_anchors=text_anchors, num_rounds=num_rounds, halt_threshold=halt_threshold)
        out_sa = model.forward_single("a", ha, num_rounds=num_rounds, r1_cache=out_j.get("r1_a"))  # type: ignore[arg-type]
        out_sb = model.forward_single("b", hb, num_rounds=num_rounds, r1_cache=out_j.get("r1_b"))  # type: ignore[arg-type]

        for r in range(num_rounds):
            ja = out_j["embeds_a"][min(r, len(out_j["embeds_a"]) - 1)].float().cpu()
            jb = out_j["embeds_b"][min(r, len(out_j["embeds_b"]) - 1)].float().cpu()
            jf = out_j["embeds_fused"][min(r, len(out_j["embeds_fused"]) - 1)].float().cpu()
            sa = out_sa["embeds"][min(r, len(out_sa["embeds"]) - 1)].float().cpu()
            sb = out_sb["embeds"][min(r, len(out_sb["embeds"]) - 1)].float().cpu()
            joint_a_r[r].append(ja)
            joint_b_r[r].append(jb)
            joint_f_r[r].append(jf)
            single_a_r[r].append(sa)
            single_b_r[r].append(sb)

        labels_all.append(batch["label"].long())
        captions_all.extend(list(batch["caption"]))
        rounds_exec_all.append(out_j["rounds_executed"].float().cpu())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(n_total, 1)
    y = torch.cat(labels_all, dim=0)
    avg_rounds = float(torch.cat(rounds_exec_all, dim=0).mean().item())

    text_embs_cpu: Optional[torch.Tensor] = None
    if task_type == "retrieval":
        text_embs_cpu = suite.encode_texts(captions_all, device=device).cpu()

    protos_cpu = class_protos.cpu() if class_protos is not None else None
    per_round: Dict[str, object] = {}

    for r in range(num_rounds):
        ea_j = torch.cat(joint_a_r[r], dim=0)
        eb_j = torch.cat(joint_b_r[r], dim=0)
        ef_j = torch.cat(joint_f_r[r], dim=0)
        ea_s = torch.cat(single_a_r[r], dim=0)
        eb_s = torch.cat(single_b_r[r], dim=0)

        # STRICTLY INDEPENDENT emergent retrieval (`ea_s @ eb_s.T` — zero cross-sample / partner leakage!)
        rm: Dict[str, object] = {
            "emergent_independent": {
                f"{mod_a}_to_{mod_b}": compute_retrieval_metrics(ea_s @ eb_s.t()),
                f"{mod_b}_to_{mod_a}": compute_retrieval_metrics(eb_s @ ea_s.t()),
            },
            "modality_gap_independent": compute_modality_gap(ea_s, eb_s),
            "modality_gap_joint": compute_modality_gap(ea_j, eb_j),
        }

        if task_type == "classification" and protos_cpu is not None:
            rm["classification"] = {
                f"{mod_a}_single": compute_classification_metrics(ea_s, protos_cpu, y),
                f"{mod_b}_single": compute_classification_metrics(eb_s, protos_cpu, y),
                f"{mod_a}_joint": compute_classification_metrics(ea_j, protos_cpu, y),
                f"{mod_b}_joint": compute_classification_metrics(eb_j, protos_cpu, y),
                f"{mod_a}+{mod_b}_fused": compute_classification_metrics(ef_j, protos_cpu, y),
            }
        elif task_type == "retrieval" and text_embs_cpu is not None:
            rm["text_retrieval"] = {
                f"{mod_a}_single_to_text": compute_retrieval_metrics(ea_s @ text_embs_cpu.t()),
                f"text_to_{mod_a}_single": compute_retrieval_metrics(text_embs_cpu @ ea_s.t()),
                f"{mod_b}_single_to_text": compute_retrieval_metrics(eb_s @ text_embs_cpu.t()),
                f"{mod_a}_joint_to_text": compute_retrieval_metrics(ea_j @ text_embs_cpu.t()),
                f"{mod_b}_joint_to_text": compute_retrieval_metrics(eb_j @ text_embs_cpu.t()),
                f"{mod_a}+{mod_b}_fused_to_text": compute_retrieval_metrics(ef_j @ text_embs_cpu.t()),
                f"text_to_{mod_a}+{mod_b}_fused": compute_retrieval_metrics(text_embs_cpu @ ef_j.t()),
            }

        per_round[f"R={r+1}"] = rm

    return {
        "per_round": per_round,
        "avg_rounds_executed": avg_rounds,
        "ms_per_sample": elapsed_ms,
        "num_samples": n_total,
    }


def _primary_score(eval_res: Dict[str, object], task_type: str, mod_a: str, mod_b: str, num_rounds: int, pure_cross_modal: bool = False) -> float:
    rkey = f"R={num_rounds}"
    rm = eval_res["per_round"][rkey]  # type: ignore[index]
    em = rm["emergent_independent"]
    em_avg = 0.5 * (em[f"{mod_a}_to_{mod_b}"]["R@1"] + em[f"{mod_b}_to_{mod_a}"]["R@1"])
    if pure_cross_modal:
        return em_avg
    if task_type == "classification":
        cls_f = rm["classification"][f"{mod_a}+{mod_b}_fused"]["Top1"]
        return 0.65 * cls_f + 0.35 * em_avg
    tr = rm["text_retrieval"]
    ret_f = 0.5 * (tr[f"{mod_a}+{mod_b}_fused_to_text"]["R@1"] + tr[f"text_to_{mod_a}+{mod_b}_fused"]["R@1"])
    return 0.85 * ret_f + 0.15 * em_avg


def build_datasets(cfg: dict, cache_dir: str, llvip_mode: str, max_train: Optional[int], max_val: Optional[int], max_test: Optional[int], precache_dir: Optional[str], workers: int):
    ds_name = cfg["dataset"]
    ds_root = os.path.join(cache_dir, "datasets")
    if ds_name == "ave":
        root = prepare_ave_dataset(ds_root)
        nf = int(cfg.get("num_frames", 8))
        amode = str(cfg.get("audio_mode", "languagebind"))
        tr = AVEDataset(root, split="train", num_frames=nf, max_samples=max_train, deterministic_audio=True, audio_mode=amode)
        va = AVEDataset(root, split="val", num_frames=nf, max_samples=max_val, deterministic_audio=True, audio_mode=amode)
        te = AVEDataset(root, split="test", num_frames=nf, max_samples=max_test, deterministic_audio=True, audio_mode=amode)
        prompts = build_ave_prompts()
    elif ds_name == "llvip":
        root = prepare_llvip_dataset(ds_root)
        tmode = str(cfg.get("thermal_mode", "rgb_clip"))
        tr = LLVIPDataset(root, split="train", mode=llvip_mode, max_samples=max_train, thermal_mode=tmode)
        va = LLVIPDataset(root, split="val", mode=llvip_mode, max_samples=max_val, thermal_mode=tmode)
        te = LLVIPDataset(root, split="test", mode=llvip_mode, max_samples=max_test, thermal_mode=tmode)
        prompts = build_llvip_prompts() if llvip_mode == "cls" else None
    elif ds_name == "msrvtt":
        root = prepare_msrvtt_dataset(ds_root, download_train=True)
        nf = int(cfg.get("num_frames", 8))
        tr = MSRVTTDataset(root, split="train", num_frames=nf, max_samples=max_train, deterministic_audio=True)
        va = MSRVTTDataset(root, split="val", num_frames=nf, max_samples=max_val, deterministic_audio=True)
        te = MSRVTTDataset(root, split="test", num_frames=nf, max_samples=max_test, deterministic_audio=True)
        prompts = None
    else:
        raise ValueError(f"Unsupported dataset: {ds_name}")

    if precache_dir:
        bb_pref = "" if str(cfg.get("backbone", "languagebind")).lower() == "languagebind" else f"{cfg['backbone']}_"
        tag = f"{bb_pref}{ds_name}_{llvip_mode}" if ds_name == "llvip" else f"{bb_pref}{ds_name}"
        tr_tag = "train85" if ds_name == "llvip" else "train"
        va_tag = "val15" if ds_name == "llvip" else "val"
        tr = PrecachedTensorDataset(tr, os.path.join(precache_dir, f"{tag}_{tr_tag}_{len(tr)}.pt"), batch_workers=workers)
        va = PrecachedTensorDataset(va, os.path.join(precache_dir, f"{tag}_{va_tag}_{len(va)}.pt"), batch_workers=workers)
        te = PrecachedTensorDataset(te, os.path.join(precache_dir, f"{tag}_test_{len(te)}.pt"), batch_workers=workers)

    return tr, va, te, prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="./recbind_cache")
    parser.add_argument("--precache_dir", type=str, default=None)
    parser.add_argument("--mid_cache_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--topology", type=str, default="bidir", choices=list(VALID_TOPOLOGIES))
    parser.add_argument("--llvip_mode", type=str, default="cls", choices=["cls", "retrieval"])
    parser.add_argument("--thermal_mode", type=str, default=None, choices=["rgb_clip", "gray_raw", "gray_clip"])
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--split_layer", type=int, default=None)
    parser.add_argument("--num_thoughts", type=int, default=None)
    parser.add_argument("--stage1_epochs", type=int, default=None)
    parser.add_argument("--stage2_epochs", type=int, default=None)
    parser.add_argument("--skip_stage1", action="store_true")
    parser.add_argument("--no_inner_link", action="store_true")
    parser.add_argument("--no_arbitrator", action="store_true")
    parser.add_argument("--no_thought_bridge", action="store_true")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr_stage1", type=float, default=None)
    parser.add_argument("--lr_stage2", type=float, default=None)
    parser.add_argument("--w_cross", type=float, default=None)
    parser.add_argument("--w_lang", type=float, default=None)
    parser.add_argument("--w_tri_geo", type=float, default=None)
    parser.add_argument("--w_mono", type=float, default=None)
    parser.add_argument("--w_corr", type=float, default=None)
    parser.add_argument("--w_bridge", type=float, default=None)
    parser.add_argument("--w_anchor", type=float, default=None)
    parser.add_argument("--corrupt_prob", type=float, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--grad_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.thermal_mode is not None:
        cfg["thermal_mode"] = args.thermal_mode

    tcfg = cfg["train"]
    task_type = "retrieval" if (cfg["dataset"] == "llvip" and args.llvip_mode == "retrieval") else cfg["task_type"]
    num_rounds = args.num_rounds or int(cfg.get("max_rounds", 3))
    split_layer = args.split_layer or int(cfg.get("split_layer", 18))
    num_thoughts = args.num_thoughts or int(cfg.get("num_thoughts", 4))
    stage1_epochs = 0 if args.skip_stage1 else (args.stage1_epochs if args.stage1_epochs is not None else int(tcfg.get("stage1_epochs", 3)))
    stage2_epochs = args.stage2_epochs if args.stage2_epochs is not None else int(tcfg.get("stage2_epochs", 8))
    batch_size = args.batch_size or int(tcfg.get("batch_size", 24))
    lr_s1 = args.lr_stage1 or float(tcfg.get("lr_stage1", 5e-4))
    lr_s2 = args.lr_stage2 or float(tcfg.get("lr_stage2", 3e-4))
    corrupt_prob = args.corrupt_prob if args.corrupt_prob is not None else float(tcfg.get("corrupt_prob", 0.45))

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if device.type == "cpu":
        dtype = torch.float32
    amp_enabled = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    mod_a, mod_b = cfg["modality_a"], cfg["modality_b"]
    suite = load_backbone_suite(
        cfg=cfg,
        cache_dir=args.cache_dir,
        dtype=dtype,
        device=device,
        split_layer_override=args.split_layer,
    )
    enc_a = suite.encoders[mod_a]
    enc_b = suite.encoders[mod_b]
    enc_a.gradient_checkpointing = args.grad_ckpt
    enc_b.gradient_checkpointing = args.grad_ckpt

    tr_ds, va_ds, te_ds, prompt_groups = build_datasets(
        cfg, args.cache_dir, args.llvip_mode,
        args.max_train_samples, args.max_val_samples, args.max_test_samples,
        args.precache_dir, args.num_workers,
    )
    if args.mid_cache_dir:
        bb_pref = "" if str(cfg.get("backbone", "languagebind")).lower() == "languagebind" else f"{cfg['backbone']}_"
        tm_tag = f"_{cfg['thermal_mode']}" if (cfg["dataset"] == "llvip" and cfg.get("thermal_mode", "rgb_clip") != "rgb_clip") else ""
        sl_tag = f"L{enc_a.split_layer}_{enc_b.split_layer}" if enc_a.split_layer != enc_b.split_layer else f"L{split_layer}"
        tag = f"{bb_pref}{cfg['dataset']}_{args.llvip_mode}{tm_tag}_{sl_tag}" if cfg["dataset"] == "llvip" else f"{bb_pref}{cfg['dataset']}_{sl_tag}"
        tr_tag = "train85" if cfg["dataset"] == "llvip" else "train"
        va_tag = "val15" if cfg["dataset"] == "llvip" else "val"
        pre_w = 0 if args.precache_dir else args.num_workers
        tr_ds = MidFeatureCacheDataset(tr_ds, enc_a, enc_b, os.path.join(args.mid_cache_dir, f"{tag}_{tr_tag}_{len(tr_ds)}.pt"), device, dtype, batch_size=batch_size, num_workers=pre_w)
        va_ds = MidFeatureCacheDataset(va_ds, enc_a, enc_b, os.path.join(args.mid_cache_dir, f"{tag}_{va_tag}_{len(va_ds)}.pt"), device, dtype, batch_size=batch_size, num_workers=pre_w)
        te_ds = MidFeatureCacheDataset(te_ds, enc_a, enc_b, os.path.join(args.mid_cache_dir, f"{tag}_test_{len(te_ds)}.pt"), device, dtype, batch_size=batch_size, num_workers=pre_w)

    print(f"[Data] {cfg['dataset']} ({task_type}): train={len(tr_ds)}, val={len(va_ds)}, test={len(te_ds)} | mid_cached={bool(args.mid_cache_dir)}")

    dl_workers = 0 if (args.precache_dir or args.mid_cache_dir) else args.num_workers
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=dl_workers, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=(device.type == "cuda"))

    class_protos: Optional[torch.Tensor] = None
    init_anchors: torch.Tensor
    runtime_text_anchors: Optional[torch.Tensor] = None
    if prompt_groups is not None and task_type == "classification":
        class_protos = encode_class_prototypes(suite, prompt_groups, device=device)
        init_anchors = class_protos
        runtime_text_anchors = class_protos
    else:
        # Build frozen semantic probe anchor bank strictly from TRAINING captions only,
        # save inside `model.arbitrator.default_anchors`, and pass `text_anchors=None` everywhere!
        sample_caps = [str(tr_ds[int(i)]["caption"]) for i in np.linspace(0, len(tr_ds) - 1, min(64, len(tr_ds)), dtype=int)]
        init_anchors = suite.encode_texts(sample_caps, device=device)
        runtime_text_anchors = None

    model = RecBindModel(
        encoder_a=enc_a,
        encoder_b=enc_b,
        topology=args.topology,
        num_thoughts=num_thoughts,
        bottleneck_ratio=float(cfg.get("bottleneck_ratio", 0.5)),
        max_rounds=max(num_rounds, 4),
        use_inner_link=not args.no_inner_link,
        use_arbitrator=not args.no_arbitrator,
        use_thought_bridge=not args.no_thought_bridge,
        num_semantic_anchors=init_anchors.shape[0],
    ).to(device)

    if model.arbitrator is not None:
        model.arbitrator.set_semantic_anchors(init_anchors)

    ps = model.parameter_summary()
    print(f"[Model] topology={args.topology}, split={split_layer}, R={num_rounds}, K={num_thoughts} | "
          f"frozen={ps['frozen_M']:.1f}M, trainable={ps['trainable_M']:.2f}M ({ps['trainable_pct']:.2f}%)")

    history: Dict[str, object] = {
        "config": cfg,
        "args": vars(args),
        "params": ps,
        "stage1": [],
        "stage2": [],
    }

    if args.topology == "zero_shot":
        test_res = evaluate_recbind(model, suite, te_loader, task_type, class_protos, runtime_text_anchors, 1, device, dtype)
        history["best_test"] = test_res
        with open(os.path.join(args.save_dir, "train_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(json.dumps(test_res, indent=2))
        return

    # ------------------------------------------------------------------
    # Stage 1: Self-Supervised Inner-Outer Manifold Alignment Warm-Start
    # ------------------------------------------------------------------
    if stage1_epochs > 0 and args.topology not in NON_RECURSIVE_TOPOLOGIES:
        s1_loss_fn = Stage1ManifoldAlignmentLoss()
        s1_opt = torch.optim.AdamW(model.stage1_parameters(), lr=lr_s1, weight_decay=0.01)
        s1_sched = torch.optim.lr_scheduler.CosineAnnealingLR(s1_opt, T_max=max(stage1_epochs * len(tr_loader), 1))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and dtype == torch.float16))

        for ep in range(1, stage1_epochs + 1):
            model.train()
            ep_losses = []
            for batch in tqdm(tr_loader, desc=f"[Stage 1] Ep {ep}/{stage1_epochs}", leave=False):
                ha, hb = _extract_mid_pair(batch, enc_a, enc_b, device, dtype)
                s1_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=dtype):
                    out_s1 = model.forward_stage1(ha, hb)
                    losses = s1_loss_fn(out_s1)
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(s1_opt)
                torch.nn.utils.clip_grad_norm_(model.stage1_parameters(), 1.0)
                old_s1 = scaler.get_scale()
                scaler.step(s1_opt)
                scaler.update()
                if scaler.get_scale() >= old_s1:
                    s1_sched.step()
                ep_losses.append(float(losses["loss"].item()))

            # Quick Stage-1 Grassmann & Effective Rank check on 1 validation batch
            model.eval()
            with torch.no_grad():
                vb = next(iter(va_loader))
                vha, vhb = _extract_mid_pair(vb, enc_a, enc_b, device, dtype)
                vs1 = model.forward_stage1(vha, vhb)
                om_raw = compute_grassmann_overlap(vs1["tgt_a"], vs1["tgt_b"], k=16)
                if vs1["proj_b2a"] is not None:
                    om_out = compute_grassmann_overlap(vs1["proj_b2a"], vs1["tgt_a"], k=16)
                elif vs1["proj_a2b"] is not None:
                    om_out = compute_grassmann_overlap(vs1["proj_a2b"], vs1["tgt_b"], k=16)
                else:
                    om_out = float("nan")
                if vs1["in_a"] is not None:
                    om_in = compute_grassmann_overlap(vs1["in_a"], vs1["tgt_a"], k=16)
                    er_in = compute_effective_rank(vs1["in_a"])["erank"]
                elif vs1["in_b"] is not None:
                    om_in = compute_grassmann_overlap(vs1["in_b"], vs1["tgt_b"], k=16)
                    er_in = compute_effective_rank(vs1["in_b"])["erank"]
                else:
                    om_in, er_in = float("nan"), float("nan")
            om_raw_json = None if math.isnan(om_raw) else om_raw
            om_out_json = None if math.isnan(om_out) else om_out
            om_in_json = None if math.isnan(om_in) else om_in
            er_in_json = None if math.isnan(er_in) else er_in
            s1_rec = {
                "epoch": ep,
                "loss": float(np.mean(ep_losses)),
                "omega16_raw_ab": om_raw_json,
                "omega16_outer_b2a": om_out_json,
                "omega16_inner_aligned": om_in_json,
                "erank_inner_aligned": er_in_json,
            }
            history["stage1"].append(s1_rec)
            raw_s = "N/A(hetero)" if om_raw_json is None else f"{om_raw_json:.3f}"
            out_s = "N/A" if om_out_json is None else f"{om_out_json:.3f}"
            in_s = "N/A" if om_in_json is None else f"{om_in_json:.3f}"
            er_s = "N/A" if er_in_json is None else f"{er_in_json:.1f}"
            print(f"  [Stage 1 Ep {ep}] loss={s1_rec['loss']:.4f} | Omega16 raw={raw_s} -> outer={out_s} -> inner={in_s} (erank={er_s})")

    # ------------------------------------------------------------------
    # Stage 2: Recursive Tri-Modal Geometric & Monotonic Contrastive Training
    # ------------------------------------------------------------------
    loss_fn = RecBindCompositeLoss(
        task_type=task_type,
        w_cross=args.w_cross if args.w_cross is not None else float(tcfg.get("w_cross", 1.0)),
        w_lang=args.w_lang if args.w_lang is not None else float(tcfg.get("w_lang", 1.0)),
        w_tri_geo=args.w_tri_geo if args.w_tri_geo is not None else float(tcfg.get("w_tri_geo", 0.5)),
        w_mono=args.w_mono if args.w_mono is not None else float(tcfg.get("w_mono", 0.3)),
        w_corr=args.w_corr if args.w_corr is not None else float(tcfg.get("w_corr", 0.4)),
        w_bridge=args.w_bridge if args.w_bridge is not None else float(tcfg.get("w_bridge", 0.35)),
        w_anchor=args.w_anchor if args.w_anchor is not None else float(tcfg.get("w_anchor", 0.05)),
    )

    # Zero weight decay on 1D norms/gates/scales
    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in n.lower() or "gate" in n.lower() or "scale" in n.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": float(tcfg.get("weight_decay", 0.01))}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr_s2,
        betas=(0.9, 0.95),
    )
    total_steps = max(stage2_epochs * len(tr_loader), 1)
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and dtype == torch.float16))

    best_score = -1e9
    best_ckpt = os.path.join(args.save_dir, "recbind_best.pt")

    for ep in range(1, stage2_epochs + 1):
        model.train()
        meter: Dict[str, List[float]] = {k: [] for k in ("loss", "l_cross", "l_lang", "l_geo", "l_mono", "l_corr", "l_bridge")}

        for batch in tqdm(tr_loader, desc=f"[Stage 2 {args.topology}] Ep {ep}/{stage2_epochs}", leave=False):
            ha, hb = _extract_mid_pair(batch, enc_a, enc_b, device, dtype)
            y = batch["label"].to(device=device, dtype=torch.long)
            t_embs = suite.encode_texts(list(batch["caption"]), device=device) if task_type == "retrieval" else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=dtype):
                out_j = model.forward_joint(
                    ha,
                    hb,
                    text_anchors=runtime_text_anchors,
                    num_rounds=num_rounds,
                    return_thoughts=(args.topology not in NON_RECURSIVE_TOPOLOGIES),
                )
                # Independent single-modal branch (reuses Round-1 cache -> zero redundant compute!)
                r1_a = out_j.get("r1_a")
                r1_b = out_j.get("r1_b")
                out_sa = model.forward_single("a", ha, num_rounds=num_rounds, r1_cache=r1_a) if (loss_fn.w_bridge > 0 and args.topology != "zero_shot") else None  # type: ignore[arg-type]
                out_sb = model.forward_single("b", hb, num_rounds=num_rounds, r1_cache=r1_b) if (loss_fn.w_bridge > 0 and args.topology != "zero_shot") else None  # type: ignore[arg-type]

                # Training-only stochastic modality corruption denoising branch
                out_corr = None
                corr_mask_a = None
                if loss_fn.w_corr > 0 and corrupt_prob > 0 and random.random() < corrupt_prob:
                    ha_c, hb_c, corr_mask_a = corrupt_mid_features(ha, hb, return_mask=True)
                    out_corr = model.forward_joint(ha_c, hb_c, text_anchors=runtime_text_anchors, num_rounds=num_rounds)

                losses = loss_fn(
                    out_joint=out_j,
                    logit_scale=model.logit_scale,
                    text_embeds=t_embs,
                    class_protos=class_protos,
                    labels=y,
                    out_single_a=out_sa,
                    out_single_b=out_sb,
                    out_corrupted=out_corr,
                    corrupt_mask_a=corr_mask_a,
                )

            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

            for k in meter:
                meter[k].append(float(losses[k].item()))

        val_res = evaluate_recbind(model, suite, va_loader, task_type, class_protos, runtime_text_anchors, num_rounds, device, dtype)
        pure_cm = (cfg["dataset"] == "llvip" and args.llvip_mode == "retrieval")
        score = _primary_score(val_res, task_type, mod_a, mod_b, num_rounds, pure_cross_modal=pure_cm)
        ep_log = {
            "epoch": ep,
            "train_losses": {k: float(np.mean(v)) for k, v in meter.items()},
            "val_score": score,
            "val": val_res,
        }
        history["stage2"].append(ep_log)

        r_last = val_res["per_round"][f"R={num_rounds}"]
        em_r1_ab = r_last["emergent_independent"][f"{mod_a}_to_{mod_b}"]["R@1"]
        em_r1_ba = r_last["emergent_independent"][f"{mod_b}_to_{mod_a}"]["R@1"]
        if task_type == "classification":
            fused_m = r_last["classification"][f"{mod_a}+{mod_b}_fused"]["Top1"]
            print(f"[Ep {ep}/{stage2_epochs}] loss={ep_log['train_losses']['loss']:.3f} | "
                  f"Val Fused Top1={fused_m:.2f}% | Emergent {mod_a}->{mod_b}={em_r1_ab:.2f}%, {mod_b}->{mod_a}={em_r1_ba:.2f}% | score={score:.2f}")
        else:
            ft_r1 = r_last["text_retrieval"][f"{mod_a}+{mod_b}_fused_to_text"]["R@1"]
            tf_r1 = r_last["text_retrieval"][f"text_to_{mod_a}+{mod_b}_fused"]["R@1"]
            print(f"[Ep {ep}/{stage2_epochs}] loss={ep_log['train_losses']['loss']:.3f} | "
                  f"Val Fused->T={ft_r1:.2f}%, T->Fused={tf_r1:.2f}% | Emergent {mod_a}->{mod_b}={em_r1_ab:.2f}% | score={score:.2f}")

        if score > best_score:
            best_score = score
            # Save ONLY lightweight trainable weights (~1-2% of total model!)
            trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not (k.startswith("encoder_a.") or k.startswith("encoder_b."))}
            torch.save(
                {
                    "trainable_state_dict": trainable_sd,
                    "topology": args.topology,
                    "num_rounds": num_rounds,
                    "split_layer": split_layer,
                    "split_layer_a": enc_a.split_layer,
                    "split_layer_b": enc_b.split_layer,
                    "thermal_mode": cfg.get("thermal_mode"),
                    "num_thoughts": num_thoughts,
                    "bottleneck_ratio": float(cfg.get("bottleneck_ratio", 0.5)),
                    "use_inner_link": not args.no_inner_link,
                    "use_arbitrator": not args.no_arbitrator,
                    "use_thought_bridge": not args.no_thought_bridge,
                    "num_semantic_anchors": int(model.arbitrator.default_anchors.shape[0]) if model.arbitrator is not None else int(init_anchors.shape[0]),
                    "late_fusion_hidden_dim": model.late_fusion_hidden_dim,
                    "lora_rank": model.lora_rank,
                    "epoch": ep,
                    "best_val_score": best_score,
                },
                best_ckpt,
            )

    # Final Test Evaluation on Best Checkpoint (selected strictly on independent validation split!)
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    test_res = evaluate_recbind(model, suite, te_loader, task_type, class_protos, runtime_text_anchors, num_rounds, device, dtype)
    history["best_epoch"] = ckpt["epoch"]
    history["best_val_score"] = best_score
    history["best_test"] = test_res

    out_path = os.path.join(args.save_dir, "train_history.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n=== DONE ({args.topology}) -> saved {out_path} ===")
    print(json.dumps(test_res["per_round"][f"R={num_rounds}"], indent=2))


if __name__ == "__main__":
    main()
