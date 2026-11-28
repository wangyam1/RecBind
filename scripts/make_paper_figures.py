#!/usr/bin/env python3
"""Publication-grade IEEE ICME 2027 figure generator for RecBind.

Reads ONLY verified real experimental JSONs from `RecBind/results/` and outputs
crisp vector PDFs (plus 300-DPI PNG previews) into `paper/figures/`.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

RES_ROOT = "/Users/wangzijian/data/icmeclip2027/RecBind/results"
FIG_DIR = "/Users/wangzijian/data/icmeclip2027/paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_CORAL = "#D9534F"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_PURPLE = "#6F42C1"
C_BLUE = "#2563EB"
C_GREEN = "#15803D"


def load_json(rel_path: str) -> Optional[dict]:
    p = os.path.join(RES_ROOT, rel_path)
    if not os.path.isfile(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = os.path.join(FIG_DIR, f"{name}.pdf")
    png_path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)
    print(f"[Saved] {pdf_path}")


def fig1_architecture() -> None:
    """Figure 1: Clean, spacious IEEE double-column RecBind Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#FFFFFF", ec=C_NAVY, lw=1.05, tc="#0F172A", tfs=6.4, sfs=5.5, ls="-"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=sfs, color="#334155", linespacing=1.18, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)

    def arrow(x1, y1, x2, y2, color=C_NAVY, lw=1.05, rad=0.0, ls="-", label="", lx=0, ly=0, lc=None, fs=5.8):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.2,head_width=2.3",
            color=color, linewidth=lw, linestyle=ls, zorder=5,
        )
        ax.add_patch(arr)
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=fs,
                    color=lc or color, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))

    # Stage banners
    for (x, w, fc, ec, title, tc, bfs) in [
        (0.5, 26.5, "#F8FAFC", "#CBD5E1", "1. Early Trunk (Cached)", C_SLATE, 6.4),
        (28.5, 65.5, "#EFF6FF", "#93C5FD", r"2. Bidirectional Recursive Re-Entry Loop ($r = 1 \to 2 \to 3$)", C_NAVY, 6.9),
        (95.5, 36.0, "#FFFBEB", "#FCD34D", "3. Language-Anchored Space", "#92400E", 6.8),
    ]:
        bg = FancyBboxPatch((x, 1.5), w, 55.0, boxstyle="round,pad=0.2,rounding_size=1.4",
                            facecolor=fc, edgecolor=ec, lw=0.85, zorder=1)
        ax.add_patch(bg)
        ax.text(x + w / 2, 54.0, title, ha="center", va="center", fontsize=bfs, fontweight="bold", color=tc, zorder=2)

    # Column 1: Inputs & Early Trunks
    box(1.8, 35.5, 10.2, 11.0, "Modality A", "RGB / Video\n" + r"$x_A$", fc="#FFFFFF", ec=C_BLUE, tfs=6.0)
    box(1.8, 6.5, 10.2, 11.0, "Modality B", "IR / Audio\n" + r"$x_B$", fc="#FFFFFF", ec=C_TEAL, tfs=6.0)

    box(14.3, 35.5, 11.5, 11.0, r"Frozen $\mathrm{ViT}_A$", "Layers 0..17\n(No Grad)", fc="#E2E8F0", ec=C_SLATE, ls="--", tfs=5.9)
    box(14.3, 6.5, 11.5, 11.0, r"Frozen $\mathrm{ViT}_B$", "Layers 0..17\n(No Grad)", fc="#E2E8F0", ec=C_SLATE, ls="--", tfs=5.9)
    arrow(12.2, 41.0, 14.1, 41.0, C_BLUE)
    arrow(12.2, 12.0, 14.1, 12.0, C_TEAL)

    # Column 2a: Re-entrant Frozen Late ViTs
    box(31.2, 35.5, 19.5, 11.0, r"Frozen $\mathrm{ViT}_A$ Late",
        "Layers 18..23 (Frozen)\n" + r"$\mathrm{Attn}([H_A^{\mathrm{mid}};\, \mathbf{T}_{B\to A}^{(r)}])$",
        fc="#DBEAFE", ec=C_BLUE, lw=1.15)
    box(31.2, 6.5, 19.5, 11.0, r"Frozen $\mathrm{ViT}_B$ Late",
        "Layers 18..23 (Frozen)\n" + r"$\mathrm{Attn}([H_B^{\mathrm{mid}};\, \mathbf{T}_{A\to B}^{(r)}])$",
        fc="#CCFBF1", ec=C_TEAL, lw=1.15)
    arrow(26.0, 41.0, 31.0, 41.0, C_BLUE, label=r"$H_A^{\mathrm{mid}}$", lx=28.4, ly=43.8)
    arrow(26.0, 12.0, 31.0, 12.0, C_TEAL, label=r"$H_B^{\mathrm{mid}}$", lx=28.4, ly=14.8)

    # Column 2b: Thought Poolers
    box(53.8, 36.2, 15.0, 9.6, "Thought Pooler A", r"$K=4$ Queries" + "\n" + r"$Z_A^{(r)} \in \mathbb{R}^{K\times 1024}$",
        fc="#FFFFFF", ec=C_BLUE, tfs=5.8)
    box(53.8, 7.2, 15.0, 9.6, "Thought Pooler B", r"$K=4$ Queries" + "\n" + r"$Z_B^{(r)} \in \mathbb{R}^{K\times 1024}$",
        fc="#FFFFFF", ec=C_TEAL, tfs=5.8)
    arrow(50.9, 41.0, 53.6, 41.0, C_BLUE)
    arrow(50.9, 12.0, 53.6, 12.0, C_TEAL)

    # Column 2c: Outer + Inner Links
    box(72.0, 30.5, 20.5, 9.5, r"Outer+Inner ($A\!\to\!B$)",
        "Stage-1 Grassmann Align\n" + r"$g_{A\to B}\,\mathbf{T}_{A\to B}^{(r)}$",
        fc="#FEE2E2", ec=C_CORAL, lw=1.15, tfs=6.1)
    box(72.0, 13.0, 20.5, 9.5, r"Outer+Inner ($B\!\to\!A$)",
        "Stage-1 Grassmann Align\n" + r"$g_{B\to A}\,\mathbf{T}_{B\to A}^{(r)}$",
        fc="#FEE2E2", ec=C_CORAL, lw=1.15, tfs=6.1)

    arrow(69.0, 39.5, 71.8, 36.2, C_BLUE)
    arrow(69.0, 13.5, 71.8, 16.8, C_TEAL)

    # Bidirectional cross-modal feedback arcs (labels placed directly on their own arrows!)
    arrow(71.8, 19.0, 41.0, 35.2, C_CORAL, lw=1.25, rad=-0.14,
          label=r"$\mathbf{T}_{B\to A}^{(r)} \to \mathrm{ViT}_A$", lx=49.8, ly=31.3)
    arrow(71.8, 33.8, 41.0, 17.8, C_CORAL, lw=1.25, rad=0.14,
          label=r"$\mathbf{T}_{A\to B}^{(r)} \to \mathrm{ViT}_B$", lx=49.8, ly=21.5)

    # ThoughtBridge in clear mid-left gap
    box(31.2, 23.6, 15.8, 5.8, "ThoughtBridge", "Zero-Leak Single-Modal",
        fc="#F5F3FF", ec=C_PURPLE, lw=0.9, ls=":", tfs=5.9, sfs=5.1)

    # Column 3: Frozen Text Anchors, Arbitrator, Contrastive Objectives
    box(97.2, 41.0, 32.6, 8.8, "Frozen CLIP Text Anchors",
        r"$e_T \in \mathbb{S}^{767}$  (Class Prompts / Captions)",
        fc="#E2E8F0", ec=C_SLATE, ls="--", tfs=6.2)
    box(97.2, 23.2, 32.6, 14.0, "Language-Anchored Arbitrator",
        r"Entropies $\mathcal{H}_A, \mathcal{H}_B$ & Disagreement $d_{AB}$" + "\n"
        r"$\to$ Gates $g_{A\to B}, g_{B\to A}$ | Convex $w_A e_A + w_B e_B$" + "\n"
        r"$\to$ Adaptive Halting (stop if $\mathcal{H} < \tau$)",
        fc="#FEF3C7", ec=C_AMBER, lw=1.15, tfs=6.2, sfs=5.3)
    box(97.2, 4.2, 32.6, 15.2, "Rec-TriGeoNCE + Rec-MarginNCE",
        r"1) 3-Modal Gramian Vol. $\det G(e_A, e_B, e_T)$" + "\n"
        "2) Round-Monotonic Hard-Neg Margin\n"
        "3) Stochastic Mid-Layer Denoising",
        fc="#DCFCE7", ec=C_GREEN, lw=1.15, tfs=5.8, sfs=5.3)

    # Clean orthogonal-like routing along top (y=49.5) and bottom (y=3.5) lanes for e_A^(r), e_B^(r)
    ax.plot([41.0, 41.0, 94.6, 94.6], [46.7, 50.0, 50.0, 32.8], color=C_NAVY, lw=1.0, zorder=5)
    arrow(94.6, 32.8, 97.0, 32.8, C_NAVY, lw=1.0)
    ax.text(68.0, 50.0, r"Refined $e_A^{(r)} \in \mathbb{S}^{767}$", ha="center", va="center", fontsize=5.8,
            color=C_NAVY, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="none"))

    ax.plot([41.0, 41.0, 94.6, 94.6], [6.3, 3.4, 3.4, 26.2], color=C_NAVY, lw=1.0, zorder=5)
    arrow(94.6, 26.2, 97.0, 26.2, C_NAVY, lw=1.0)
    ax.text(68.0, 3.4, r"Refined $e_B^{(r)} \in \mathbb{S}^{767}$", ha="center", va="center", fontsize=5.8,
            color=C_NAVY, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="none"))

    arrow(113.5, 40.8, 113.5, 37.5, C_SLATE, lw=1.0)
    arrow(113.5, 23.0, 113.5, 19.7, C_GREEN, lw=1.0)

    # Gate signals from Arbitrator back to Links
    arrow(97.0, 30.8, 92.8, 34.5, C_AMBER, lw=1.0, ls="--")
    arrow(97.0, 28.0, 92.8, 18.2, C_AMBER, lw=1.0, ls="--")

    save_fig(fig, "fig1_architecture")


def fig2_subspace_diagnosis() -> None:
    """Figure 2: Three-panel mechanistic diagnosis (Subspace Drift + Stage-1 Recovery + Gap vs Emergent R@1)."""
    llvip_cls = load_json("llvip/results_llvip_llvip_diag_cls.json")
    llvip_ret = load_json("llvip/results_llvip_llvip_diag_ret.json")
    ave_diag = load_json("ave/ave_diag_clean.json")
    msrvtt_diag = load_json("msrvtt/msrvtt_diag_test.json")
    llvip_hist = load_json("llvip/ckpts_llvip_llvip_cls_bidir_r3_train_history.json")
    ave_hist = load_json("ave/ave_bidir_r3_history.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.38))

    # Panel (a)
    ax = axes[0]
    labels = ["LLVIP\n(Cls)", "LLVIP\n(Ret)", "AVE\n(V-A)"]
    mid_vals = [
        llvip_cls["mid_layer_spectral"]["grassmann_omega_16"],
        llvip_ret["mid_layer_spectral"]["grassmann_omega_16"],
        ave_diag["mid_layer_spectral"]["grassmann_omega_16"],
    ]
    out_vals = [
        llvip_cls["output_spectral"]["grassmann_omega_16"],
        llvip_ret["output_spectral"]["grassmann_omega_16"],
        ave_diag["output_spectral"]["grassmann_omega_16"],
    ]
    if msrvtt_diag is not None:
        labels.append("MSR-VTT\n(V-A)")
        mid_vals.append(msrvtt_diag["mid_layer_spectral"]["grassmann_omega_16"])
        out_vals.append(msrvtt_diag["output_spectral"]["grassmann_omega_16"])

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, mid_vals, w, label="Layer 18 (Mid)", color=C_BLUE, edgecolor="white")
    b2 = ax.bar(x + w / 2, out_vals, w, label="Layer 24 (Out)", color=C_CORAL, edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel(r"Grassmann Overlap $\Omega_{16}$")
    ax.set_title("(a) Late-Stage Subspace Drift")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)

    # Panel (b)
    ax = axes[1]
    s1_labels = ["LLVIP (RGB-IR)", "AVE (Vid-Aud)"]
    raw_o = [llvip_hist["stage1"][0]["omega16_raw_ab"], ave_hist["stage1"][0]["omega16_raw_ab"]]
    out_o = [llvip_hist["stage1"][-1]["omega16_outer_b2a"], ave_hist["stage1"][-1]["omega16_outer_b2a"]]
    inn_o = [llvip_hist["stage1"][-1]["omega16_inner_aligned"], ave_hist["stage1"][-1]["omega16_inner_aligned"]]
    x2 = np.arange(len(s1_labels))
    w2 = 0.25
    b_raw = ax.bar(x2 - w2, raw_o, w2, label="Raw Frozen", color=C_SLATE, edgecolor="white")
    b_out = ax.bar(x2, out_o, w2, label="OuterLink Only", color=C_AMBER, edgecolor="white")
    b_inn = ax.bar(x2 + w2, inn_o, w2, label="Outer+InnerLink", color=C_TEAL, edgecolor="white")
    for bars in (b_raw, b_out, b_inn):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(s1_labels)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel(r"Thought Subspace $\Omega_{16}$")
    ax.set_title("(b) Stage-1 Manifold Alignment")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)

    # Panel (c)
    ax = axes[2]
    ret_files = [
        ("Zero-Shot", None, C_SLATE, "o"),
        ("Late Fus.", "llvip_ret/llvip_ret_late_fusion.json", C_AMBER, "s"),
        ("Self A", "llvip_ret/llvip_ret_self_rec_a.json", "#64748B", "^"),
        ("Self B", "llvip_ret/llvip_ret_self_rec_b.json", "#4D7C0F", "v"),
        ("B→A", "llvip_ret/llvip_ret_unidir_b2a.json", C_PURPLE, "D"),
        ("A→B", "llvip_ret/llvip_ret_unidir_a2b.json", C_BLUE, "P"),
        ("RecBind\n(A↔B)", "llvip_ret/llvip_ret_bidir.json", C_CORAL, "*"),
    ]
    zs_gap = llvip_ret["modality_gap"]["modality_gap_l2"]
    zs_r1 = 0.5 * (llvip_ret["emergent_retrieval"]["image_to_thermal"]["R@1"] + llvip_ret["emergent_retrieval"]["thermal_to_image"]["R@1"])
    ax.axvline(zs_gap, color=C_SLATE, ls=":", lw=1.0, alpha=0.8)
    ax.text(zs_gap + 0.005, 22.8, "ZS Gap", fontsize=6.3, color=C_SLATE)

    offsets = {
        "Zero-Shot": (0.008, -1.2),
        "Late Fus.": (0.010, -0.4),
        "Self A": (-0.018, 1.1),
        "Self B": (-0.032, 1.1),
        "B→A": (0.010, -0.7),
        "A→B": (0.010, 0.5),
        "RecBind\n(A↔B)": (0.010, -1.9),
    }
    for name, rel, col, mk in ret_files:
        if rel is None:
            gap, r1 = zs_gap, zs_r1
        else:
            d = load_json(rel)
            if d is None:
                continue
            r3 = d["best_test"]["per_round"]["R=3"]
            gap = r3["modality_gap_independent"]["modality_gap_l2"]
            r1 = 0.5 * (r3["emergent_independent"]["image_to_thermal"]["R@1"] + r3["emergent_independent"]["thermal_to_image"]["R@1"])
        sz = 125 if "RecBind" in name else 40
        ax.scatter([gap], [r1], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.5)
        dx, dy = offsets[name]
        ax.text(gap + dx, r1 + dy, name, fontsize=6.5, fontweight=("bold" if "RecBind" in name else "normal"), color=col)

    ax.set_xlabel(r"Independent Modality Gap ($\downarrow$)")
    ax.set_ylabel(r"Emergent Avg R@1 % ($\uparrow$)")
    ax.set_title("(c) Only Bidir Closes Gap")
    ax.set_xlim(0.59, 0.87)
    ax.set_ylim(6.0, 24.5)

    fig.tight_layout(w_pad=0.9)
    save_fig(fig, "fig2_subspace_diagnosis")


def fig3_rounds_and_pareto() -> None:
    """Figure 3: Test-Time Round Scaling + Adaptive Halting Pareto + Raw Corruption Stress Tests."""
    llvip_eval_zs = load_json("llvip/results_llvip_llvip_cls_eval_zeroshot.json")
    llvip_eval_lf = load_json("llvip/results_llvip_llvip_cls_eval_late_fusion.json")
    llvip_eval_bi = load_json("llvip/results_llvip_llvip_cls_eval_bidir_r3.json")
    ave_eval_zs = load_json("ave/ave_eval_zeroshot.json")
    ave_eval_lf = load_json("ave/ave_eval_late_fusion.json")
    ave_eval_bi = load_json("ave/ave_eval_bidir_r3.json")
    ave_hist_bi = load_json("ave/ave_bidir_r3_history.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.42))

    # Panel (a): Monotonic Round Scaling R=1 -> 2 -> 3
    ax = axes[0]
    rounds = [1, 2, 3]
    if llvip_eval_bi:
        pr = llvip_eval_bi["clean"]["per_round"]
        rgb_j = [pr[f"R={r}"]["classification"]["image_joint"]["Top1"] for r in rounds]
        ax.plot(rounds, rgb_j, "-o", color=C_BLUE, lw=1.6, ms=5, label="LLVIP RGB Joint")
    if ave_hist_bi:
        pr = ave_hist_bi["best_test"]["per_round"]
        vj = [pr[f"R={r}"]["classification"]["video_joint"]["Top1"] for r in rounds]
        aj = [pr[f"R={r}"]["classification"]["audio_joint"]["Top1"] for r in rounds]
        ax.plot(rounds, vj, "-s", color=C_TEAL, lw=1.6, ms=4.5, label="AVE Video Joint")
        ax.plot(rounds, aj, "-^", color=C_CORAL, lw=1.6, ms=4.5, label="AVE Audio Joint")
    ax.set_xticks(rounds)
    ax.set_xticklabels(["R=1\n(ZS)", "R=2", "R=3"])
    ax.set_ylabel("Single-Encoder Joint Acc (%)")
    ax.set_ylim(75, 100.8)
    ax.set_title("(a) Test-Time Round Scaling")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)

    # Panel (b): Adaptive Halting Pareto
    ax = axes[1]
    if llvip_eval_bi and "adaptive_halting_pareto" in llvip_eval_bi:
        par = llvip_eval_bi["adaptive_halting_pareto"]
        pts = []
        for tk, v in par.items():
            avg_r = v["avg_rounds_executed"]
            acc = v["per_round"]["R=3"]["classification"]["image+thermal_fused"]["Top1"]
            pts.append((avg_r, acc, tk.replace("tau=", "")))
        pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C_NAVY, lw=1.6, ms=4.8, label="LLVIP Fused")
        for x0, y0, lbl in pts:
            if lbl == "1.01":
                ax.annotate(f"τ={lbl}\n({y0:.1f}%)", (x0, y0), xytext=(x0 + 0.14, y0 - 0.6), fontsize=6.2, color=C_NAVY)
            elif lbl == "0.55":
                ax.annotate(f"τ={lbl} ({y0:.1f}%)", (x0, y0), xytext=(x0 - 0.36, y0 + 0.85), fontsize=6.1, color=C_NAVY)
            elif lbl == "0.00":
                ax.annotate(f"τ={lbl}", (x0, y0), xytext=(x0 - 0.16, y0 + 0.85), fontsize=6.1, color=C_NAVY)

    if ave_eval_bi and "adaptive_halting_pareto" in ave_eval_bi:
        par = ave_eval_bi["adaptive_halting_pareto"]
        pts = []
        for tk, v in par.items():
            avg_r = v["avg_rounds_executed"]
            acc = v["per_round"]["R=3"]["classification"]["video+audio_fused"]["Top1"]
            pts.append((avg_r, acc, tk.replace("tau=", "")))
        pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-s", color=C_CORAL, lw=1.6, ms=4.5, label="AVE Fused")

    ax.set_xlabel("Avg. Executed Rounds")
    ax.set_ylabel("Fused Top-1 Acc (%)")
    ax.set_xlim(0.85, 3.18)
    ax.set_ylim(83.0, 102.0)
    ax.set_title("(b) Adaptive Halting Pareto")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)

    # Panel (c): Raw-Input Corrupted-Stream Rescue on AVE (proving frozen-ViT re-entry!)
    ax = axes[2]
    if ave_eval_bi and ave_eval_lf and ave_eval_zs:
        # Compare the CORRUPTED encoder's own Top-1 accuracy!
        scens = [
            ("vid_darken_0.8", "video_single", "video_joint", "Dark\nVid"),
            ("vid_occlude_0.75", "video_single", "video_joint", "Occ\nVid"),
            ("vid_missing", "video_single", "video_joint", "Zero\nVid"),
            ("aud_noise_0.8", "audio_single", "audio_joint", "Noisy\nAud"),
            ("aud_missing", "audio_single", "audio_joint", "Silent\nAud"),
        ]
        zs_vals = [ave_eval_zs["stress_suite"][s]["per_round"]["R=1"]["classification"][ks]["Top1"] for s, ks, kj, _ in scens]
        lf_vals = [ave_eval_lf["stress_suite"][s]["per_round"]["R=3"]["classification"][kj]["Top1"] for s, ks, kj, _ in scens]
        bi_vals = [ave_eval_bi["stress_suite"][s]["per_round"]["R=3"]["classification"][kj]["Top1"] for s, ks, kj, _ in scens]
        title_c = "(c) AVE Corrupted-Stream Rescue"
        ylabel_c = "Corrupted Stream Top-1 (%)"
        lo_c = 0.0
    else:
        scens = [
            ("rgb_darken_0.9", "image+thermal_fused", "image+thermal_fused", "Dark\nRGB"),
            ("rgb_noise_0.8", "image+thermal_fused", "image+thermal_fused", "Noisy\nRGB"),
            ("rgb_missing", "image+thermal_fused", "image+thermal_fused", "Miss\nRGB"),
            ("ir_blur_0.8", "image+thermal_fused", "image+thermal_fused", "Blur\nIR"),
            ("ir_noise_0.8", "image+thermal_fused", "image+thermal_fused", "Noisy\nIR"),
        ]
        zs_vals = [llvip_eval_zs["stress_suite"][s]["per_round"]["R=1"]["classification"][ks]["Top1"] for s, ks, kj, _ in scens]
        lf_vals = [llvip_eval_lf["stress_suite"][s]["per_round"]["R=3"]["classification"][kj]["Top1"] for s, ks, kj, _ in scens]
        bi_vals = [llvip_eval_bi["stress_suite"][s]["per_round"]["R=3"]["classification"][kj]["Top1"] for s, ks, kj, _ in scens]
        title_c = "(c) LLVIP Raw Stress Tests"
        ylabel_c = "Fused Top-1 Acc (%)"
        lo_c = max(0, min(zs_vals) - 8)

    xc = np.arange(len(scens))
    wc = 0.26
    ax.bar(xc - wc, zs_vals, wc, label="Zero-Shot", color=C_SLATE, edgecolor="white")
    ax.bar(xc, lf_vals, wc, label="Late Fus.", color=C_AMBER, edgecolor="white")
    ax.bar(xc + wc, bi_vals, wc, label="RecBind", color=C_TEAL, edgecolor="white")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, _, _, lbl in scens], fontsize=6.6)
    ax.set_ylabel(ylabel_c)
    ax.set_ylim(lo_c, 112.0)
    ax.set_title(title_c)
    ax.legend(frameon=False, loc="upper center", fontsize=6.1, ncol=3, columnspacing=0.6, handletextpad=0.3)

    fig.tight_layout(w_pad=0.9)
    save_fig(fig, "fig3_rounds_pareto_stress")


def fig4_attention_refocusing() -> None:
    """Figure 4: Qualitative Round 1 vs Round 3 Cross-Modal Attention Refocusing Maps."""
    import torch
    from PIL import Image
    for tag, pt_rel in [
        ("llvip", "llvip/attn_vis/top_cases_tensors.pt"),
        ("ave", "ave/attn_vis/top_cases_tensors.pt"),
    ]:
        pt_path = os.path.join(RES_ROOT, pt_rel)
        if not os.path.isfile(pt_path):
            print(f"[Skip fig4_{tag}] {pt_path} not yet downloaded")
            continue
        cases = torch.load(pt_path, map_location="cpu", weights_only=False)
        # Select up to 3 distinct classes where Modality A itself flipped from wrong -> right!
        picked = []
        seen_cls = set()
        for c in cases:
            lbl = c["label_name"]
            if lbl in seen_cls:
                continue
            if c["pred_a_r1"] != lbl and c["pred_a_r3"] == lbl:
                picked.append(c)
                seen_cls.add(lbl)
            if len(picked) == 3:
                break
        if len(picked) < 3:
            for c in cases:
                if c["label_name"] not in seen_cls:
                    picked.append(c)
                    seen_cls.add(c["label_name"])
                if len(picked) == 3:
                    break
        # Also generate a compact 2-row camera-ready version for single-column IEEE ICME layout
        if tag == "ave" and len(picked) >= 3:
            # Pick Accordion + Truck (rows 1 & 2) — the two clearest object-refocusing flips!
            cases = [picked[1], picked[2]]
        else:
            cases = picked[:2] if len(picked) >= 2 else picked
        n_show = len(cases)
        if n_show == 0:
            continue
        fig, axes = plt.subplots(n_show, 4, figsize=(7.2, 1.62 * n_show))
        if n_show == 1:
            axes = axes[None, :]
        mean = np.array([0.48145466, 0.4578275, 0.40821073]).reshape(3, 1, 1)
        std = np.array([0.26862954, 0.26130258, 0.27577711]).reshape(3, 1, 1)
        for row in range(n_show):
            c = cases[row]
            ma = c["mod_a"].float().numpy()
            mb = c["mod_b"].float().numpy()
            if ma.ndim == 4:
                frame_idx = ma.shape[1] // 2
                img_a = np.clip(ma[:, frame_idx] * std + mean, 0, 1).transpose(1, 2, 0)
                a1 = c["attn_a_r1"][frame_idx].numpy()
                a3 = c["attn_a_r3"][frame_idx].numpy()
            else:
                img_a = np.clip(ma * std + mean, 0, 1).transpose(1, 2, 0)
                a1 = c["attn_a_r1"][0].numpy()
                a3 = c["attn_a_r3"][0].numpy()
            if mb.ndim == 3 and mb.shape[1] == 224:
                img_b = np.clip(mb * std + mean, 0, 1).transpose(1, 2, 0)
            else:
                spec = mb[0]
                spec = (spec - spec.min()) / (spec.max() - spec.min() + 1e-6)
                img_b = spec[:, ::4]

            g = int(round(np.sqrt(a1.shape[0])))
            h1 = a1[: g * g].reshape(g, g)
            h3 = a3[: g * g].reshape(g, g)
            h1 = (h1 - h1.min()) / (h1.max() - h1.min() + 1e-8)
            h3 = (h3 - h3.min()) / (h3.max() - h3.min() + 1e-8)
            diff = h3 - h1

            h1_up = np.array(Image.fromarray((h1 * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255.0
            h3_up = np.array(Image.fromarray((h3 * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255.0
            d_max = max(np.abs(diff).max(), 1e-6)
            d_up = np.array(Image.fromarray(((diff / d_max + 1.0) * 127.5).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 127.5 - 1.0

            axes[row, 0].imshow(img_b, cmap=("magma" if img_b.ndim == 2 else None), aspect="auto" if img_b.ndim == 2 else "equal")
            axes[row, 1].imshow(img_a)
            axes[row, 1].imshow(h1_up, cmap="jet", alpha=0.45)
            axes[row, 2].imshow(img_a)
            axes[row, 2].imshow(h3_up, cmap="jet", alpha=0.45)
            axes[row, 3].imshow(img_a)
            axes[row, 3].imshow(d_up, cmap="bwr", alpha=0.55, vmin=-1, vmax=1)

            lbl = c["label_name"]
            axes[row, 0].set_ylabel(f"GT: {lbl}", fontsize=7.4, fontweight="bold")
            axes[row, 1].set_xlabel(f"R=1: {c['pred_a_r1']} ({c['gt_cos_a_r1']:.2f})", fontsize=6.6)
            axes[row, 2].set_xlabel(f"R=3: {c['pred_a_r3']} ({c['gt_cos_a_r3']:.2f})", fontsize=6.6, color=C_GREEN)
            axes[row, 3].set_xlabel(f"ΔAttn (L1={c['attn_l1_shift_a']:.4f})", fontsize=6.6)
            for col in range(4):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])

        titles = (
            ["Partner Thermal IR", "R=1 RGB Attn (ZS)", "R=3 RGB Attn (RecBind)", "Attention Shift (R3 − R1)"]
            if tag == "llvip"
            else ["Partner Audio Spec.", "R=1 Video Attn (ZS)", "R=3 Video Attn (RecBind)", "Attention Shift (R3 − R1)"]
        )
        for col, t in enumerate(titles):
            axes[0, col].set_title(t, fontsize=8.0, fontweight="bold")
        fig.tight_layout(h_pad=0.5, w_pad=0.3)
        save_fig(fig, f"fig4_attention_{tag}")


if __name__ == "__main__":
    fig1_architecture()
    fig2_subspace_diagnosis()
    fig3_rounds_and_pareto()
    fig4_attention_refocusing()
