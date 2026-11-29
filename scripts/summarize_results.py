#!/usr/bin/env python3
"""Summarizes RecBind diagnostic, training, stress-test, and adaptive-halting JSON logs."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict


def fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.2f}"
    return "--"


def summarize_dir(results_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True))
    print(f"Found {len(files)} JSON files in {results_dir}\n")
    for fp in files:
        rel = os.path.relpath(fp, results_dir)
        with open(fp, "r", encoding="utf-8") as f:
            d: Dict[str, Any] = json.load(f)
        print(f"=== {rel} ===")
        if "mid_layer_spectral" in d:
            ms = d["mid_layer_spectral"]
            mg = d.get("modality_gap", {})
            om16 = ms.get("grassmann_omega_16")
            om16_s = "N/A(hetero)" if om16 is None else f"{om16:.4f}"
            print(
                f"  Mid-layer erank: A={ms['rank_a']['erank']:.2f}, B={ms['rank_b']['erank']:.2f} | "
                f"Omega16={om16_s} | ModGap={mg.get('modality_gap_l2', 0):.4f}, Cos={mg.get('paired_cosine', 0):.4f}"
            )
            if "zero_shot_classification" in d:
                for k, v in d["zero_shot_classification"].items():
                    print(f"  ZS Cls {k}: Top1={fmt_pct(v['Top1'])}%, MacroF1={fmt_pct(v['MacroF1'])}%")
            if "emergent_retrieval" in d:
                for k, v in d["emergent_retrieval"].items():
                    print(f"  ZS Emergent {k}: R@1={fmt_pct(v['R@1'])}%, R@5={fmt_pct(v['R@5'])}%, MedR={v['MedR']:.1f}")
        elif "best_test" in d:
            topo = d.get("args", {}).get("topology", "?")
            pr = d["best_test"]["per_round"]
            print(f"  Topology={topo} | trainable={d.get('params', {}).get('trainable_M', 0):.2f}M ({d.get('params', {}).get('trainable_pct', 0):.2f}%)")
            for rk, rv in pr.items():
                line = [f"  [{rk}]"]
                if "classification" in rv:
                    for ck, cv in rv["classification"].items():
                        line.append(f"{ck}={cv['Top1']:.2f}%")
                if "text_retrieval" in rv:
                    for tk, tv in rv["text_retrieval"].items():
                        line.append(f"{tk}={tv['R@1']:.2f}%")
                for ek, ev in rv["emergent_independent"].items():
                    line.append(f"Em({ek})={ev['R@1']:.2f}%")
                line.append(f"Gap={rv['modality_gap_independent']['modality_gap_l2']:.3f}")
                print(" | ".join(line))
        elif "clean" in d:
            print(f"  Eval topology={d.get('topology')} | num_rounds={d.get('num_rounds')}")
            pr = d["clean"]["per_round"]
            r_last = list(pr.keys())[-1]
            print(f"  Clean [{r_last}]:", json.dumps(pr[r_last]))
            if "stress_suite" in d:
                for sk, sv in d["stress_suite"].items():
                    rl = list(sv["per_round"].keys())[-1]
                    if "classification" in sv["per_round"][rl]:
                        cls = sv["per_round"][rl]["classification"]
                        f_key = [k for k in cls if k.endswith("_fused")][0]
                        print(f"  Stress[{sk}]: Fused Top1={cls[f_key]['Top1']:.2f}%")
            if "adaptive_halting_pareto" in d:
                for hk, hv in d["adaptive_halting_pareto"].items():
                    rl = list(hv["per_round"].keys())[-1]
                    score = "--"
                    if "classification" in hv["per_round"][rl]:
                        cls = hv["per_round"][rl]["classification"]
                        f_key = [k for k in cls if k.endswith("_fused")][0]
                        score = f"Top1={cls[f_key]['Top1']:.2f}%"
                    print(f"  Halt[{hk}]: avgR={hv['avg_rounds_executed']:.2f}, ms={hv['ms_per_sample']:.1f}, {score}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=str)
    args = parser.parse_args()
    summarize_dir(args.results_dir)


if __name__ == "__main__":
    main()
