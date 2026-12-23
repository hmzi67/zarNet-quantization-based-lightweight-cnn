"""Summarize evaluated runs (shift_eval.json) over seeds as markdown tables.

For each split folder: accuracy and macro-F1 (mean +- SD over seeds) on the test or held-out set in FP32,
INT8 per-tensor and INT8 per-channel, and the share of images whose prediction changed from FP32 to
INT8 per-channel. LOSO folds also report NWRD accuracy.

    python scripts/summarize.py --exp_root data/experiments --tag zarnet
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

VARIANTS = [("fp32", "FP32"), ("int8_pertensor", "INT8 per-tensor"), ("int8_perchannel", "INT8 per-channel")]


def fmt(xs: list[float]) -> str:
    if not xs:
        return "-"
    m = 100 * st.mean(xs)
    return f"{m:.1f} ± {100 * st.stdev(xs):.1f}" if len(xs) > 1 else f"{m:.1f}"


def preds(run: Path, variant: str, s: str) -> dict[str, str]:
    with open(run / "reports" / f"{variant}_{s}_predictions.csv") as f:
        return {r["path"]: r["pred"] for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_root", type=Path, required=True)
    ap.add_argument("--tag", default="zarnet")
    args = ap.parse_args()

    print("| Split | Set | n | Seeds | " + " | ".join(f"{n} acc" for _, n in VARIANTS)
          + " | FP32 macro-F1 | Changed predictions (%) | NWRD acc FP32 |")
    print("|---|---|---|---|" + "---|" * (len(VARIANTS) + 3))
    for exp in sorted(p for p in args.exp_root.iterdir() if (p / "fold.json").is_file()):
        runs = sorted((exp / "runs" / args.tag).glob("zarnet_seed*/shift_eval.json"))
        if not runs:
            continue
        s = "heldout" if (exp / "heldout").is_dir() else "test"
        acc = {v: [] for v, _ in VARIANTS}
        f1, flips, nwrd, n = [], [], [], 0
        for f in runs:
            v = json.loads(f.read_text())["variants"]
            n = v["fp32"]["sets"][s]["n"]
            for k in acc:
                if k in v:
                    acc[k].append(v[k]["sets"][s]["accuracy"])
            f1.append(v["fp32"]["sets"][s]["macro_f1"])
            if v["fp32"]["sets"].get("nwrd"):
                nwrd.append(v["fp32"]["sets"]["nwrd"]["accuracy"])
            if "int8_perchannel" in v:
                pf, pq = preds(f.parent, "fp32", s), preds(f.parent, "int8_perchannel", s)
                flips.append(sum(pf[k] != pq[k] for k in pf) / len(pf))
        print(f"| {exp.name} | {s} | {n} | {len(runs)} | " + " | ".join(fmt(acc[k]) for k, _ in VARIANTS)
              + f" | {fmt(f1)} | {fmt(flips)} | {fmt(nwrd)} |")


if __name__ == "__main__":
    main()
