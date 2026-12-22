from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config


def collect_summaries(checkpoints_dir: Path) -> pd.DataFrame:
    """Scan student checkpoint directories and collect all summary.json records."""
    rows: List[Dict] = []
    students_dir = checkpoints_dir / "students"
    if not students_dir.is_dir():
        return pd.DataFrame()

    for summary_path in students_dir.rglob("summary.json"):
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("tag") == "smoke":
            continue
        tb = data.get("test_best", {})
        label = data["method"] + (f"_{data['tag']}" if data.get("tag") else "")
        rows.append(
            {
                "dataset": data["dataset"],
                "ir": data["ir"],
                "teacher_quality": data["teacher_quality"],
                "teacher_arch": data.get("teacher_arch", "unknown"),
                "teacher_seed": data.get("teacher_seed", -1),
                "student_arch": data["student_arch"],
                "method": label,
                "seed": data["seed"],
                "top1_acc": tb.get("top1_acc"),
                "macro_f1": tb.get("macro_f1"),
                "worst_class_acc": tb.get("worst_class_acc"),
                "bottom20_acc": tb.get("bottom20_acc"),
                "many_shot_acc": tb.get("many_shot_acc"),
                "med_shot_acc": tb.get("med_shot_acc"),
                "few_shot_acc": tb.get("few_shot_acc"),
                "ece_pct": tb.get("ece_pct"),
                "ace_pct": tb.get("ace_pct"),
                "nll": tb.get("nll"),
                "acc_on_teacher_hc_wrong": tb.get("student_acc_on_teacher_high_conf_wrong_pct"),
                "mean_epoch_sec": data.get("mean_epoch_sec"),
            }
        )
    return pd.DataFrame(rows)


def compute_paired_tests(df: pd.DataFrame, target_method: str = "crad_kd", baseline: str = "dkd") -> pd.DataFrame:
    """Run paired t-test and Wilcoxon signed-rank test across shared seeds."""
    test_rows = []
    group_cols = ["dataset", "ir", "teacher_quality", "student_arch", "teacher_arch", "teacher_seed"]
    for keys, grp in df.groupby(group_cols):
        df_t = grp[grp["method"] == target_method].set_index("seed")
        df_b = grp[grp["method"] == baseline].set_index("seed")
        common_seeds = sorted(set(df_t.index).intersection(df_b.index))
        if len(common_seeds) < 2:
            continue
        for metric in ("top1_acc", "macro_f1", "worst_class_acc", "ece_pct"):
            paired = pd.concat([df_t[metric], df_b[metric]], axis=1, verify_integrity=False).dropna()
            x, y = paired.to_numpy().T
            if len(x) != len(y) or len(x) < 2:
                continue
            t_stat, t_p = stats.ttest_rel(x, y)
            try:
                w_stat, w_p = stats.wilcoxon(x, y)
            except ValueError:
                w_stat, w_p = np.nan, np.nan
            test_rows.append(
                {
                    "dataset": keys[0],
                    "ir": keys[1],
                    "teacher_quality": keys[2],
                    "student_arch": keys[3],
                    "teacher_arch": keys[4], "teacher_seed": keys[5],
                    "metric": metric,
                    "n_seeds": len(x),
                    "target_mean": float(np.mean(x)),
                    "baseline_mean": float(np.mean(y)),
                    "delta": float(np.mean(x) - np.mean(y)),
                    "ttest_p": float(t_p) if not np.isnan(t_p) else np.nan,
                    "wilcoxon_p": float(w_p) if not np.isnan(w_p) else np.nan,
                }
            )
    return pd.DataFrame(test_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed results, stats tests, and LaTeX tables.")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--baseline", default="dkd", help="Reference baseline for paired significance tests")
    args = parser.parse_args()

    cfg = load_config(args.base_config)
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = collect_summaries(ckpt_dir)
    if df.empty:
        print("[WARN] No student summary.json files found yet.")
        return

    df.to_csv(out_dir / "all_runs_raw.csv", index=False)

    agg_cols = [
        "top1_acc",
        "macro_f1",
        "worst_class_acc",
        "bottom20_acc",
        "ece_pct",
        "ace_pct",
        "nll",
        "acc_on_teacher_hc_wrong",
    ]
    group_cols = ["dataset", "ir", "teacher_quality", "student_arch", "teacher_arch", "teacher_seed", "method"]
    if df.duplicated(group_cols + ["seed"]).any():
        raise ValueError("Duplicate seed in experiment group")
    grouped = df.groupby(group_cols)[agg_cols].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join([c for c in col if c]).rstrip("_") for col in grouped.columns.values]
    grouped.to_csv(out_dir / "aggregated_mean_std.csv", index=False)

    # Export clean LaTeX summary table
    latex_df = grouped[["dataset", "ir", "teacher_quality", "student_arch", "teacher_arch", "teacher_seed", "method"]].copy()
    for m in ("top1_acc", "macro_f1", "worst_class_acc", "ece_pct"):
        mean_s = grouped[f"{m}_mean"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
        std_s = grouped[f"{m}_std"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "0.00")
        latex_df[m] = mean_s + " $\\pm$ " + std_s
    with open(out_dir / "results_table.tex", "w", encoding="utf-8") as f:
        f.write(latex_df.to_latex(index=False, escape=False))

    tests_df = compute_paired_tests(df, target_method="crad_kd", baseline=args.baseline)
    if not tests_df.empty:
        tests_df.to_csv(out_dir / f"paired_tests_vs_{args.baseline}.csv", index=False)

    # Quick overview bar chart for main Top-1 accuracy per dataset/IR
    for (ds, ir), sub in grouped.groupby(["dataset", "ir"]):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        sub_s = sub.sort_values("top1_acc_mean", ascending=True)
        ax.barh(sub_s["method"], sub_s["top1_acc_mean"], xerr=sub_s["top1_acc_std"].fillna(0.0), capsize=3)
        ax.set_xlabel("Top-1 Accuracy (%)")
        ax.set_title(f"{ds.upper()} (IR={ir}) Student Top-1 Accuracy Comparison")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"bar_{ds}_ir{ir}_top1.png", dpi=200)
        plt.close(fig)

    print(f"[DONE] Saved aggregated tables and plots to {out_dir}")


if __name__ == "__main__":
    main()
