from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config


def build_ablation_commands(dataset: str, ir: int, quality: str, seeds: List[int]) -> List[List[str]]:
    """Construct component and hyperparameter ablation commands for CRAD-KD."""
    py = sys.executable
    script = str(ROOT / "scripts" / "train_distill.py")

    variants = [
        ("abl_no_ts", ["--no-ts"]),
        ("abl_no_zscore", ["--no-zscore"]),
        ("abl_no_tail_comp", ["--no-tail-comp"]),
        ("abl_no_err_corr", ["--no-error-correction"]),
        ("abl_no_gcr", ["--no-gcr"]),
        ("abl_rel_val_comp", ["--reliability-mode", "val_competence"]),
        ("abl_rel_ema_proto", ["--reliability-mode", "ema_prototype"]),
        ("abl_rel_hybrid", ["--reliability-mode", "hybrid"]),
        ("sens_phi_0.0", ["--phi", "0.0"]),
        ("sens_phi_0.25", ["--phi", "0.25"]),
        ("sens_phi_0.5", ["--phi", "0.5"]),
        ("sens_phi_0.75", ["--phi", "0.75"]),
        ("sens_phi_1.0", ["--phi", "1.0"]),
        ("sens_gamma_0.0", ["--gamma", "0.0"]),
        ("sens_gamma_1.0", ["--gamma", "1.0"]),
        ("sens_gamma_2.0", ["--gamma", "2.0"]),
        ("sens_alpha_0.5", ["--alpha-kd", "0.5"]),
        ("sens_alpha_0.9", ["--alpha-kd", "0.9"]),
    ]

    cmds: List[List[str]] = []
    for seed in seeds:
        for tag, extra in variants:
            cmd = [
                py,
                script,
                "--dataset",
                dataset,
                "--ir",
                str(ir),
                "--teacher-quality",
                quality,
                "--method",
                "crad_kd",
                "--seed",
                str(seed),
                "--tag",
                tag,
            ] + extra
            cmds.append(cmd)
    return cmds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CRAD-KD component and hyperparameter ablations.")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--ir", type=int, default=50)
    parser.add_argument("--quality", default="strong")
    parser.add_argument("--seeds", type=int, default=3, choices=[3, 5])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.base_config)
    seed_list = cfg["seeds_5"] if args.seeds == 5 else cfg["seeds_3"]
    cmds = build_ablation_commands(args.dataset, args.ir, args.quality, seed_list)

    for cmd in cmds:
        cmd.extend(["--base-config", args.base_config])
    print(f"[ABLATIONS] {len(cmds)} runs queued for {args.dataset} IR={args.ir} quality={args.quality}")
    for i, cmd in enumerate(cmds, 1):
        print(f"[{i}/{len(cmds)}] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
