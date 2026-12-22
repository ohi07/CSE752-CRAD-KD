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

ALL_METHODS = [
    "ce_scratch",
    "vanilla_kd",
    "cwtm_kd",
    "entropy_kd",
    "kd_ts",
    "dkd",
    "lskd",
    "ltkd",
    "sekb_single",
    "rwkd_naive",
    "crad_kd",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-run main benchmark across methods, IRs, and seeds.")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--irs", type=int, nargs="+", default=[1, 10, 50])
    parser.add_argument("--quality", default="strong")
    parser.add_argument("--student-arch", default="mobilenetv2")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--seeds", type=int, default=3, choices=[3, 5])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.base_config)
    seed_list = cfg["seeds_5"] if args.seeds == 5 else cfg["seeds_3"]
    py = sys.executable
    script = str(ROOT / "scripts" / "train_distill.py")

    cmds: List[List[str]] = []
    for ir in args.irs:
        for method in args.methods:
            if method == "ltkd" and ir <= 1:
                continue
            for seed in seed_list:
                cmds.append(
                    [
                        py,
                        script, "--base-config", args.base_config,
                        "--dataset",
                        args.dataset,
                        "--ir",
                        str(ir),
                        "--teacher-quality",
                        args.quality,
                        "--student-arch",
                        args.student_arch,
                        "--method",
                        method,
                        "--seed",
                        str(seed),
                    ]
                )

    print(f"[BENCHMARK] {len(cmds)} runs queued.")
    for idx, cmd in enumerate(cmds, 1):
        print(f"[{idx}/{len(cmds)}] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
