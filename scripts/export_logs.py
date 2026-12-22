"""Export numeric metrics only. Keep paths, configuration and raw console logs local."""
import json
import math
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def numeric(data):
    if isinstance(data, dict):
        return {k: numeric(v) for k,v in data.items() if isinstance(v,(int,float,dict)) and k != "config"}
    return data if math.isfinite(data) else None


def export(root=ROOT):
    folder = root / "outputs/checkpoints"
    for src in folder.rglob("*"):
        if src.name not in ("summary.json", "teacher_events.jsonl", "student_events.jsonl"):
            continue
        run = src.parent.relative_to(folder).as_posix()
        dest = root / "logs" / hashlib.sha256(run.encode()).hexdigest()[:16]
        dest.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".jsonl":
            rows = [numeric(json.loads(line)) for line in src.read_text().splitlines()]
            (dest / src.name).write_text("".join(json.dumps(row)+"\n" for row in rows))
        else:
            data = json.loads(src.read_text())
            result = numeric(data)
            for key in ("dataset","method","teacher_arch","student_arch","teacher_quality","quality","arch","tag"):
                val = data.get(key)
                if isinstance(val,str) and val in {"cifar10","cifar100","tiny_imagenet","resnet34","resnet18",
                    "strong","weak","noisy20","medium","mobilenetv2","shufflenetv2","smoke"} | {
                    p.stem for p in (root/"configs/methods").glob("*.yaml")}:
                    result[key] = val
            (dest / src.name).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    export()
