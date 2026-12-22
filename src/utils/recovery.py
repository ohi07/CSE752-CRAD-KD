"""Epoch-boundary recovery for trusted local checkpoints."""
import random
import json
import numpy as np
import torch
from .checkpoint import save_checkpoint, load_checkpoint


class Recovery:
    def __init__(self, folder, args, cfg, model, optimizer, scheduler, scaler, criterion):
        self.path = folder / "resume.pt"
        self.objects = dict(model=model, optimizer=optimizer, scheduler=scheduler,
                            scaler=scaler, criterion=criterion)
        self.signature = dict(config=cfg, arguments={k:v for k,v in vars(args).items() if k != "resume"})
        self.start, self.best, self.times = 1, -1., []
        if (folder / "summary.json").exists():
            raise FileExistsError(f"Completed run in {folder}. Use another seed, tag or output root.")
        if not args.resume:
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"Existing run in {folder}. Use --resume or a new directory.")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "run.json").write_text(json.dumps(self.signature, indent=2), encoding="utf8")
            return
        state = load_checkpoint(self.path)
        if state["signature"] != self.signature:
            raise ValueError("Resume requires the original arguments and configuration")
        for key, obj in self.objects.items():
            obj.load_state_dict(state[key])
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
        self.start, self.best, self.times = state["epoch"]+1, state["best"], state["times"]
        for pattern in ("*_epochs.csv", "*_events.jsonl"):
            for file in folder.glob(pattern):
                lines = file.read_text().splitlines(keepends=True)
                file.write_text("".join(lines[:state["epoch"] + int(file.suffix == ".csv")]))

    def save(self, epoch, best, times):
        data = {k:v.state_dict() for k,v in self.objects.items()}
        data.update(signature=self.signature, epoch=epoch, best=best, times=times,
                    random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        save_checkpoint(data, self.path)
