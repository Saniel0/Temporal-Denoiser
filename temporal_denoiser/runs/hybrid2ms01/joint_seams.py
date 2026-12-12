"""Isolate the grid artifact by changing only the joint decoder's base interpolation."""

import csv
import json

import numpy as np
import torch

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.grid_artifacts import measure
from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.hybrid2ms01.noise import extra_metrics
from temporal_denoiser.runs.hybrid2ms01.train import RUN, denoise, snapshot
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair


@torch.inference_mode()
def main():
    checkpoints = []
    for step in (396, 792):
        before = RUN / f"memory_phase4_joint_{step}.pt"
        after = RUN / f"memory_phase4_joint_smooth_{step}.pt"
        m = make_model("phase4_joint_smooth")
        m.load_state_dict(load_model(before, "cpu").state_dict())
        snapshot(m, after, step)
        checkpoints.extend((before, after))
    models = {p.stem: load_model(p, half=True) for p in checkpoints}
    rows = []
    for name in json.loads(SPLIT.read_text())["validation"]:
        for spp in (1, 4):
            frames, ref = load_pair(ROOT / "validation" / (name + "_1.npz"), spp)
            scale = frame_scale(ref[:1])
            for label, m in models.items():
                p = (denoise(m, frames) / scale).log1p()
                scores = extra_metrics(p, (ref / scale).log1p())
                assert np.isfinite(list(scores.values())).all()
                rows.append({"model": label, "sequence": name, "spp": spp, **scores})
    with (RUN / "memory_joint_seams.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    measure(checkpoints, RUN / "memory_joint_grid.csv")


if __name__ == "__main__":
    main()
