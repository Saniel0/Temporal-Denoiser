"""One-frame interventions at the moving boundary. Evaluation only, no optimization."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rill.evaluate import GUIDES, frame_scale, tensor
from rill.model import load
from rill.studies.edge_profiles import aggregate, profile_scores, tracks
from rill.studies.regions import save
from src.data.dataset import load_sequence_npz
from temporal_denoiser.model.temporal_filter import reprojection


def surface_history(state, prev_ring, cur_ring, grid):
    # Diagnostic using test-only material IDs. Estimate how much the proposed
    # native gathering operation could recover from existing primary samples.
    groups = torch.cat((state * prev_ring, state * (1 - prev_ring)), 1)
    a, b = F.grid_sample(groups, grid, align_corners=False).chunk(2, 1)
    visible = torch.where(cur_ring.bool(), a, b)
    mass = visible[:, 4:5]
    return torch.where(
        mass > 0.01, visible / mass.clamp_min(0.01), torch.zeros_like(state)
    )


def probes(net, frames, ref, four, ring):
    history = net.empty_state(frames[0][:1])
    traces = {}
    for t, frame in enumerate(zip(*(a.split(1) for a in frames))):
        x, *guides, mv = frame
        y, future = net(*frame, history)
        if t >= 72:
            grid, _ = reprojection(mv)
            aligned = F.grid_sample(history, grid, align_corners=False)
            same_side = surface_history(history, ring[t - 1 : t], ring[t : t + 1], grid)
            instant = ref[t : t + 1]
            prev = torch.cat((ref[t - 1 : t], history[:, 3:]), 1)
            ideal = torch.cat((instant * aligned[:, 4:5], aligned[:, 3:]), 1)
            zero = torch.zeros_like(mv)

            def update(prior, flow=mv, rays=x, passes=guides):
                return net(rays, *passes, flow, prior)[0]

            tests = {
                "normal": y,
                "no_history": update(torch.zeros_like(history)),
                "four_current": update(history, rays=four[t : t + 1]),
                "clean_current": update(history, rays=instant),
                "clean_previous": update(prev),
                "reprojected": update(aligned, zero),
                "nearest": update(
                    F.grid_sample(history, grid, mode="nearest", align_corners=False),
                    zero,
                ),
                "same_side": update(same_side, zero),
                "ideal_rgb": update(ideal, zero),
            }
            for key, output in tests.items():
                traces.setdefault(key, []).append(output.clamp(0, 65504).half().float())
        history = future
    return traces


@torch.inference_mode()
def measure(seq, second, four, weights):
    ref = tensor(seq["reference"], "cuda")
    scale = frame_scale(ref[:1])

    def mono(x):
        return torch.log1p(x / scale).mean(1).cpu().numpy()

    target = mono(ref)
    sections = tracks(seq["roughness"].astype("f4"), seq["motion_vectors"], target)
    guides = [tensor(seq[k], "cuda") for k in GUIDES]
    ring = ((guides[-2] - 0.24).abs() < 0.0006).float()
    four = tensor(four, "cuda")
    for p in weights:
        model = load(p, "cuda", True)
        if model.config.get("arc"):
            raise ValueError("Synthetic zero motion changes the motion conditioning")
        records = {}
        for color in (seq["color"], second):
            streams = probes(model, [tensor(color, "cuda"), *guides], ref, four, ring)
            for name, outputs in streams.items():
                image = np.zeros_like(target)
                image[72:] = mono(torch.cat(outputs))
                records.setdefault(name, []).extend(profile_scores(sections, image))
        for mode, records_for_mode in records.items():
            row = {"model": p.stem, "mode": mode, **aggregate(records_for_mode)}
            print(
                p.stem,
                mode,
                *[
                    round(float(row[k]), 4)
                    for k in ("step1", "step3", "lost", "offset_px", "wander_px")
                ],
                flush=True,
            )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    seq = {
        k: v[:86].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:86, 1].astype("f4")
    four = raw["samples_4spp"][:86].mean(axis=1, dtype="f4")
    del raw
    save(args.out, measure(seq, second, four, args.weights))
