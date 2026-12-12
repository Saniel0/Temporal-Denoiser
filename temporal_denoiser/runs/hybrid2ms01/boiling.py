"""Screen temporal reuse on 32-frame validation clips with long-lag, reference-relative drift."""

import csv
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter
from temporal_denoiser.runs.hybrid2ms01.train import (
    RUN,
    SPLIT,
    denoise,
    snapshot,
    validate,
)
from temporal_denoiser.scripts.prepare_paired_clips import FIELDS, crop_windows
from temporal_denoiser.scripts.train_paired_temporal import make_pair

PARENT = RUN / "reflection_tile3wide.pt"
CASES = ("parent", "bias075", "quiet_reuse", "quiet_feedback")
METRICS = ("quiet_drift", "changing_drift", "pair_drift", "reveal", "edge", "color")


def tracks(logref, flow, dis):
    results = []
    for size in (8, 16):
        pooled = F.avg_pool2d(logref, size, size)
        velocity = F.avg_pool2d(flow, size, size) / size
        grid, inside = reprojection(velocity)
        identity, _ = reprojection(torch.zeros_like(velocity))
        origin = identity.permute(0, 3, 1, 2)
        visible = torch.ones_like(inside, dtype=logref.dtype)
        connected = inside & (F.avg_pool2d(dis.float(), size, size) < 0.125)
        spans = []
        for lag in range(1, 13):
            step = grid[lag:]
            origin = warp(origin[:-1], step)
            visible = warp(visible[:-1], step) * connected[lag:]
            if lag in (4, 8, 12):
                source = origin.permute(0, 2, 3, 1)
                delta = pooled[lag:] - warp(pooled[:-lag], source)
                magnitude = delta.abs().mean(1, True)
                spans.append(
                    (
                        lag,
                        source,
                        delta,
                        (visible > 0.9) & (magnitude < 0.05),
                        (visible > 0.9) & (magnitude > 0.10),
                    )
                )
        results.append((size, spans))
    return results


def region_mean(values, mask):
    return (values.abs() * mask).sum() / (mask.sum() * values.shape[1]).clamp_min(1)


def drift_metrics(logpred, trajectory):
    values = {k: [] for k in ("quiet_drift", "changing_drift", "pair_drift")}
    for size, spans in trajectory:
        patches = [F.avg_pool2d(view, size, size) for view in logpred]
        for lag, source, ref_delta, quiet, changed in spans:
            drift = [p[lag:] - warp(p[:-lag], source) - ref_delta for p in patches]
            for name, mask in (("quiet_drift", quiet), ("changing_drift", changed)):
                if mask.any():
                    values[name].append(
                        torch.stack([region_mean(v, mask) for v in drift]).mean()
                    )
            if len(drift) == 2 and quiet.any():
                values["pair_drift"].append(region_mean(drift[0] - drift[1], quiet))
    return {k: float(torch.stack(v).mean()) if v else None for k, v in values.items()}


def other_metrics(logpred, logref, dis, depth):
    error = logpred - logref
    valid = dis[1:] & (depth[1:] > 0) & (depth[1:] < 9999)
    reveal = (
        torch.stack([region_mean(view[1:], valid) for view in error]).mean()
        if valid.any()
        else None
    )
    return {
        "reveal": float(reveal) if reveal is not None else None,
        "edge": float(
            (error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()) / 2
        ),
        "color": float(error.abs().mean()),
    }


def model_case(name):
    d = torch.load(PARENT, map_location="cpu", weights_only=True)
    m = HybridFilter(name if name in ("quiet_reuse", "quiet_feedback") else "tile3wide")
    m.load_state_dict(d["weights"])
    if name == "bias075":
        with torch.no_grad():
            m.head.bias[0].add_(0.75)
    if name != "parent":
        snapshot(m, RUN / f"boiling_{name}.pt", d["step"])
    return m.cuda().half().eval()


@torch.inference_mode()
def measure_clips(models, split, extra_metrics=None, corpus=None):
    rows = []
    # All comparisons share the same 32-frame spatial windows and independent input rays.
    for index, name in enumerate(split["validation"]):
        _, y, x = crop_windows("validation", index)[1]
        archive = (
            nullcontext(corpus.data[name])
            if corpus is not None
            else np.load(Path("data/train_rtx3090") / (name + ".npz"))
        )
        with archive as f:
            window = {
                k: np.ascontiguousarray(
                    f[k][:, :, y, x] if k == "samples_8spp" else f[k][:, y, x]
                )
                for k in FIELDS
            }
            dis = torch.from_numpy(
                np.ascontiguousarray(f["disocclusion"][:, y, x])
            ).cuda()[:, None]
        for spp in (1, 4):
            frames, ref = make_pair(window, spp)
            scale = frame_scale(ref[:1]).clamp_min(1e-8)
            logref = (ref / scale).log1p()
            trajectory = tracks(logref, frames[0, :, 11:13], dis)
            for k, m in models.items():
                logpred = (denoise(m, frames) / scale).log1p()
                row = drift_metrics(logpred, trajectory)
                row.update(other_metrics(logpred, logref, dis, frames[0, :, 9:10]))
                if extra_metrics is not None:
                    row.update(extra_metrics(logpred, logref))
                rows.append(dict(model=k, sequence=name, spp=spp, **row))
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    split = json.loads(SPLIT.read_text())
    models = {k: model_case(k) for k in CASES}
    rows = measure_clips(models, split)
    with (RUN / "boiling_validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for k in CASES:
        summary[k] = {}
        for spp in (1, 4):
            group = [r for r in rows if r["model"] == k and r["spp"] == spp]
            summary[k][str(spp)] = {
                n: float(np.mean([r[n] for r in group if r[n] is not None]))
                for n in METRICS
            }
    possible = []
    for k in CASES[1:]:
        ratio = {
            n: np.array(
                [summary[k][s][n] / summary["parent"][s][n] for s in ("1", "4")]
            )
            for n in METRICS
        }
        score = float(
            0.6 * ratio["quiet_drift"].mean() + 0.4 * ratio["pair_drift"].mean()
        )
        acceptable = bool(
            max(ratio["quiet_drift"]) < 1
            and max(ratio["pair_drift"]) < 1
            and score < 0.985
            and all(
                max(ratio[n]) <= 1.02
                for n in ("changing_drift", "reveal", "edge", "color")
            )
        )
        summary[k].update(score=score, prequalified=acceptable)
        if acceptable:
            possible.append((score, k))
    with (RUN / "reflection_validation_tile3wide.csv").open() as f:
        control = list(csv.DictReader(f))
    eligible = []
    for _, k in sorted(possible):
        quality = validate(models[k], split, "boiling_hdr_" + k)
        ratios = []
        for s in ("1", "4"):
            base = np.mean([float(r["hdr_flip"]) for r in control if r["spp"] == s])
            summary[k][s]["hdr_flip"] = quality[s]["hdr_flip"]
            ratios.append(quality[s]["hdr_flip"] / base)
        if max(ratios) <= 1.01:
            eligible.append(k)
    summary["ranking"] = eligible
    (RUN / "boiling_validation.json").write_text(json.dumps(summary, indent=2))
    print("Temporal reuse validation", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
