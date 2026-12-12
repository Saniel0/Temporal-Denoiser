"""Screen low-cost edge reconstruction and temporal gain stabilization against reference edges."""

import csv
import json

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.runs.hybrid2ms01.boiling import METRICS, PARENT, measure_clips
from temporal_denoiser.runs.hybrid2ms01.model import HybridFilter
from temporal_denoiser.runs.hybrid2ms01.train import RUN, SPLIT, snapshot, validate

# Key, model topology, kernel-temperature multiplier, center-logit offset, albedo-logit offset.
EXPERIMENTS = (
    ("parent", "tile3wide", 1, 0, 0),
    ("kernel", "tile3wide", 1.25, 0.25, 0),
    ("material", "tile3wide", 1, 0, 0.7),
    ("boost", "tile3wide_boost", 1, 0, 0),
    ("gain", "gain_smooth", 1, 0, 0),
    ("gain_kernel", "gain_smooth", 1.2, 0.2, 0.4),
    ("gain_boost", "gain_smooth_boost", 1, 0, 0),
    ("gain_material", "gain_smooth", 1, 0, 0.7),
)


def edge_metrics(logpred, logref):
    # Mild spatial smoothing gives structured edges more weight than isolated reference paths.
    # Use the same filter on prediction and reference. Score signed contrast, including polarity.
    def smooth(x):
        x = x.mean(1, keepdim=True)
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)

    target = smooth(logref)
    pred = smooth(logpred.flatten(0, 1)).unflatten(0, logpred.shape[:2])
    total = target.new_zeros(4)
    for axis in (-1, -2):
        ref_grad = target.diff(dim=axis)
        threshold = torch.quantile(ref_grad.abs().flatten(1), 0.90, dim=1)[
            :, None, None, None
        ].clamp_min(0.025)
        mask = ref_grad.abs() >= threshold
        p = pred.diff(dim=axis)
        total = total + torch.stack(
            (
                ((p - ref_grad).abs() * mask).mean(0).sum(),
                mask.sum(),
                (p * ref_grad * mask).mean(0).sum(),
                (ref_grad.square() * mask).sum(),
            )
        )
    return {
        "strong_edge": float(total[0] / total[1].clamp_min(1)),
        "contrast_transfer": float(total[2] / total[3].clamp_min(1e-8)),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    split = json.loads(SPLIT.read_text())
    d = torch.load(PARENT, map_location="cpu", weights_only=True)
    models = {}
    for name, topology, temp, center, material in EXPERIMENTS:
        m = HybridFilter(topology)
        m.load_state_dict(d["weights"])
        m.head.weight[1:10].mul_(temp)
        m.head.bias[1:10].mul_(temp)
        m.head.bias[5].add_(center)
        m.head.bias[13].add_(material)
        if name != "parent":
            snapshot(m, RUN / f"sharpness_{name}.pt", d["step"])
        models[name] = m.cuda().half().eval()
    rows = measure_clips(models, split, edge_metrics)
    with (RUN / "sharpness_validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for k in models:
        summary[k] = {}
        for spp in (1, 4):
            g = [r for r in rows if r["model"] == k and r["spp"] == spp]
            summary[k][str(spp)] = {
                n: float(np.mean([r[n] for r in g if r[n] is not None]))
                for n in (*METRICS, "strong_edge", "contrast_transfer")
            }
    shortlist = []
    for k in models:
        if k == "parent":
            continue
        ratio = {
            n: np.array(
                [summary[k][s][n] / summary["parent"][s][n] for s in ("1", "4")]
            )
            for n in (*METRICS, "strong_edge")
        }
        transfer_gain = np.mean(
            [
                abs(1 - summary["parent"][s]["contrast_transfer"])
                - abs(1 - summary[k][s]["contrast_transfer"])
                for s in ("1", "4")
            ]
        )
        guard = all(
            max(ratio[n]) <= 1.02
            for n in (
                "quiet_drift",
                "pair_drift",
                "changing_drift",
                "reveal",
                "color",
                "edge",
            )
        )
        sharper = (
            ratio["strong_edge"].mean() < 1
            and max(ratio["strong_edge"]) <= 1.005
            and transfer_gain > 0
        )
        steadier = (
            max(ratio["quiet_drift"]) < 1
            and max(ratio["pair_drift"]) < 1
            and (0.6 * ratio["quiet_drift"].mean() + 0.4 * ratio["pair_drift"].mean())
            < 0.985
            and max(ratio["strong_edge"]) <= 1.005
        )
        score = float(
            sum(
                w * ratio[n].mean()
                for n, w in (
                    ("strong_edge", 0.4),
                    ("quiet_drift", 0.22),
                    ("pair_drift", 0.16),
                    ("changing_drift", 0.12),
                    ("color", 0.1),
                )
            )
        )
        summary[k].update(
            score=score,
            sharper=bool(sharper),
            steadier=bool(steadier),
            guard=bool(guard),
        )
        if guard and (sharper or steadier) and score < 1:
            shortlist.append((score, k))
    with (RUN / "reflection_validation_tile3wide.csv").open() as f:
        old = list(csv.DictReader(f))
    ranking = []
    for _, k in sorted(shortlist):
        q = validate(models[k], split, "sharpness_hdr_" + k)
        rel = []
        for s in ("1", "4"):
            summary[k][s]["hdr_flip"] = q[s]["hdr_flip"]
            rel.append(
                q[s]["hdr_flip"]
                / np.mean([float(r["hdr_flip"]) for r in old if r["spp"] == s])
            )
        if max(rel) <= 1.01:
            ranking.append(k)
    summary["ranking"] = ranking
    (RUN / "sharpness_validation.json").write_text(json.dumps(summary, indent=2))
    print("Sharpness and stability validation order", ranking, flush=True)


if __name__ == "__main__":
    main()
