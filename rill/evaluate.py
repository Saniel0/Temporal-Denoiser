"""Full 1-spp sequence comparisons, including vacated-edge and quiet-patch diagnostics."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from rill.controls import checked_cache
from rill.layers import GUIDES
from rill.model import load
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.boiling import drift_metrics, tracks
from temporal_denoiser.runs.hybrid2ms01.evaluate import native_contrast, tensor
from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms
from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics


def smooth(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def trail_projection(pred, ref, dis):
    """Signed fraction of two-frame-old contrast at recently revealed, now flat pixels."""
    y = ref.mean(1, keepdim=True)
    s = smooth(y, 3)
    span = F.max_pool2d(y, 5, 1, 2) + F.max_pool2d(-y, 5, 1, 2)
    old = s[:-2] - s[2:]
    mask = (
        (dis[1:-1] | dis[2:])
        & (span[:-2] > 0.20)
        & (span[2:] < 0.08)
        & (old.abs() > 0.18)
    )
    e = smooth(pred.mean(1, keepdim=True), 3)[2:] - s[2:]
    count = int(mask.sum())
    if count < 128:
        return {"trail": None, "trail_samples": count}
    return {
        "trail": float((e * old * mask).sum() / (old.square() * mask).sum()),
        "trail_samples": count,
    }


def quiet_pulses(p, r, flow, dis):
    """P95 absolute 8x8 patch residual changes on quiet, aligned tracks."""

    def patches(a):
        return F.avg_pool2d(a, 8, 8)

    grid, inside = reprojection(patches(flow[1:]) / 8)

    def change(a):
        a = patches(a.mean(1, True))
        return a[1:] - warp(a[:-1], grid)

    truth = change(r)
    mask = (truth.abs() < 0.015) & inside & (patches(dis[1:].float()) < 0.05)
    sample = (change(p) - truth).abs()[mask]
    return float(torch.quantile(sample, 0.95)) if sample.numel() else None


def stats(pred, ref, flow, dis):
    unit = frame_scale(ref[:1]).clamp_min(1.0e-8)
    r, p = (torch.log1p(x / unit) for x in (ref, pred))
    err = pred.log1p() - ref.log1p()
    grid, _ = reprojection(flow[1:])
    ok = ~dis[1:]
    delta = (err[1:] - warp(err[:-1], grid)).abs()
    t = float((delta * ok).sum() / (3 * ok.sum()).clamp_min(1))
    noise = [
        noise_terms(p[None, i : i + 12], r[i : i + 12]) for i in range(0, len(p), 12)
    ]
    metrics = dict(zip(NOISE_FIELDS, torch.stack(noise).mean(0).tolist()))
    del metrics["seed_noise"]
    drift = drift_metrics(p[None], tracks(r, flow, dis))
    return dict(
        tWarp_gt=t,
        tFlicker=float(err.diff(n=2, dim=0).abs().mean()),
        log_l1=float(err.abs().mean()),
        **edge_metrics(p[None], r),
        **native_contrast(p, r),
        **metrics,
        quiet_drift=drift["quiet_drift"],
        changing_drift=drift["changing_drift"],
        pulse95=quiet_pulses(p, r, flow, dis),
        **trail_projection(p, r, dis),
    )


@torch.inference_mode()
def sequence_frames(net, frames):
    """Run a camera shot from a cold start with either resident or streamed inputs."""
    state = None
    for frame in frames:
        if state is None:
            state = net.empty_state(frame[0])
        rgb, state = net(*frame, state)
        yield rgb
    if state is None or not torch.isfinite(state).all():
        raise FloatingPointError("Empty clip or non-finite recurrent state")


@torch.inference_mode()
def predict(net, seq):
    inputs = [tensor(seq[k], "cuda") for k in ("color", *GUIDES)]
    frames = zip(*(x.split(1) for x in inputs), strict=True)
    rgb = torch.cat(list(sequence_frames(net, frames)))
    if not torch.isfinite(rgb).all():
        raise FloatingPointError("Non-finite RGB")
    return rgb.clamp(0, 65504).half().float()


@torch.inference_mode()
def main(args):
    model = load(args.weights, "cuda", True)
    with args.out.open("w") as stream:
        writer = None
        for i in args.scenes:
            path = next(args.cache.glob(f"{i:02d}_*.npz"))
            with checked_cache(path) as a:
                seq = {k: a[k] for k in a.files}
            r = tensor(seq["reference"], "cuda")
            flow = tensor(seq["motion_vectors"], "cuda")
            dis = torch.as_tensor(seq["disocclusion"], device="cuda")[:, None]
            y = predict(model, seq)
            for name in ("Rill", "RR", "ReLAX"):
                p = y if name == "Rill" else tensor(seq[name], "cuda")
                row = dict(scene=path.stem, model=name, **stats(p, r, flow, dis))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(
                    i,
                    name,
                    *[
                        round(row[k], 5) if row[k] is not None else None
                        for k in (
                            "flat_mottle",
                            "contrast_transfer",
                            "pulse95",
                            "trail",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--scenes", nargs="+", type=int, default=list(range(1, 17)))
    main(p.parse_args())
