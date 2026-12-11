"""Compare the selected correction with its frozen parent on unseen windows and test sequences."""

import argparse
import csv
import json
from pathlib import Path

import flip_evaluator
import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.preview_stage4 import encode
from temporal_denoiser.scripts.train_paired_temporal import BASE, RUN
from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.model.temporal_filter import model_from_checkpoint, reprojection, warp


def chw(a):
    a = a[..., None] if a.ndim == 2 else a
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device="cuda").permute(
        2, 0, 1
    )[None]


def hwc(t):
    return t[0].permute(1, 2, 0).contiguous().cpu().numpy()


@torch.inference_mode()
def evaluate(model, path, spp_values, split, make_video, run=RUN):
    with np.load(path, allow_pickle=False) as archive:
        guides = [
            archive[k]
            for k in ("albedo", "normal", "depth", "roughness", "motion_vectors")
        ]
        rays = archive["samples_8spp" if split == "validation" else "samples_4spp"]
        refs = archive["reference"]
    exposure = auto_exposure_for_reference(refs.astype("f4"))
    for spp in spp_values:
        accum = np.zeros((2, 6))
        counts = np.zeros(6)
        patch_errors = []
        prior_err = prior_ref = state = None
        if make_video:
            baseline_clip, candidate_clip = (np.empty_like(refs) for _ in range(2))
        for t in range(len(refs)):
            color = rays[t, :spp].mean(0, dtype=np.float32)
            frame = torch.cat([chw(color), *(chw(g[t]) for g in guides)], 1)
            if state is None:
                state = model.initial_state(frame)
            candidate, state = model(frame, state)
            baseline = state[:, 3:6]
            outputs = torch.cat((baseline, candidate))
            logref = torch.log1p(chw(refs[t]))
            err = torch.log1p(outputs) - logref
            patch_errors.append(F.avg_pool2d(err, 8, 8))
            edge = 0.5 * (
                err.diff(dim=-1).abs().mean((1, 2, 3))
                + err.diff(dim=-2).abs().mean((1, 2, 3))
            )
            accum[:, 0] += edge.cpu().numpy()
            counts[0] += 1
            if t:
                grid, inside = reprojection(frame[:, -2:])
                warped = warp(
                    torch.cat([prior_ref, prior_err.flatten(0, 1)[None]], 1), grid
                )
                change = (logref - warped[:, :3]).abs().mean(1, keepdim=True)
                valid_values = change[inside]
                if valid_values.numel():
                    # Reference-defined rapidly changing regions after geometric reprojection.
                    mask = inside & (change >= torch.quantile(valid_values, 0.9))
                    err_change = (err - warped[:, 3:].reshape_as(err)).abs()
                    accum[:, 1] += (
                        ((err_change * mask).sum((1, 2, 3)) / (3 * mask.sum()))
                        .cpu()
                        .numpy()
                    )
                    counts[1] += 1
            prior_ref, prior_err = logref, err
            if t % (4 if split == "validation" else 8) == 0:
                # Check local contrast at reference features, including sphere interiors in scene 04.
                stacked = torch.cat((logref, err))
                band = F.avg_pool2d(
                    stacked, 3, 1, 1, count_include_pad=False
                ) - F.avg_pool2d(stacked, 15, 1, 7, count_include_pad=False)
                amplitude = band.abs().mean(1, keepdim=True)
                roi = torch.ones_like(logref[:, :1], dtype=torch.bool)
                if path.name.startswith("04_glossy"):
                    rough = frame[:, 10:11]
                    roi = sum(
                        (rough - v).abs().lt(0.0005).int()
                        for v in (0.02, 0.08, 0.18, 0.40)
                    ).bool()
                if roi.any():
                    mask = roi & (
                        amplitude[:1] >= torch.quantile(amplitude[:1][roi], 0.75)
                    )
                    accum[:, 5] += (
                        ((amplitude[1:] * mask).sum((1, 2, 3)) / mask.sum())
                        .cpu()
                        .numpy()
                    )
                    counts[5] += 1
                target = refs[t].astype("f4") * exposure
                for i, out in enumerate((baseline, candidate)):
                    val = flip_evaluator.evaluate(
                        target,
                        hwc(out) * exposure,
                        "HDR",
                        inputsRGB=False,
                        applyMagma=False,
                        computeMeanError=True,
                    )[1]
                    accum[i, 2] += float(val)
                counts[2] += 1
            if make_video:
                baseline_clip[t] = np.clip(hwc(baseline), 0, 65504)
                candidate_clip[t] = np.clip(hwc(candidate), 0, 65504)
        blocks = torch.stack(patch_errors)
        for i, lag in enumerate((1, 4), 3):
            accum[:, i] = (
                (blocks[lag:] - blocks[:-lag]).abs().mean((0, 2, 3, 4)).cpu().numpy()
            )
            counts[i] = 1
        scores = accum / counts
        if not np.isfinite(scores).all():
            raise RuntimeError(f"Invalid scores for {path}")
        if make_video:
            if spp == 4:
                with np.load(Path("results/cache") / f"{path.stem}_4spp.npz") as cache:
                    fourth = ("OptiX-Temporal", cache["pred_OptiX_Temporal"])
            else:
                fourth = ("Noisy input  |  1 spp", rays[:, 0])
            video_dir = run / "previews"
            video_dir.mkdir(exist_ok=True, parents=True)
            encode(
                video_dir / f"{path.stem}_{spp}spp.mp4",
                [
                    (f"Frozen baseline  |  {spp} spp", baseline_clip),
                    (f"Paired temporal correction  |  {spp} spp", candidate_clip),
                    ("High-spp reference", refs),
                    fourth,
                ],
                exposure,
            )
        for label, values in zip(("baseline", "candidate"), scores):
            yield [path.stem, spp, label, *values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.16)
    ckpt = torch.load(args.run / "best.ckpt", map_location="cpu", weights_only=True)
    model = model_from_checkpoint(ckpt).cuda().eval()
    parent = torch.load(BASE, map_location="cpu", weights_only=True)["model"]
    assert all(
        torch.equal(v.cpu(), parent[k]) for k, v in model.base.state_dict().items()
    )
    if args.split == "validation":
        names = json.loads(SPLIT.read_text())["validation"]
        jobs = [(ROOT / "validation" / f"{n}_1.npz", (1, 4), False) for n in names]
    else:
        targets = {
            "02_fast_camera_disocclusion": (4,),
            "03_moving_light_shadows": (1, 4),
            "04_glossy_specular_reflections": (1, 4),
            "10_volumetric_fog_godrays": (1, 4),
            "11_moving_hair_strands": (4,),
        }
        jobs = [
            (p, targets[p.stem], True)
            for p in sorted(Path("data/test").glob("*.npz"))
            if p.stem in targets
        ]
    path = args.run / f"{args.split}_comparison.csv"
    with path.with_suffix(".partial").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sequence",
                "spp",
                "method",
                "gradient",
                "changing",
                "HDR-FLIP",
                "patch1",
                "patch4",
                "detail_band",
            ]
        )
        for path_in, spps, video in jobs:
            writer.writerows(
                evaluate(model, path_in, spps, args.split, video, args.run)
            )
            stream.flush()
            print(args.split, path_in.stem, flush=True)
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    main()
