"""Matched full-sequence quality on the 16 test scenes with reference HDR-FLIP every 8 frames."""

import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection, warp
from temporal_denoiser.runs.hybrid2ms01.model import load_model
from temporal_denoiser.runs.latency2ms_scout01.latency_probe import Probe, up
from temporal_denoiser.scripts.evaluate_fast_detail import artifact_errors, previews

RUN = Path(__file__).parent
CACHED = Path("results/cache/comparison_predictions")
CONTROLS = ("DaND-fast", "NRD-RELAX-Archive")
EXTRA_LABELS = ("hybrid-alternate", "hybrid-native")
GUIDES = ("albedo", "normal", "depth", "roughness", "motion_vectors")


def tensor(image, device):
    if image.ndim == 3:
        image = image[..., None]
    return torch.as_tensor(image, device=device, dtype=torch.float32).permute(
        0, 3, 1, 2
    )


def cached(scene, name, spp):
    with np.load(CACHED / name / f"{scene.stem}_{spp}spp.npz") as f:
        paths = [scene]
        if name == "NRD-RELAX-Archive":
            binary = Path("third_party/NRD/_Bin/relax")
            paths.extend(
                (
                    binary,
                    Path("src/baselines/nrd_relax.py"),
                    binary.with_name("libNRD.so"),
                )
            )
        signature = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
        if not np.array_equal(f["signature"][: len(paths)], signature):
            raise RuntimeError(f"Stale {name} cache for {scene.stem}")
        return f["prediction"]


def seed_disagreement(model, rays, guides, logpred, ref, scale):
    """Compare two complete 1-spp histories using disjoint rays from the test archive."""
    from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms

    second = tensor(rays[:, 1], ref.device)
    history = model.empty_state(second[:1])
    total = ref.new_zeros(())
    for first in range(0, len(ref), 12):
        outputs = []
        end = min(first + 12, len(ref))
        for i in range(first, end):
            rgb, history = model(
                second[i : i + 1], *(g[i : i + 1] for g in guides), history
            )
            outputs.append(rgb)
        other = torch.cat(outputs).clamp(0, 65504).half().float()
        views = torch.cat((logpred[:, first:end], (other / scale).log1p()[None]), dim=0)
        score = noise_terms(views, ref[first:end])[NOISE_FIELDS.index("seed_noise")]
        total += (end - first) * score
    return (total / len(ref)).item()


def native_contrast(pred, ref):
    """Reference-projected contrast in two image bands, accumulated over the clip."""
    from torch.nn.functional import avg_pool2d

    from temporal_denoiser.runs.hybrid2ms01.model import luma

    dots = ref.new_zeros(2)
    energy = torch.zeros_like(dots)
    for i in range(0, len(ref), 12):
        # Both inputs already use the identical scene-normalized log transform.
        y = torch.cat((luma(pred[i : i + 12]), luma(ref[i : i + 12])), dim=1)
        low3 = avg_pool2d(y, 3, 1, 1, count_include_pad=False)
        low7 = avg_pool2d(y, 7, 1, 3, count_include_pad=False)
        for j, band in enumerate((y - low3, low3 - low7)):
            output, target = band[:, 0], band[:, 1]
            dots[j] += (output * target).sum()
            energy[j] += target.square().sum()
    return dict(
        zip(
            ("native_contrast", "mid_contrast"),
            (dots / energy.clamp_min(1e-8)).tolist(),
            strict=True,
        )
    )


def relax_sequence(scene, radiance, frames=slice(None)):
    from src.baselines.nrd_relax import NRDRelaxDenoiser

    with np.load(scene) as archive:
        seq = {
            key: archive[key][frames].astype("f4", copy=False)
            for key in (
                "albedo",
                "normal",
                "depth",
                "roughness",
                "motion_vectors",
                "c2w",
            )
        }
        seq["instance_id"] = archive["instance_id"][frames]
        seq["x_fov"] = float(archive["x_fov"].item())
    seq["color"] = radiance.astype("f4", copy=False)
    return NRDRelaxDenoiser().denoise_sequence(seq)


def relax_seed_noise(scene, rays, logpred, ref, scale):
    from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms

    other = relax_sequence(scene, rays[:, 1])
    total = ref.new_zeros(())
    for i in range(0, len(ref), 12):
        other_rgb = tensor(other[i : i + 12], ref.device).clamp(0, 65504).half().float()
        views = torch.cat(
            (logpred[:, i : i + 12], (other_rgb / scale).log1p()[None]), 0
        )
        total += (
            len(other_rgb)
            * noise_terms(views, ref[i : i + 12])[NOISE_FIELDS.index("seed_noise")]
        )
    return float(total / len(ref))


@torch.inference_mode()
def evaluate_scene(job):
    import flip_evaluator

    (
        scene,
        checkpoint,
        compare,
        video_dir,
        refine_from,
        boiling,
        noise,
        memory,
        alternate,
    ) = job
    device = "cuda" if checkpoint else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    with np.load(scene) as f:
        ref_np = f["reference"].astype("f4")
        ref = tensor(ref_np, device)
        flow = tensor(f["motion_vectors"], device)
        dis = torch.as_tensor(f["disocclusion"], device=device)[:, None]
        valid = ~dis[1:]
        ids = torch.as_tensor(f["instance_id"].astype("i4"), device=device)
        if checkpoint:
            guides = [tensor(f[key], device) for key in GUIDES[:-1]] + [flow]
            rays = f["samples_4spp"]
    exposure = auto_exposure_for_reference(ref_np)
    logref = ref.log1p()
    unit = frame_scale(ref[:1]).clamp_min(1e-8)
    normalized = (ref / unit).log1p()
    grid, _ = reprojection(flow[1:])
    models = {}
    if checkpoint:
        models = {
            "fixed": Probe(2).cuda().eval(),
            "hybrid": load_model(checkpoint, half=True),
        }
    if compare:
        models = {
            "NRD-RELAX-Archive": None,
            "hybrid": models["hybrid"],
            "DaND": Stage4Denoiser(
                "temporal_denoiser/runs/precision01/fp16.pt", device
            ).model,
        }
    known = {}
    if refine_from:
        from temporal_denoiser.runs.hybrid2ms01.reflections import glossy_mask, terms

        measured = load_model(refine_from, half=True)
        old_label, new_label = "hybrid", "hybrid-reflection"
        if boiling:
            old_label, new_label = "hybrid-reflection", "hybrid-stability"
        if noise:
            old_label, new_label = "hybrid-stability", "hybrid-noise"
        if memory:
            old_label, new_label = "hybrid-noise", "hybrid-memory"
        models = {
            **({"NRD-RELAX-Archive": None} if compare else {}),
            old_label: measured,
            new_label: models["hybrid"],
            **{
                name: load_model(path, half=True)
                for name, path in zip(EXTRA_LABELS, alternate or ())
            },
            **({"DaND": models["DaND"]} if compare else {}),
        }
        # The original checkpoint and controls were scored on the same frames. Reuse
        # their global scores and compute fresh glossy-surface errors from their RGB.
        if (
            Path(refine_from).resolve()
            == (RUN / "extended_tile3wide_best.pt").resolve()
        ):
            with (RUN / "test_quality.csv").open() as file:
                known = {
                    (r["model"], int(r["spp"])): r
                    for r in csv.DictReader(file)
                    if r["scene"] == scene.stem
                }
        glossy = glossy_mask(guides[2][None], guides[3][None])
        if boiling:
            from temporal_denoiser.runs.hybrid2ms01.boiling import (
                drift_metrics,
                other_metrics,
                tracks,
            )
            from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics

            trajectory = tracks(normalized, flow, dis)
            if noise:
                from temporal_denoiser.runs.hybrid2ms01.noise import (
                    NOISE_FIELDS,
                    noise_terms,
                )

                anchor, prior_scores = (
                    ("noise_core_528.pt", "noise_test.csv")
                    if memory
                    else ("sharpness_gain_kernel.pt", "sharpness_test.csv")
                )
                if Path(refine_from).resolve() != (RUN / anchor).resolve():
                    raise ValueError(
                        f"Evaluation expects preceding checkpoint {anchor}"
                    )
                with (RUN / prior_scores).open() as source:
                    known = {
                        (r["model"], int(r["spp"])): r
                        for r in csv.DictReader(source)
                        if r["scene"] == scene.stem
                        and r["model"] in (old_label, "DaND", "NRD-RELAX-Archive")
                    }
            if (
                Path(refine_from).resolve()
                == (RUN / "reflection_tile3wide.pt").resolve()
            ):
                for file, labels in (
                    ("test_quality.csv", {"NRD-RELAX-Archive", "DaND"}),
                    ("refinement_test.csv", {"hybrid-reflection"}),
                ):
                    with (RUN / file).open() as source:
                        known.update(
                            {
                                (r["model"], int(r["spp"])): r
                                for r in csv.DictReader(source)
                                if r["scene"] == scene.stem and r["model"] in labels
                            }
                        )
    rows = []
    for spp in (1, 4):
        panels = {}
        if checkpoint:
            rgb = tensor(rays[:, :spp].mean(1, dtype="f4"), device)
        for label in models if checkpoint else CONTROLS:
            if label in CONTROLS:
                pred = tensor(cached(scene, label, spp), device)
            else:
                m = models[label]
                state = None
                predictions = []
                for i in range(len(rgb)):
                    parts = (rgb[i : i + 1], *(g[i : i + 1] for g in guides))
                    if label == "DaND":
                        frame = torch.cat(parts, 1)
                        if state is None:
                            state = m.initial_state(frame)
                        out, state = m(frame, state)
                    else:
                        if state is None:
                            state = m.empty_state(parts[0])
                        out, state = m(*parts, state)
                    predictions.append(up(state[:, :3]) if label == "fixed" else out)
                pred = torch.cat(predictions, 0)
                assert torch.isfinite(pred).all() and torch.isfinite(state).all()
                # Match the FP16 storage of the two cached benchmark controls.
                pred = pred.clamp(0, 65504).half().float()
            assert torch.isfinite(pred).all()
            if video_dir:
                video_label = label
                if memory:
                    weights_for = {
                        old_label: refine_from,
                        new_label: checkpoint,
                        **dict(zip(EXTRA_LABELS, alternate or ())),
                    }
                    if label in weights_for:
                        video_label = Path(weights_for[label]).stem.removeprefix(
                            "memory_"
                        )
                panels[video_label] = pred.permute(0, 2, 3, 1).half().cpu().numpy()
            region = {}
            if refine_from:
                v = terms(((pred / unit).log1p() - normalized)[None], glossy).tolist()
                region = {
                    "glossy_coverage": glossy.float().mean().item(),
                    "glossy_color": v[0],
                    "glossy_gradient": v[1],
                    "glossy_flicker": v[2],
                }
                if boiling:
                    logpred = (pred / unit).log1p()[None]
                    if not noise or (label, spp) not in known:
                        region.update(edge_metrics(logpred, normalized))
                        drift = drift_metrics(logpred, trajectory)
                        region.update(
                            quiet_drift=drift["quiet_drift"],
                            changing_drift=drift["changing_drift"],
                            reveal=other_metrics(logpred, normalized, dis, guides[2])[
                                "reveal"
                            ],
                        )
                    if memory:
                        region.update(native_contrast(logpred[0], normalized))
                    if memory and label == "NRD-RELAX-Archive" and spp == 1:
                        region["seed_noise"] = relax_seed_noise(
                            scene, rays, logpred, normalized, unit
                        )
                    if noise and (not memory or (label, spp) not in known):
                        blocks = []
                        for start in range(0, len(pred), 12):
                            r = normalized[start : start + 12]
                            blocks.append(
                                noise_terms(logpred[:, start : start + 12], r) * len(r)
                            )
                        vals = torch.stack(blocks).sum(0).div(len(pred)).tolist()
                        region.update(
                            {
                                k: v
                                for k, v in zip(NOISE_FIELDS, vals, strict=True)
                                if k != "seed_noise"
                            }
                        )
                        region["seed_noise"] = (
                            seed_disagreement(
                                models[label], rays, guides, logpred, normalized, unit
                            )
                            if spp == 1
                            and label in (old_label, new_label, *EXTRA_LABELS)
                            else ""
                        )
                if (label, spp) in known:
                    rows.append({**known[(label, spp)], **region})
                    continue
            e = pred.log1p() - logref
            warp_error = (e[1:] - warp(e[:-1], grid)).abs()
            edge, flash = artifact_errors(
                (pred / unit).log1p() - normalized, normalized, ids
            )
            test = pred[::8].permute(0, 2, 3, 1).contiguous().cpu().numpy()
            flips = [
                flip_evaluator.evaluate(
                    ref_np[i * 8] * exposure,
                    img * exposure,
                    "HDR",
                    inputsRGB=False,
                    applyMagma=False,
                    computeMeanError=True,
                )[1]
                for i, img in enumerate(test)
            ]
            rows.append(
                {
                    "scene": scene.stem,
                    "spp": spp,
                    "model": label,
                    "hdr_flip": float(np.mean(flips)),
                    "log_l1": e.abs().mean().item(),
                    "tWarp_gt": (
                        (warp_error * valid).sum() / (3 * valid.sum()).clamp_min(1)
                    ).item(),
                    "tFlicker": e.diff(n=2, dim=0).abs().mean().item(),
                    "object_edge": edge,
                    "quiet_flash": flash,
                    **region,
                }
            )
        if video_dir:
            panels["Reference"] = ref_np
            previews(Path(video_dir), scene.stem, spp, panels, exposure)
    return rows


def main(args):
    scenes = sorted(Path("data/test").glob("*.npz"))
    assert len(scenes) == 16
    output = RUN / args.out
    rows = []
    if output.is_file():
        with output.open() as f:
            rows = list(csv.DictReader(f))
    done = {r["scene"] for r in rows}
    if args.scenes:
        selected = {int(n) for n in args.scenes}
        scenes = [s for s in scenes if int(s.stem[:2]) in selected]
        if len(scenes) != len(selected):
            raise ValueError("Unknown scene number")
    if args.compare and not args.weights:
        raise ValueError("Supply the selected hybrid checkpoint for comparison")
    if len(args.alternate or ()) > len(EXTRA_LABELS):
        raise ValueError("Supply at most two comparison checkpoints")
    if args.alternate and not (args.memory and args.refine_from and args.compare):
        raise ValueError("An alternate is supported for matched memory comparisons")
    jobs = [
        (
            s,
            args.weights,
            args.compare,
            args.video_dir,
            args.refine_from,
            args.boiling or args.noise or args.memory,
            args.noise or args.memory,
            args.memory,
            args.alternate,
        )
        for s in scenes
        if s.stem not in done
    ]

    def save(groups):
        for result in groups:
            rows.extend(result)
            temp = output.with_suffix(".partial")
            with temp.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(output)
            print("scored", result[0]["scene"], flush=True)

    workers = args.workers or (1 if args.weights else 3)
    if workers == 1:
        save(map(evaluate_scene, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            save(pool.map(evaluate_scene, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights")
    p.add_argument(
        "--alternate",
        nargs="+",
        help="Additional held-out-selected hybrid for the quality/latency comparison",
    )
    p.add_argument(
        "--memory",
        action="store_true",
        help="Measure native detail, change response and seed noise against ReLAX",
    )
    p.add_argument(
        "--noise",
        action="store_true",
        help="Compare residual grain and mottling with the sharpness checkpoint",
    )
    p.add_argument(
        "--boiling",
        action="store_true",
        help="Measure 4-, 8- and 12-frame patch drift against the previous refinement",
    )
    p.add_argument(
        "--refine-from",
        help="Compare the supplied prior hybrid checkpoint with --weights",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int)
    p.add_argument("--scenes", nargs="+", type=int)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Score RELAX, hybrid and released full-size DaND together",
    )
    p.add_argument(
        "--video-dir", help="Write labeled sequence comparisons for the selected scenes"
    )
    main(p.parse_args())
