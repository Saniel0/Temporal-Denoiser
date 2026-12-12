"""Score actual 1080p reconstructions at pose 59 after twelve frames of native history."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.evaluate import (
    GUIDES,
    RUN,
    native_contrast,
    tensor,
)
from temporal_denoiser.runs.hybrid2ms01.model import load_model, luma
from temporal_denoiser.runs.hybrid2ms01.native_evidence import SCENES
from temporal_denoiser.runs.hybrid2ms01.noise import NOISE_FIELDS, noise_terms
from temporal_denoiser.runs.hybrid2ms01.sharpness import edge_metrics


def display(img, exposure):
    return np.rint(255 * hdr_to_srgb(img, exposure)).astype("u1")


def resolved_crop(ref_srgb, size):
    # Pick structure that survives modest spatial averaging. Raw gradients can select
    # a bright but textureless region with high Monte Carlo variance even at 1024 spp.
    h, w = ref_srgb.shape[:2]
    pooled = Image.fromarray(ref_srgb).resize((w // 4, h // 4), Image.Resampling.BOX)
    guides = [
        np.asarray(pooled.filter(ImageFilter.GaussianBlur(r)), dtype="f4")
        for r in (0.8, 2.0)
    ]
    scores = []
    for y in range(32, h - size, 32):
        for x in range(32, w - size, 32):
            score = 0.0
            for guide in guides:
                patch = guide[y // 4 : (y + size) // 4, x // 4 : (x + size) // 4]
                dx = np.abs(np.diff(patch, axis=1)).mean()
                dy = np.abs(np.diff(patch, axis=0)).mean()
                score += dx + dy + min(dx, dy)
            scores.append((score, y, x))
    return max(scores)[1:]


def flat_crop(ref, rays, size):
    def blocks(a):
        h, w = a.shape[:2]
        return a.reshape(h // 8, 8, w // 8, 8, 3).mean((1, 3))

    scale = max(ref.mean(), 1.0e-6)
    r = np.log1p(blocks(ref) / scale)
    difference = abs(
        np.log1p(blocks(rays[0].astype("f4")) / scale)
        - np.log1p(blocks(rays[3].astype("f4")) / scale)
    ).mean(-1)
    scores = []
    for y in range(32, ref.shape[0] - size, 32):
        for x in range(32, ref.shape[1] - size, 32):
            a = slice(y // 8, (y + size) // 8)
            b = slice(x // 8, (x + size) // 8)
            p = r[a, b]
            energy = abs(np.diff(p, axis=0)).mean() + abs(np.diff(p, axis=1)).mean()
            scores.append((difference[a, b].mean() / (0.08 + energy), y, x))
    return max(scores)[1:]


def repeat_contrast(pred, a, b):
    # Cross-power between independently rendered references estimates spatial signal
    # energy without treating Monte Carlo fluctuations as recoverable image detail.
    from torch.nn.functional import avg_pool2d

    all_y = torch.cat([luma(z) for z in (pred, a, b)], dim=1)
    low3 = avg_pool2d(all_y, 3, 1, 1, count_include_pad=False)
    low7 = avg_pool2d(all_y, 7, 1, 3, count_include_pad=False)
    stats = {}
    for k, band in (("native", all_y - low3), ("mid", low3 - low7)):
        p, ra, rb = band.unbind(1)
        signal = (ra * rb).mean()
        total = (ra.square().mean() + rb.square().mean()) / 2
        stats[k + "_reference_agreement"] = float(signal / total.clamp_min(1.0e-12))
        stats[k + "_repeat_contrast"] = (
            float((p * (ra + rb)).mean() / (2 * signal)) if signal > 0 else None
        )
    return stats


@torch.inference_mode()
def main(args):
    side = 192
    models = {} if args.hybrids_only else {"ReLAX": None}
    models.update(
        {
            "Previous hybrid": load_model(args.parent, half=True),
            "Selected hybrid": load_model(args.weights, half=True),
            "Alternate hybrid": load_model(args.alternate, half=True),
        }
    )
    if args.extra:
        models["Additional hybrid"] = load_model(args.extra, half=True)
    if not args.hybrids_only:
        models["DaND"] = Stage4Denoiser(
            "temporal_denoiser/runs/precision01/fp16.pt", "cuda"
        ).model
    names = [*models, "Reference"]
    sheets = {
        mode: Image.new("RGB", (len(names) * side, 36 + 4 * (side + 28)), "#182128")
        for mode in ("detail", "mottle")
    }
    font = ImageFont.load_default(size=16)
    labels = {
        "Previous hybrid": args.parent.stem.removeprefix("memory_"),
        "Reference": "2,048-spp reference" if args.replicate else "1,024-spp reference",
        "Selected hybrid": args.weights.stem.removeprefix("memory_"),
        "Alternate hybrid": args.alternate.stem.removeprefix("memory_"),
    }
    if args.extra:
        labels["Additional hybrid"] = args.extra.stem.removeprefix("memory_")
    for sheet in sheets.values():
        for i, k in enumerate(names):
            ImageDraw.Draw(sheet).text(
                (i * side + 5, 9), labels.get(k, k), fill="white", font=font
            )
    rows = []
    for j, (key, scene) in enumerate(SCENES.items()):
        with np.load(args.directory / f"nis-memory-reference-{key}.npz") as f:
            assert int(f["reference_spp"]) == 1024 and int(f["pose"]) == 59
            ref = f["reference"].astype("f4")
            meta = {k: f[k] for k in ("instance_id", "c2w", "x_fov")}
        ref_b = None
        if args.replicate:
            with np.load(args.directory / f"nis-memory-replicate-{key}.npz") as f:
                assert int(f["reference_spp"]) == 1024 and int(f["pose"]) == 59
                ref_b = f["reference"].astype("f4")
        with np.load(args.directory / f"nis-hybrid2ms01-{key}.npz") as f:
            rays = f["samples_4spp"]
            guides = {k: f[k].astype("f4", copy=False) for k in GUIDES}
        visual_ref = (ref + ref_b) * 0.5 if ref_b is not None else ref
        exposure = auto_exposure_for_reference(visual_ref)
        ref_tensor = tensor(ref[None], "cuda")
        scale = frame_scale(ref_tensor)
        logref = (ref_tensor / scale).log1p()

        logref_b = (
            (tensor(ref_b[None], "cuda") / scale).log1p() if ref_b is not None else None
        )
        crops = {
            "detail": resolved_crop(display(visual_ref, exposure), side),
            "mottle": flat_crop(visual_ref, rays[-1], side),
        }
        for s, spp in enumerate((1, 4)):
            rgb = rays[:, :spp].mean(1, dtype="f4")
            renders = {"Reference": display(visual_ref, exposure)}
            for name, m in models.items():
                if m is None:
                    result = NRDRelaxDenoiser().denoise_sequence(
                        {**guides, **meta, "color": rgb}
                    )
                    pred = tensor(result[-1:], "cuda")
                    del result
                else:
                    state = None
                    for t in range(len(rgb)):
                        inputs = [
                            tensor(v[t : t + 1], "cuda")
                            for v in (rgb, *guides.values())
                        ]
                        if name == "DaND":
                            packed = torch.cat(inputs, 1)
                            if state is None:
                                state = m.initial_state(packed)
                            pred, state = m(packed, state)
                        else:
                            if state is None:
                                state = m.empty_state(inputs[0])
                            pred, state = m(*inputs, state)
                    del state
                assert torch.isfinite(pred).all()
                pred = pred.clamp(0, 65504).half().float()
                lp = (pred / scale).log1p()
                row = {
                    "scene": scene,
                    "spp": spp,
                    "model": name,
                    **edge_metrics(lp[None], logref),
                    **native_contrast(lp, logref),
                }
                row.update(
                    {
                        k: v
                        for k, v in zip(
                            NOISE_FIELDS,
                            noise_terms(lp[None], logref).tolist(),
                            strict=True,
                        )
                        if k != "seed_noise"
                    }
                )
                if logref_b is not None:
                    row.update(repeat_contrast(lp, logref, logref_b))
                rows.append(row)
                renders[name] = display(
                    pred[0].permute(1, 2, 0).cpu().numpy(), exposure
                )
            for mode, sheet in sheets.items():
                y, x = crops[mode]
                top = 36 + (j * 2 + s) * (side + 28)
                ImageDraw.Draw(sheet).text(
                    (5, top + 3),
                    f"{scene.replace('_', ' ')}   {spp} spp   1920 × 1080   Pose 59   ({x}, {y})",
                    fill="white",
                    font=font,
                )
                for col, label in enumerate(names):
                    sheet.paste(
                        Image.fromarray(renders[label][y : y + side, x : x + side]),
                        (side * col, top + 28),
                    )
        print("scored native pose 59", key, flush=True)
    for mode, sheet in sheets.items():
        sheet.save(RUN / f"{args.prefix}_{mode}.png")
    with (RUN / f"{args.prefix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("alternate", type=Path)
    p.add_argument("--directory", type=Path, default=Path("/tmp"))
    p.add_argument("--extra", type=Path)
    p.add_argument("--parent", type=Path, default=RUN / "noise_core_528.pt")
    p.add_argument(
        "--hybrids-only",
        action="store_true",
        help="Quick native-resolution checkpoint preview",
    )
    p.add_argument("--prefix", default="memory_1080p")
    p.add_argument(
        "--replicate",
        action="store_true",
        help="Use the second 1,024-spp render for reference cross-power and the 2,048-spp preview",
    )
    main(p.parse_args())
