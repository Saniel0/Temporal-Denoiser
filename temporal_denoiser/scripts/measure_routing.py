"""Measure DaND's output mixture. Run in an isolated process, from the project root."""

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.inference import Stage4Denoiser

OUT = Path("results/cache/dand_routing")
MODES = ("full", "omit_kernel", "omit_oidn", "omit_reuse")
LERP = torch.lerp


def run(model, frame, state, mode):
    # Three pyramid blends, identity, spatial fusion, previous-output reuse.
    # Only override the final blend coefficients, keeping all evidence intact.
    calls = []

    def mix(a, b, weight):
        i = len(calls)
        calls.append((a, b, weight))
        if i == 4 and mode in ("omit_kernel", "omit_oidn"):
            return b if mode == "omit_kernel" else a
        if i == 5 and mode == "omit_reuse":
            return a
        return LERP(a, b, weight)

    with patch.object(torch, "lerp", mix):
        out, new = model(frame, state)
    assert len(calls) == 6
    if mode != "full":
        return out, new, None
    kernel, prior, w = calls[4]
    _, old, r = calls[5]
    weights = torch.cat([(1 - r) * w, (1 - r) * (1 - w), r], 1)
    reconstructed = weights[:, :1] * prior + weights[:, 1:2] * kernel + r * old
    torch.testing.assert_close(reconstructed, out, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(r[:, 0]))
    return out, new, (weights, calls[3][2], w)


def display(x, exposure):
    x = x.clamp_min(0) * exposure
    s = (x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0, 1)
    return 255 * torch.where(s <= 0.0031308, 12.92 * s, 1.055 * s.pow(1 / 2.4) - 0.055)


def tensor(x):
    return torch.as_tensor(x, device="cuda").permute(2, 0, 1)[None].float()


@torch.inference_mode()
def measure(scene, model, spp):
    path = next(Path("data/test").glob(f"{scene}_*.npz"))
    seq = load_sequence_npz(path, spp=spp)
    with np.load(path) as a:
        exp = (
            float(a["comparison_exposure"].item())
            if "comparison_exposure" in a
            else auto_exposure_for_reference(seq["reference"])
        )
    states, prev, rows = {}, [], []
    for t, target in enumerate(seq["reference"]):
        parts = [
            seq[k][t]
            for k in (
                "color",
                "albedo",
                "normal",
                "depth",
                "roughness",
                "motion_vectors",
            )
        ]
        x = tensor(
            np.concatenate([v[..., None] if v.ndim == 2 else v for v in parts], axis=-1)
        )
        images = [display(tensor(target), exp)]
        for mode in MODES:
            state = states.get(mode)
            if state is None:
                state = model.initial_state(x)
            pred, states[mode], details = run(model, x, state, mode)
            if mode == "full":
                weights, identity, spatial_w = details
                if t in (0, 32, 79):
                    base, hist = model(x, state)
                    torch.testing.assert_close(base, pred, rtol=0, atol=0)
                    torch.testing.assert_close(hist, states[mode], rtol=0, atol=0)
            images.append(display(pred, exp))
        stack = torch.cat(images)
        assert torch.isfinite(stack).all()
        row = {"scene": scene, "spp": spp, "frame": t}
        for key, v in zip(("oidn", "kernel", "reuse"), weights[0]):
            row[key] = v.mean().item()
            row[key + "_dominant"] = (v > 0.5).float().mean().item()
        row["identity_share"] = (identity * weights[:, 1:2]).mean().item()
        row["oidn_pre_reuse"] = spatial_w.mean().item()
        # Local geometry boundaries from first-hit IDs.
        ids = tensor(seq["instance_id"][t, ..., None])
        mask = (F.max_pool2d(ids, 3, 1, 1) != -F.max_pool2d(-ids, 3, 1, 1))[0, 0]
        for key, v in zip(("oidn", "kernel", "reuse"), weights[0]):
            row[key + "_edge"] = v[mask].mean().item()
        err = stack[1:] - stack[:1]
        blocks = F.avg_pool2d(stack, 8)
        prev.append(blocks)
        for i, m in enumerate(MODES):
            row[m + "_mae"] = err[i].abs().mean().item()
            row[m + "_edge"] = err[i, :, mask].abs().mean().item()
            if t >= 4:
                delta = blocks - prev[-5]
                quiet = delta[0].abs().amax(0) <= 3
                row[m + "_quiet"] = (
                    (delta[i + 1] - delta[0]).abs()[:, quiet].mean().item()
                )
                row["quiet_count"] = quiet.sum().item()
            if t >= 8:
                delta = blocks - prev[-9]
                row[m + "_change"] = (delta[i + 1] - delta[0]).abs().mean().item()
        rows.append(row)
        if spp == 1:
            # One byte per blend channel, plus the display RGB for the viewer.
            small = F.avg_pool2d(torch.cat([images[1], weights * 255], 1), 2)
            pic = small[0].permute(1, 2, 0).round().byte().cpu().numpy()
            Image.fromarray(np.hstack(np.split(pic, 2, axis=-1))).save(
                OUT / f"{scene}_{t:03}.png"
            )
        if t % 30 == 0:
            print(
                scene,
                spp,
                t,
                tuple(round(row[k], 4) for k in ("oidn", "kernel", "reuse")),
                flush=True,
            )
    with (OUT / f"{scene}_{spp}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)


def mute_disagreement(module, args):
    # The 32 temporal features are followed by two RGB differences.
    evidence = args[0].clone()
    assert evidence.shape[1] == 38
    evidence[:, 32:35] = 0
    return (evidence,)


def force_spatial_prior(module, args, output):
    result = output.clone()
    result[:, 0:1] = 100
    return result


def measure_without_kernel(model):
    """Separate control. Preserve the same recurrent pipeline but also remove
    the prior-versus-kernel comparison from the fusion inputs."""
    global OUT, MODES
    old_out, old_modes = OUT, MODES
    OUT = OUT / "without_kernel"
    MODES = ("full",)
    OUT.mkdir(exist_ok=True, parents=True)
    fusion = model.model.fusion
    try:
        with (
            fusion.register_forward_pre_hook(mute_disagreement),
            fusion.register_forward_hook(force_spatial_prior),
        ):
            for number in (13, 14):
                measure(number, model, 1)
    finally:
        OUT, MODES = old_out, old_modes


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    torch.cuda.set_per_process_memory_fraction(0.18)
    denoiser = Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", "cuda")
    import sys

    if "--without-kernel" in sys.argv:
        measure_without_kernel(denoiser.model)
        raise SystemExit
    for count in (1, 4):
        for number in (13, 14):
            measure(number, denoiser.model, count)
