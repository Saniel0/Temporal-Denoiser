"""One-frame edge alignment challenges on frozen test weights and installed baselines."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.evaluate import frame_scale, predict, tensor
from rill.model import load
from rill.studies.regions import dilate, save
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz

START, HIT, STOP = 63, 79, 88
AT = HIT - START
GUIDES = ("normal", "depth", "roughness", "albedo", "instance_id", "position")


def disturb(seq, mode):
    if mode == "repeat":
        return seq
    if mode == "reset":
        return {
            k: x[AT:]
            if isinstance(x, np.ndarray) and x.ndim and len(x) == STOP - START
            else x
            for k, x in seq.items()
        }
    new = seq.copy()
    if mode in ("flow", "half_flow", "zero_flow"):
        mv = new["motion_vectors"] = seq["motion_vectors"].copy()
        if mode == "zero_flow":
            mv[AT] = 0
        else:
            mv[AT, ..., 0] -= 0.5 if mode == "half_flow" else 1.0
    else:
        for k in GUIDES if mode == "guides" else (mode,):
            new[k] = seq[k].copy()
            new[k][AT] = np.roll(seq[k][AT], 1, axis=1)
    return new


def report(number, name, seq, fn):
    ref = tensor(seq["reference"], "cpu")
    scale = frame_scale(ref[:1]).clamp_min(1.0e-6)

    def mono(x):
        return torch.log1p(x.clamp_min(0) / scale).mean(1)

    def run(data):
        output = fn(data)
        vals = mono(output if torch.is_tensor(output) else tensor(output, "cpu"))
        if not torch.isfinite(vals).all():
            raise ValueError(f"{name} returned a nonfinite frame")
        return vals

    y = mono(ref)
    rough = torch.as_tensor(seq["roughness"]).float()
    obj = (rough - (0.24 if number == 13 else 0.105)).abs() < 0.0006
    m = dilate(obj, 2) & dilate(~obj, 2)
    m[:, :, :8] = m[:, :, -8:] = False
    shift = y.roll(1, -1) - y
    m &= shift.abs() > 0.04
    base = run(seq)
    for mode in (
        "repeat",
        "half_flow",
        "flow",
        "zero_flow",
        "color",
        "guides",
        "normal",
        "roughness",
        "depth",
        "reset",
    ):
        changed = run(disturb(seq, mode))
        if mode != "reset":
            if (changed[:AT] - base[:AT]).abs().mean() > 1e-5:
                raise ValueError(f"History differs ahead of probe for {name}, {mode}")
            changed = changed[AT:]
        delta = changed - base[AT:]
        for j in (0, 1, 2, 4, 8):
            i = j + AT
            mask = m[i]
            vector = shift[i][mask]
            d = delta[j][mask]
            energy = vector.square().sum()
            if len(d) < 100 or energy <= 0:
                raise ValueError("Insufficient horizontal edge support")
            controls = (base[i].roll(1, -1) - base[i])[mask]
            yield {
                "scene": number,
                "model": name,
                "mode": mode,
                "after": j,
                "sites": len(d),
                "gain": float((controls * vector).sum() / energy),
                "shift": float((d * vector).sum() / energy),
                "rms": float((d.square().sum() / energy).sqrt()),
                "mae": float(d.abs().mean()),
            }


@torch.inference_mode()
def run(args):
    for num in (13, 14):
        raw = load_sequence_npz(next(Path("data/test").glob(f"{num}_*.npz")), spp=1)
        seq = {
            k: x[START:STOP].copy()
            if isinstance(x, np.ndarray) and x.ndim and len(x) == 120
            else x
            for k, x in raw.items()
            if k != "samples_4spp"
        }
        del raw
        for label, fn in [
            ("RR", DLSSRayReconstruction().denoise_sequence),
            ("ReLAX", NRDRelaxDenoiser().denoise_sequence),
        ]:
            yield from report(num, label, seq, fn)
            print(num, label, flush=True)
        for f in args.weights:
            model = load(f, "cuda", True)
            yield from report(
                num, f.stem, seq, lambda data, net=model: predict(net, data).cpu()
            )
            print(num, f.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    save(args.out, run(args))
