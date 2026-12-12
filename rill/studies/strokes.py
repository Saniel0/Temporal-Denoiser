"""How much line contrast survives a change in spatial or temporal coherence?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from rill.evaluate import frame_scale, tensor


def pattern():
    # Each tile has 24 rows and one perturbed pixel per row. Spatial scrambling
    # keeps the number of raised pixels, row locations and added energy identical.
    rng = np.random.default_rng(4137)
    row, col, tile = np.mgrid[:8, :8, :24]
    y = (row * 64 + 20 + tile).ravel()
    x = (col * 64 + 32 + rng.integers(-4, 5, size=(8, 8, 1))).ravel()
    scatter = rng.integers(-11, 12, size=y.shape)
    return y, x, scatter


def perturb(color, exposure, mode):
    y, x, scatter = pattern()
    changed = color.copy()
    # The moving line arrives at exactly the steady line's position at frame 19.
    for t in range(12, 20):
        if mode == "flash" and t < 19:
            continue
        offset = {"steady": 0, "flash": 0, "moving": t - 19, "scattered": scatter}[mode]
        changed[t, y, x + offset] += exposure
    return changed


def response(method, seq, unit):
    original = method.denoise_sequence(seq).astype("f4")
    y, x, scatter = pattern()
    # Project onto the same ideal delta for all models, using the reference
    # at the last active frame. A broad additive haze should score near zero.
    for mode in ("steady", "scattered", "moving", "flash"):
        changed = perturb(seq["color"], unit, mode)
        out = method.denoise_sequence(dict(seq, color=changed))
        assert (
            np.isfinite(out).all() and np.max(np.abs(out[:12] - original[:12])) < 0.001
        )
        final = x + scatter if mode == "scattered" else x
        clean = seq["reference"][19, y, final].astype("f4") / unit
        target = np.log1p(clean + 1) - np.log1p(clean)
        denom = np.sum(target**2)
        for t in (12, 15, 18, 19, 20, 21, 23, 27, 31):
            pos = final + (min(t - 19, 0) if mode == "moving" else 0)
            delta = np.log1p(out[t] / unit) - np.log1p(original[t] / unit)

            left, center, right = [
                float(np.sum(delta[y, pos + offset] * target) / denom)
                for offset in (-2, 0, 2)
            ]
            flanks = (left + right) / 2
            yield {
                "mode": mode,
                "frame": t,
                "center": center,
                "flanks": flanks,
                "contrast": center - flanks,
            }


def main(args):
    from rill.inference import RillDenoiser
    from src.baselines.dlss_rr import DLSSRayReconstruction
    from src.baselines.nrd_relax import NRDRelaxDenoiser
    from src.data.dataset import load_sequence_npz

    raw = load_sequence_npz(next(Path("data/test").glob("13_*.npz")), spp=1)
    seq = {
        key: v[:32].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for key, v in raw.items()
        if key != "samples_4spp"
    }
    del raw
    unit = float(frame_scale(tensor(seq["reference"][:1], "cpu")))
    models = {"RR": DLSSRayReconstruction(), "ReLAX": NRDRelaxDenoiser()}
    for path in args.weights:
        models[path.stem] = RillDenoiser(path, device="cuda", half=True)
    with args.out.open("w", newline="") as stream:
        writer = None
        for name, method in models.items():
            for row in response(method, seq, unit):
                result = dict(model=name, **row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
                if row["frame"] == 19:
                    print(name, row["mode"], round(row["contrast"], 4), flush=True)
            stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    main(p.parse_args())
