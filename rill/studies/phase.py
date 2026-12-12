"""Reconstruct identical observations at different horizontal pixel origins."""

import argparse
import csv
from pathlib import Path

import numpy as np

from rill.evaluate import frame_scale, tensor
from rill.inference import RillDenoiser
from rill.layers import GUIDES


def moved(seq, shift):
    """Translate all image-aligned evidence with constant flow basis."""
    fields = ("color", *GUIDES, "disocclusion", "reference")
    return {k: np.roll(v, shift, axis=2) if k in fields else v for k, v in seq.items()}


def crop(rgb, unit, shift=0, border=96):
    """Undo the shift and omit the outer area, including wrap-around seams."""
    h, w = rgb.shape[1:3]
    center = rgb[-4:, border : h - border, border + shift : w - border + shift].astype(
        "f4"
    )
    y = np.log1p(center / unit).mean(-1)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite brightness")
    high = y[..., 1:-1] - (y[..., :-2] + y[..., 2:]) / 2
    return y[..., 1:-1], high


def measure(seq, name, model):
    scale = float(frame_scale(tensor(seq["reference"][:1], "cpu")))
    _, clean = crop(seq["reference"], scale)
    base, detail = crop(model.denoise_sequence(seq), scale)
    strong = np.abs(clean) > 0.20
    counts = int(strong.sum())
    denom = np.abs(clean[strong]).sum().clip(1e-8)
    transfer = (detail[strong] * np.sign(clean[strong])).sum() / denom
    for shift in (1, 2, 3, 4, 8, 12, 24):
        test, high = crop(model.denoise_sequence(moved(seq, shift)), scale, shift)
        error = np.abs(test - base)
        mismatch = np.abs(high[strong] - detail[strong]).sum() / denom
        yield {
            "model": name,
            "dx": shift,
            "pixels": counts,
            "mae": float(error.mean()),
            "p95": float(np.quantile(error, 0.95)),
            "transfer": float(transfer),
            "detail_change": float(mismatch),
        }


def main(args):
    from src.data.dataset import load_sequence_npz

    models = {}
    if args.controls:
        from src.baselines.dlss_rr import DLSSRayReconstruction
        from src.baselines.nrd_relax import NRDRelaxDenoiser

        models.update(RR=DLSSRayReconstruction(), ReLAX=NRDRelaxDenoiser())
    for path in args.weights:
        models[path.stem] = RillDenoiser(path, device="cuda", half=True)
    with args.output.open("w", newline="") as stream:
        writer = None
        for scene in args.scenes:
            path = next(Path("data/test").glob(f"{scene:02d}_*.npz"))
            raw = load_sequence_npz(path, spp=1)
            seq = {
                key: v[68:80].copy()
                if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
                else v
                for key, v in raw.items()
                if key != "samples_4spp"
            }
            del raw
            for name, model in models.items():
                for sample in measure(seq, name, model):
                    row = dict(scene=scene, **sample)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                print(scene, name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--scenes", type=int, nargs="+", default=[15, 16])
    p.add_argument("--controls", action="store_true")
    main(p.parse_args())
