"""Separate a single-frame engine discrepancy from amplification in history."""

import argparse
from pathlib import Path

import torch

from rill.benchmark import TensorRTDenoiser, native_frames
from rill.model import load
from rill.studies.regions import save


def error(a, b):
    return float((a.log1p() - b.log1p()).abs().mean())


@torch.inference_mode()
def measure(clips, plans):
    for path in clips:
        seq = native_frames(path, 1)
        for plan in plans:
            net = load(Path("rill/work") / (plan.stem + ".pt"), "cuda", half=True)
            engine = TensorRTDenoiser(plan)
            eager = actual = net.empty_state(seq[0][0])
            rows = []
            for t, frame in enumerate(seq):
                y, new = net(*frame, eager)
                z, actual = engine(*frame, actual)
                shared, _ = engine(*frame, eager)
                if not all(v.isfinite().all() for v in (new, y, z, actual, shared)):
                    raise FloatingPointError((path, plan, t))
                row = {
                    "scene": path.stem,
                    "model": plan.stem,
                    "frame": t,
                    "flow_max": float(frame[-1].abs().max()),
                    "recurrent": error(y, z),
                    "same_state": error(y, shared),
                    "max_log": float((y.log1p() - z.log1p()).abs().max()),
                    "eager_peak": float(y.max()),
                    "engine_peak": float(z.max()),
                }
                if net.config.get("cubic"):
                    # Evaluation only. Test which interpolation implementation the
                    # engine most closely matches at the very same incoming state.
                    net.config["cubic"] = False
                    linear, _ = net(*frame, eager)
                    row["linear_to_engine"] = error(linear, shared)
                    row["linear_to_cubic"] = error(linear, y)
                    net.config["cubic"] = True
                else:
                    row["linear_to_engine"] = row["linear_to_cubic"] = None
                eager = new
                rows.append(row)
                yield row
            print(
                path.stem,
                plan.stem,
                max(r["recurrent"] for r in rows),
                max(r["same_state"] for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--clips", type=Path, nargs="+", required=True)
    p.add_argument("--plans", type=Path, nargs="+", required=True)
    args = p.parse_args()
    save(args.out, measure(args.clips, args.plans))
