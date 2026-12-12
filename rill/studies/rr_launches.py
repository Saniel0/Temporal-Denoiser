"""Identify the active RR stages with CUPTI via torch.profiler, no model files needed."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rill.studies.regions import save
from src.baselines.dlss_rr import _archive_frame, _projection


def frames():
    with np.load(next(Path("data/test").glob("14_*.npz"))) as z:
        seq = {
            k: z[k][:4].astype("f4")
            for k in (
                "albedo",
                "normal",
                "depth",
                "motion_vectors",
                "roughness",
                "position",
                "instance_id",
                "c2w",
            )
        }
        seq["color"] = z["samples_4spp"][:4, 0].astype("f4")
        projection = _projection(z["x_fov"].item(), 512, 512)
    return [_archive_frame(seq, t, projection) for t in range(4)]


def profile(rr, hint, inputs, folder, target=None):
    os.environ["RR_TEST_HINT"] = str(hint)
    with TemporaryDirectory() as logs:
        h, w = inputs[0]["color"].shape[:2]

        def call():
            if target:
                ow, oh = target
                y = rr.reconstruct(
                    len(inputs), h, w, oh, ow, hint, inputs.__getitem__, logs
                )
                if y.shape != (len(inputs), oh, ow, 3) or not np.any(y[-1]):
                    raise ValueError("Invalid scaled RR output")
                return y
            return rr.reconstruct(len(inputs), h, w, inputs.__getitem__, logs)

        call()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            result = call()
            torch.cuda.synchronize()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite output")
        trace = Path(logs) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = sorted(
            json.loads(trace.read_text())["traceEvents"], key=lambda e: e.get("ts", 0)
        )
        uploads = []
        frame = 0
        rows = []
        for e in events:
            if e["name"].startswith("Memcpy HtoD"):
                uploads.append(e["args"]["bytes"])
            if e["name"].startswith("Memcpy AtoH"):
                frame += 1
            if e.get("cat") != "kernel":
                continue
            args = e["args"]
            rows.append(
                {
                    "frame": frame,
                    "kernel": e["name"],
                    "grid": "x".join(map(str, args["grid"])),
                    "block": "x".join(map(str, args["block"])),
                    "registers": args["registers per thread"],
                    "shared": args["shared memory"],
                }
            )
        if frame != len(inputs) or not rows:
            raise ValueError("Cannot identify frame boundaries in this CUPTI trace")
        label = f"preset{hint}_{w}x{h}"
        if target:
            label += f"_to_{target[0]}x{target[1]}"
        save(folder / (label + ".csv"), rows)
        summary = {
            "run": label,
            "kernels": [sum(x["frame"] == i for x in rows) for i in range(len(inputs))],
            "h2d_bytes": uploads,
            "sum_bytes": sum(uploads),
            "sha256": hashlib.sha256(result.tobytes()).hexdigest(),
        }
        print(
            label, summary["kernels"], sum(uploads), summary["sha256"][:12], flush=True
        )
        return summary


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lib = Path("results/cache/rr_profile/_dlss_rr.so")
    spec = importlib.util.spec_from_file_location("_dlss_rr", lib)
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    small = frames()
    # Scheduling probe only. Replicate identical tiles to fill a 1080p buffer.
    large = [
        {
            k: np.tile(a, (3, 4) + (1,) * (a.ndim - 2))[:1080, :1920].copy()
            if a.shape[:2] == (512, 512)
            else a
            for k, a in f.items()
        }
        for f in small
    ]
    results = []
    for inputs in [small, large]:
        for hint in (0, 4, 5, 6):
            results.append(profile(rr, hint, inputs, folder))
    dll = Path("/usr/lib/libnvidia-ngx-builtin-dlssd.so").resolve()
    data = {
        "library": dll.name,
        "sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "adapter": hashlib.sha256(lib.read_bytes()).hexdigest(),
        "runs": results,
    }
    (folder / "launches.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
