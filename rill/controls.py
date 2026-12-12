"""Make a temporary evaluation cache. Neither training nor inference reads vendor outputs."""

import argparse
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from src.data.dataset import capture_signature, load_sequence_npz


@contextmanager
def checked_cache(path, source=None):
    """Reject controls from a different render even when the name is unchanged."""
    scene = source if source is not None else Path("data/test") / path.name
    with np.load(path, allow_pickle=False) as data:
        if "capture_signature" in data:
            matches = data["capture_signature"].item() == capture_signature(scene)
        else:
            # Only original captures predate the cache signature.
            sidecar = scene.with_suffix(".json")
            matches = (
                scene.is_file()
                and sidecar.is_file()
                and json.loads(sidecar.read_text()).get("motion_version", 1) == 1
            )
        if not matches:
            raise ValueError(f"Stale {path}. Run rill.controls in a fresh directory.")
        yield data


def prepare(path, dst):
    from src.baselines.dlss_rr import DLSSRayReconstruction
    from src.baselines.nrd_relax import NRDRelaxDenoiser

    out = dst / path.name
    if out.exists():
        with checked_cache(out, path):
            return
    if shutil.disk_usage(dst).free < 2_000_000_000:
        raise RuntimeError("Insufficient scratch space")
    signature = capture_signature(path)
    seq = load_sequence_npz(path, spp=1)
    del seq["samples_4spp"]
    rr = DLSSRayReconstruction().denoise_sequence(seq)
    relax = NRDRelaxDenoiser().denoise_sequence(seq)
    if signature != capture_signature(path):
        raise ValueError(f"Source changed while rendering controls for {path}")
    arrays = {
        k: seq[k].astype("f2")
        for k in ("color", "reference", "albedo", "normal", "roughness")
    }
    arrays.update({k: seq[k] for k in ("depth", "motion_vectors", "disocclusion")})
    arrays["RR"] = rr.clip(0, 65504).astype("f2")
    arrays["ReLAX"] = relax.clip(0, 65504).astype("f2")
    arrays["capture_signature"] = np.asarray([signature])
    with tempfile.TemporaryDirectory(dir=dst) as stage:
        tmp = Path(stage) / out.name
        np.savez(tmp, **arrays)
        tmp.replace(out)
    print(path.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst", type=Path)
    p.add_argument("--scenes", nargs="+", type=int, default=list(range(16, 0, -1)))
    args = p.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    for i in args.scenes:
        prepare(next(Path("data/test").glob(f"{i:02d}_*.npz")), args.dst)
