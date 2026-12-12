"""Replace only reference frames in existing test archives, preserving all other passes."""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import mitsuba as mi
import numpy as np

from src.metrics.evaluator import auto_exposure_for_reference
from src.rendering.renderer import get_camera_matrices, render_reference_frame
from src.rendering.scenarios import SCENARIOS, build_scenario


def refresh(path: Path):
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    w, h, frames = (meta[k] for k in ("width", "height", "num_frames"))
    scene, update, _, settings = build_scenario(
        path.stem, w, h, frames, motion_version=meta.get("motion_version", 1)
    )
    spp = settings["reference_spp"]
    seed = meta.get("base_seed", settings["base_seed"])
    params = mi.traverse(scene)
    with np.load(path, allow_pickle=False) as archive:
        cameras, fov = archive["c2w"], float(archive["x_fov"].item())
        old = archive["reference"]
        exposure = (float(archive["comparison_exposure"].item())
                    if "comparison_exposure" in archive else auto_exposure_for_reference(old.astype(np.float32)))
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}.") as work:
        staging = Path(work).resolve()
        target = staging / path.name
        ref = np.lib.format.open_memmap(staging / "reference.npy", mode="w+", dtype=np.float16,
                                        shape=(frames, h, w, 3))
        for t in range(frames):
            update(scene, params, t)
            params.update()
            camera, _, current_fov = get_camera_matrices(scene)
            np.testing.assert_allclose(camera, cameras[t], atol=2e-5, rtol=1e-5)
            np.testing.assert_allclose(current_fov, fov, atol=1e-4)
            ref[t] = render_reference_frame(scene, w, h, spp, seed + t*1000 + 999, qmc_reference=True)
            if (t + 1) % 20 == 0:
                print(f"{path.stem}: {t+1}/{frames} reference frames", flush=True)
        if not np.isfinite(ref).all() or not np.any(ref):
            raise ValueError(f"Invalid reference for {path}")
        delta = float(np.mean([np.mean(np.abs(np.log1p(a.astype('f4')) - np.log1p(b.astype('f4'))))
                               for a, b in zip(ref, old, strict=True)]))
        ref.flush()
        del ref
        np.save(staging / "comparison_exposure.npy", exposure)
        np.save(staging / "reference_spp.npy", spp)
        np.save(staging / "reference_sampler.npy", "multijitter")
        changed = {"reference.npy", "reference_spp.npy", "reference_sampler.npy", "comparison_exposure.npy"}
        with ZipFile(path) as src, ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=1) as dst:
            for entry in src.infolist():
                if entry.filename not in changed:
                    with src.open(entry) as source, dst.open(entry.filename, "w", force_zip64=True) as output:
                        shutil.copyfileobj(source, output, length=4 * 1024**2)
            for name in sorted(changed):
                dst.write(staging / name, name)
        with ZipFile(path) as src, ZipFile(target) as dst:
            def preserved(z):
                return {i.filename: (i.CRC, i.file_size) for i in z.infolist()
                        if i.filename not in changed}
            if preserved(src) != preserved(dst) or set(dst.namelist()) != set(src.namelist()) | changed:
                raise RuntimeError(f"Archive member mismatch for {path}")
        with np.load(target, allow_pickle=False) as check:
            np.testing.assert_array_equal(check["reference"], np.load(staging / "reference.npy", mmap_mode="r"))
        meta.update(reference_spp=spp, reference_sampler="multijitter", reference_chunk_spp=256, comparison_exposure=exposure, reference_base_seed=seed,
                    reference_render_seconds=round(time.monotonic()-start, 2),
                    size_mb=round(target.stat().st_size/2**20, 2))
        info = staging / meta_path.name
        info.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(target, path)
        os.replace(info, meta_path)
    print(f"{path.stem}: verified {spp} spp, mean log difference {delta:.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/test"))
    parser.add_argument("--only", nargs="+", required=True, choices=list(SCENARIOS))
    args = parser.parse_args()
    for name in args.only:
        refresh(args.data / f"{name}.npz")
