"""Correct the diffuse albedo guide in archived test scenes using first-hit material flags."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.rendering.renderer import ALBEDO_GUIDE_VERSION, SequenceRenderer
from src.rendering.scenarios import SCENARIOS, build_scenario


def identify_materials(renderer, update, frames, ids, depth, normals, albedo):
    """Match archived instance IDs by surface hits, independent of scene enumeration order."""
    needed = set()
    for inst, guide in zip(ids, albedo, strict=True):
        needed.update(np.unique(inst[guide.any(axis=-1)]).tolist())
    classes = {}
    probes = [0, frames // 2, frames - 1]
    for i, t in enumerate(dict.fromkeys([*probes, *range(frames)])):
        update(renderer.scene, renderer.params, t)
        renderer.params.update()
        gb = renderer._extract_gbuffers({})
        same = np.isclose(gb["depth"], depth[t], rtol=2e-5, atol=2e-5)
        same &= np.all(np.abs(gb["normal"] - normals[t]) < 0.001, axis=-1)
        same &= gb["valid"] & albedo[t].any(axis=-1)
        # A compact ID may be different in the replay. Only its scattering class matters.
        for diffuse in (False, True):
            selected = same & (gb["has_diffuse_reflection"] == diffuse)
            for key in np.unique(ids[t][selected]).tolist():
                if key in classes and classes[key] != diffuse:
                    raise ValueError(f"Conflicting material flags for archived instance {key}, frame {t}")
                classes[key] = diffuse
        if i >= len(set(probes)) - 1 and needed.issubset(classes):
            break
    if needed.difference(classes):
        raise ValueError(f"Unmatched archived instance IDs: {sorted(needed.difference(classes))}")
    return [key for key, diffuse in classes.items() if not diffuse]


def sync_metadata(path):
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        fields = dict(albedo_guide_version=ALBEDO_GUIDE_VERSION, size_mb=round(path.stat().st_size / 2**20, 2))
        if any(meta.get(k) != v for k, v in fields.items()):
            meta.update(fields)
            with tempfile.NamedTemporaryFile(mode="w", dir=sidecar.parent, delete=False) as out:
                json.dump(meta, out, indent=2)
                out.write("\n")
            shutil.copymode(sidecar, out.name)
            os.replace(out.name, sidecar)


def refresh(path):
    original = path.stat()
    with np.load(path, allow_pickle=False) as archive:
        if "samples_4spp" not in archive or "samples_8spp" in archive:
            raise ValueError(f"Expected a test archive: {path}")
        version = int(archive.get("albedo_guide_version", 1))
        if version == ALBEDO_GUIDE_VERSION:
            sync_metadata(path)
            print(f"{path.stem}: already corrected", flush=True)
            return
        if version != 1 or "legacy_albedo" in archive:
            raise ValueError(f"Unrecognized guide provenance in {path}")
        guide = archive["albedo"]
        ids = archive["instance_id"]
        frames, h, w = ids.shape
        sidecar = path.with_suffix(".json")
        meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        scene, update, roughness, _ = build_scenario(
            path.stem, w, h, frames, motion_version=meta.get("motion_version", 1)
        )
        renderer = SequenceRenderer(scene, w, h, roughness)
        excluded = identify_materials(renderer, update, frames, ids, archive["depth"], archive["normal"], guide)
    if not excluded:
        print(f"{path.stem}: original guide already agrees", flush=True)
        return
    mask = np.isin(ids, excluded)
    count = int((mask & guide.any(axis=-1)).sum())
    if not count:
        print(f"{path.stem}: original guide already agrees", flush=True)
        return

    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}.albedo.") as tmp:
        target = Path(tmp) / path.name
        with ZipFile(path) as src, ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=1) as dst:
            for entry in src.infolist():
                name = "legacy_albedo.npy" if entry.filename == "albedo.npy" else entry.filename
                with src.open(entry) as inp, dst.open(name, "w", force_zip64=True) as out:
                    shutil.copyfileobj(inp, out, length=4 * 1024**2)
            guide[mask] = 0
            for name, value in (("albedo", guide), ("albedo_guide_version", np.int32(ALBEDO_GUIDE_VERSION))):
                with dst.open(name + ".npy", "w", force_zip64=True) as fp:
                    np.save(fp, value, allow_pickle=False)
        with ZipFile(path) as src, ZipFile(target) as dst:
            expected = {("legacy_albedo.npy" if f.filename == "albedo.npy" else f.filename):
                        (f.CRC, f.file_size) for f in src.infolist()}
            actual = {f.filename: (f.CRC, f.file_size) for f in dst.infolist()
                      if f.filename not in {"albedo.npy", "albedo_guide_version.npy"}}
            if expected != actual:
                raise ValueError(f"Archive member verification failed for {path}")
        with np.load(target, allow_pickle=False) as check:
            np.testing.assert_array_equal(check["albedo"], guide)
            if check["albedo_guide_version"].item() != ALBEDO_GUIDE_VERSION:
                raise ValueError(f"Incorrect guide version in {target}")
        current = path.stat()
        if (original.st_ino, original.st_mtime_ns) != (current.st_ino, current.st_mtime_ns):
            raise RuntimeError(f"Source changed during migration: {path}")
        shutil.copymode(path, target)
        os.replace(target, path)
    sync_metadata(path)
    print(f"{path.stem}: corrected {count:,} pixel-frames, preserved original as legacy_albedo", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--only", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    args = parser.parse_args()
    for name in args.only:
        refresh(args.data_dir / f"{name}.npz")
