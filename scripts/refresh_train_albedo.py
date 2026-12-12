"""Migrate training diffuse albedo using material flags and the existing per-pixel instance IDs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from scripts.refresh_test_albedo import identify_materials, sync_metadata
from src.rendering.renderer import ALBEDO_GUIDE_VERSION, SequenceRenderer
from src.rendering.train_generator import build_random_training_scene
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT, crop_windows


def pixel_digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def mask_guide(guide, ids, excluded):
    mask = np.isin(ids, excluded)
    count = int((mask & guide.any(axis=-1)).sum())
    guide[mask] = 0
    return count


def inspect(path, plan_file):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as src:
        if "samples_8spp" not in src or "color_4spp_qmc" not in src:
            raise ValueError(f"Expected a training archive: {path}")
        if int(src.get("albedo_guide_version", 1)) != 1:
            raise ValueError(f"Expected the original guide in {path}")
        guide, ids, depth, normals = (src[k] for k in ("albedo", "instance_id", "depth", "normal"))
        frames, h, w = ids.shape
        if (frames, h, w) != (meta["num_frames"], meta["height"], meta["width"]):
            raise ValueError(f"Archive dimensions disagree with the metadata: {path}")
        scene, update, roughness, replay = build_random_training_scene(
            meta["seed"], w, h, frames, meta["archetype"],
            motion_version=meta.get("motion_version", 1),
        )
        if any(meta.get(k) != replay.get(k) for k in ("seed", "archetype", "real_scene")):
            raise ValueError(f"Replayed a different scene: {path}")
        renderer = SequenceRenderer(scene, w, h, roughness)
        excluded = identify_materials(renderer, update, frames, ids, depth, normals, guide)
        # Cross-check other poses against the actual per-hit material flags. Ignore
        # subpixel silhouettes where a replay lands on a different surface.
        cameras = src["c2w"]
        for t in sorted({frames // 4, 3 * frames // 4}):
            update(scene, renderer.params, t)
            renderer.params.update()
            gb = renderer._extract_gbuffers({})
            np.testing.assert_allclose(gb["c2w"], cameras[t], atol=2e-5, rtol=1e-5)
            same = gb["valid"] & np.isclose(gb["depth"], depth[t], rtol=2e-5, atol=2e-5)
            same &= np.all(np.abs(gb["normal"] - normals[t]) < 0.001, axis=-1)
            same &= guide[t].any(axis=-1)
            np.testing.assert_array_equal(np.isin(ids[t][same], excluded), ~gb["has_diffuse_reflection"][same])
        record = dict(scene=path.stem, seed=meta["seed"], excluded=sorted(excluded),
                      old_guide=pixel_digest(guide), ids=pixel_digest(ids))
        record["changed_pixels"] = mask_guide(guide, ids, excluded)
        record["new_guide"] = pixel_digest(guide)
    tmp = plan_file.with_suffix(".partial")
    tmp.write_text(json.dumps(record) + "\n")
    os.replace(tmp, plan_file)
    print(f"{path.stem}: inspected, {record['changed_pixels']:,} affected pixel-frames", flush=True)


def replace_members(path, updates, copier):
    original = path.stat()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}.albedo.") as tmp:
        patch, target = (Path(tmp) / s for s in ("patch.npz", "verified.npz"))
        with ZipFile(path) as src:
            save = np.savez if src.getinfo("albedo.npy").compress_type == ZIP_STORED else np.savez_compressed
        save(patch, **updates)
        subprocess.run([copier, path, patch, target], check=True)
        def contents(z):
            entries = z.infolist()
            result = {x.filename: (x.file_size, x.CRC) for x in entries}
            if len(result) != len(entries):
                raise ValueError(f"Duplicate ZIP member in {z.filename}")
            return result
        with ZipFile(path) as old, ZipFile(patch) as new, ZipFile(target) as result:
            if contents(result) != contents(old) | contents(new):
                raise ValueError(f"ZIP member verification failed: {path}")
        with np.load(target, allow_pickle=False) as check:
            for name, value in updates.items():
                np.testing.assert_array_equal(check[name], value, strict=True)
        current = path.stat()
        if (current.st_ino, current.st_mtime_ns) != (original.st_ino, original.st_mtime_ns):
            raise RuntimeError(f"Archive changed during migration: {path}")
        shutil.copymode(path, target)
        os.replace(target, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def apply(path, plan_file, copier):
    record = json.loads(plan_file.read_text())
    with np.load(path, allow_pickle=False) as src:
        guide = src["albedo"]
        version = int(src.get("albedo_guide_version", 1))
        if version == ALBEDO_GUIDE_VERSION:
            if pixel_digest(guide) != record["new_guide"]:
                raise ValueError(f"Unexpected versioned guide: {path}")
            sync_metadata(path)
            return
        if version != 1:
            raise ValueError(f"Unknown guide version {version} in {path}")
        ids = src["instance_id"]
        if record["scene"] != path.stem or pixel_digest(guide) != record["old_guide"] or pixel_digest(ids) != record["ids"]:
            raise ValueError(f"Archive no longer matches the inspected guide and IDs: {path}")
        count = mask_guide(guide, ids, record["excluded"])
        if count != record["changed_pixels"] or pixel_digest(guide) != record["new_guide"]:
            raise ValueError(f"Corrected guide differs from the verified plan: {path}")
    replace_members(path, dict(albedo=guide, albedo_guide_version=np.int32(ALBEDO_GUIDE_VERSION)), copier)
    sync_metadata(path)
    print(f"{path.stem}: applied and verified", flush=True)


def refresh_crops(path, plan_file, copier):
    """Replace only the albedo of an existing crop after checking its exact source window."""
    split = json.loads(SPLIT.read_text())
    part = next(p for p, names in split.items() if isinstance(names, list) and path.stem in names)
    index = split[part].index(path.stem)
    windows = crop_windows(part, index)
    crops = [(ROOT / part / f"{path.stem}_{j}.npz", window) for j, window in enumerate(windows)]
    if part == "validation":
        crops.append((ROOT.parent / "stage4_val_1729" / path.name, windows[0]))
        for directory in ("stage4_high_spp", "stage4_high_spp_v2"):
            crops.append((ROOT.parent / directory / path.name, (slice(0, 6), slice(None), slice(None))))
    plan = json.loads(plan_file.read_text())
    with np.load(path, allow_pickle=False) as archive:
        guide = archive["albedo"]
        if int(archive["albedo_guide_version"]) != ALBEDO_GUIDE_VERSION or pixel_digest(guide) != plan["new_guide"]:
            raise ValueError(f"Expected verified source: {path}")
        ids, depth, normals = (archive[k] for k in ("instance_id", "depth", "normal"))
    checked = changed = 0
    for dest, window in crops:
        if not dest.is_file():
            continue
        with np.load(dest, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["depth"], depth[window])
            np.testing.assert_array_equal(saved["normal"], normals[window])
            cropped = saved["albedo"]
        count = mask_guide(cropped, ids[window], plan["excluded"])
        np.testing.assert_array_equal(cropped, guide[window])
        if count:
            replace_members(dest, {"albedo": cropped}, copier)
            changed += 1
        checked += 1
    print(f"{path.stem}: verified {checked} cached windows, corrected {changed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "apply", "crops"))
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--plans", type=Path, default=Path("results/cache/train_albedo_v2/plans"))
    parser.add_argument("--copier", type=Path, help="Compiled scripts/copy_npz_members.go executable")
    args = parser.parse_args()
    if args.action != "inspect" and not args.copier:
        parser.error("writing archives requires --copier")
    args.plans.mkdir(exist_ok=True, parents=True)
    for path in args.archives:
        plan = args.plans / (path.stem + ".json")
        if args.action == "inspect":
            inspect(path, plan)
        elif args.action == "apply":
            apply(path, plan, args.copier.resolve())
        else:
            refresh_crops(path, plan, args.copier.resolve())
