"""Repair proven stationary surfaces in legacy archives. Save sparse undo data first."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from rill.datasets.flow_repair import OVERLAYS, fingerprint
from rill.datasets.inspect_train import DATA, SPLIT, camera, partitions

BACKUP = Path("data/train_geometry_legacy_v1")
FIELDS = ("motion_vectors", "disocclusion", "position", "depth")


def decision(item):
    result = item["decision"]
    # A nearly hidden panel can expose only a thin sliver beyond its proposed
    # new bounds. Require both the independent first hits and a large ratio.
    if (
        result == "review"
        and item.get("kind") == "Rectangle"
        and item["match"] == item["sites"]
        and item["points"] >= 1000
        and item["at_rest"] < 1.0e-6
        and item["translated"] > 1.0e-4
        and item["translated"] > 1000 * item["at_rest"]
        and item["flow_error"] == 0
    ):
        return "static"
    if result not in ("static", "moving", "deforming", "stale_vertices"):
        raise ValueError(f"Unresolved object {item}")
    return result


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view("u1")).hexdigest()


def members(path):
    with ZipFile(path) as a:
        return {
            f.filename: [f.file_size, f.CRC]
            for f in a.infolist()
            if f.filename not in {k + ".npy" for k in FIELDS}
        }


def put(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    shutil.copymode(path, f.name)
    os.replace(f.name, path)


def read(path):
    with np.load(path) as a:
        return {k: a[k] for k in FIELDS}


def checks(data):
    return {k: digest(v) for k, v in data.items()}


def corrected(path, stationary, data, row):
    from src.rendering.renderer import compute_disocclusion_mask

    with np.load(path) as a:
        ids, cam, fov, n = (a[k] for k in ("instance_id", "c2w", "x_fov", "normal"))
    if row["unexplained"] or row["after_px"] > 0.01:
        raise ValueError(f"Projection failed {path}")
    pts = data["position"].copy()
    z = data["depth"].copy()
    for k, obj in row["objects"].items():
        if decision(obj) != "stale_vertices":
            continue
        t, y, x = np.nonzero(ids == int(k))
        delta = np.asarray(obj["xyz_delta"], dtype="f8")
        pts[t, y, x] = pts[t, y, x].astype("f8") - delta[t]
    has_vertices = any(
        decision(obj) == "stale_vertices" for obj in row["objects"].values()
    )
    if has_vertices:
        from rill.datasets.check_rays import projection

        err, reconstructed = projection(cam, pts, ids, fov.item())
        if err.max() > 0.01:
            raise ValueError("Current rays inconsistent")
        changed_pts = (data["position"] != pts).any(-1)
        if changed_pts[0].any():
            raise ValueError("Unexpected frame zero")
        z[changed_pts] = reconstructed[changed_pts]
    target = np.isin(ids, stationary)
    target[0] = False
    if not stationary or not target.any() or 0 in stationary:
        raise ValueError(path)
    yy, xx = np.indices((384, 384)) + 0.5
    flow, dis = (data[k].copy() for k in FIELDS[:2])
    for t in range(1, len(ids)):
        m = target[t]
        if not m.any():
            continue
        if np.array_equal(cam[t], cam[t - 1]):
            x, y, depth = xx, yy, z[t].astype("f8")
        else:
            x, y, depth = camera(cam, pts, fov.item(), t)
        flow[t, m, 0] = (x - xx)[m]
        flow[t, m, 1] = (y - yy)[m]
        dis[t, m] = compute_disocclusion_mask(
            x,
            y,
            depth,
            n[t].astype("f8"),
            ids[t],
            ids[t] != 0,
            z[t - 1].astype("f8"),
            n[t - 1].astype("f8"),
            ids[t - 1],
        )[m]
    if not np.isfinite(flow).all():
        raise ValueError(path)
    changed = (
        (data["position"] != pts).any(-1)
        | (z != data["depth"])
        | (flow != data["motion_vectors"]).any(-1)
        | (dis != data["disocclusion"])
    )
    if (changed & ~target).any() or not changed.any():
        raise ValueError(path)
    return {
        "motion_vectors": flow,
        "disocclusion": dis,
        "position": pts,
        "depth": z,
    }, changed


def sparse(data, ix):
    return {k: x.reshape((-1,) + x.shape[3:])[ix] for k, x in data.items()}


def reverse(data, ix, prior):
    out = {k: x.copy() for k, x in data.items()}
    for k, x in out.items():
        x.reshape((-1,) + x.shape[3:])[ix] = prior[k]
    return out


def write_undo(path, info, indices, prior):
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        np.savez_compressed(f, index=indices, info=json.dumps(info), **prior)
        f.flush()
        os.fsync(f.fileno())
        with np.load(f.name) as z:
            if info != json.loads(str(z["info"])):
                raise ValueError(path)
            np.testing.assert_array_equal(indices, z["index"])
            for k in prior:
                np.testing.assert_array_equal(prior[k], z[k], strict=True)
        path.hardlink_to(f.name)


def stage(path, row, backup):
    if path.is_symlink() or fingerprint(path) != row["source"]:
        raise ValueError(path)
    meta = path.with_suffix(".json").read_text()
    m = json.loads(meta)
    if m["name"] != row["name"] or m.get("motion_version", 1) != 1:
        raise ValueError(path)
    fixed = [
        int(k)
        for k, v in row["objects"].items()
        if decision(v) in ("static", "stale_vertices")
    ]
    info = {
        "name": path.stem,
        "part": row["split"],
        "source": row["source"],
        "metadata": meta,
        "static": fixed,
        "changed": 0,
        "dis": 0,
        "position": 0,
        "flow": 0,
        "hold": 0,
        "other": members(path),
        "before": {},
        "after": {},
    }
    ix = np.array([], dtype="i4")
    prior = {}
    if fixed:
        original = read(path)
        updated, mask = corrected(path, fixed, original, row)
        ix = np.flatnonzero(mask).astype("i4")
        prior = sparse(original, ix)
        info.update(
            position=int((original["position"] != updated["position"]).any(-1).sum()),
            flow=int(
                (original["motion_vectors"] != updated["motion_vectors"]).any(-1).sum()
            ),
            before=checks(original),
            after=checks(updated),
            changed=len(ix),
            dis=int((original["disocclusion"] != updated["disocclusion"]).sum()),
        )
        if checks(reverse(updated, ix, prior)) != info["before"]:
            raise ValueError("Invalid undo")
        overlay = OVERLAYS / path.name
        if overlay.exists():
            if row["split"] != "train":
                raise ValueError(path)
            with np.load(overlay) as a:
                j = a["index"]
                if updated["motion_vectors"].reshape(-1, 2)[j].any():
                    raise ValueError("Hold disagreement")
                np.testing.assert_array_equal(
                    updated["disocclusion"].reshape(-1)[j], a["disocclusion"]
                )
                info["hold"] = len(j)
    elif (OVERLAYS / path.name).exists():
        raise ValueError("Missed hold")
    write_undo(backup, info, ix, prior)
    return info


def read_info(path):
    with np.load(path) as a:
        return json.loads(str(a["info"]))


def metadata(path, info, row):
    m = json.loads(info["metadata"])
    m.update(
        motion_version=1,
        motion_guide_version=2,
        stationary_motion_ids=info["static"],
        motion_guide_fingerprint=fingerprint(path),
        size_mb=round(path.stat().st_size / 2**20, 2),
    )
    fixed = [row["objects"][str(i)]["object"] for i in info["static"]]
    m["stationary_motion_shapes"] = fixed
    m["repaired_vertex_positions"] = info["position"]
    m["legacy_shading_may_move"] = bool(info["position"])
    if m["has_moving_light"]:
        m["requested_moving_light"] = True
        seen = any(k.startswith("light_") for k in fixed)
        m["has_moving_light"] = False if seen else None
        m["light_motion_evidence"] = (
            "stationary primary hits" if seen else "legacy request unverified"
        )
    return json.dumps(m, indent=2) + "\n"


def migrate(path, row, backup, copier, action):
    from scripts.refresh_train_albedo import replace_members

    if shutil.disk_usage(DATA).free < 12 * 2**30:
        raise RuntimeError("Insufficient disk space")
    if action == "stage" and not backup.exists():
        return stage(path, row, backup)
    info = read_info(backup)
    if (
        info["name"] != path.stem
        or row["source"] != info["source"]
        or info["part"] != row["split"]
        or path.is_symlink()
        or members(path) != info["other"]
    ):
        raise ValueError(path)
    if action == "stage":
        return info
    dest = path.with_suffix(".json")
    meta = dest.read_text()
    undo = action == "restore"
    if meta != info["metadata"] and meta != metadata(path, info, row):
        raise ValueError(f"Unexpected metadata {dest}")
    if info["static"]:
        current = read(path)
        actual = checks(current)
        expected = info["before" if undo else "after"]
        if actual != expected:
            if action == "audit":
                raise ValueError(f"Wrong digest {path}")
            if actual != info["after" if undo else "before"]:
                raise ValueError(path)
            if undo:
                with np.load(backup) as a:
                    updated = reverse(current, a["index"], a)
            else:
                if fingerprint(path) != info["source"]:
                    raise ValueError(path)
                updated, _ = corrected(path, info["static"], current, row)
            if checks(updated) != expected:
                raise ValueError("Replacement digest mismatch")
            replace_members(
                path,
                {k: v for k, v in updated.items() if expected[k] != actual[k]},
                copier,
            )
        if members(path) != info["other"]:
            raise ValueError("Unrelated ZIP member changed")
    if (undo or not info["static"]) and fingerprint(path) != info["source"]:
        raise ValueError(path)
    target = info["metadata"] if undo else metadata(path, info, row)
    if meta != target:
        if action == "audit":
            raise ValueError(dest)
        put(dest, target.encode())
    return info


def cache(name, part, copier):
    from scripts.refresh_train_albedo import replace_members
    from temporal_denoiser.scripts.prepare_paired_clips import ROOT, crop_windows

    positions = crop_windows(part, json.loads(SPLIT.read_text())[part].index(name))
    items = [(ROOT / part / f"{name}_{j}.npz", w) for j, w in enumerate(positions)]
    if part == "validation":
        items.append((ROOT.parent / "stage4_val_1729" / (name + ".npz"), positions[0]))
        for folder in ("stage4_high_spp", "stage4_high_spp_v2"):
            items.append(
                (
                    ROOT.parent / folder / (name + ".npz"),
                    (slice(0, 6), slice(None), slice(None)),
                )
            )
    items = [(p, w) for p, w in items if p.exists()]
    if not items:
        return 0, 0
    with np.load(DATA / (name + ".npz")) as a:
        fields = {k: a[k] for k in (*FIELDS, "normal")}
    count = 0
    for p, w in items:
        with np.load(p) as old:
            np.testing.assert_array_equal(old["normal"], fields["normal"][w])
            if not np.array_equal(old["depth"], fields["depth"][w]):
                with np.load(BACKUP / (name + ".npz")) as undo:
                    alt = fields["depth"].copy()
                    alt.reshape(-1)[undo["index"]] = undo["depth"]
                    np.testing.assert_array_equal(old["depth"], alt[w])
            updates = {
                k: fields[k][w]
                for k in FIELDS
                if k in old and not np.array_equal(old[k], fields[k][w])
            }
            if "motion_vectors" not in old:
                raise ValueError(p)
        if updates:
            replace_members(p, updates, copier)
            count += 1
    return len(items), count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["stage", "apply", "audit", "restore", "cache"])
    p.add_argument("plans", type=Path)
    p.add_argument("copier", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    BACKUP.mkdir(exist_ok=True)
    split = partitions()
    names = (
        sorted(split) if args.ids is None else [f"train_v2_{i:03}" for i in args.ids]
    )
    records = []
    for name in names:
        if args.action == "cache":
            result = cache(name, split[name], args.copier)
            if result[0]:
                print(name, *result, flush=True)
            continue
        row = json.loads((args.plans / (name + ".json")).read_text())
        if row["name"] != name or split[name] != row["split"]:
            raise ValueError(name)
        info = migrate(
            DATA / (name + ".npz"),
            row,
            BACKUP / (name + ".npz"),
            args.copier,
            args.action,
        )
        summary = {
            k: info[k]
            for k in ("name", "part", "changed", "flow", "position", "dis", "hold")
        }
        for mode in ("static", "stale_vertices", "moving", "deforming"):
            summary[mode] = sum(decision(v) == mode for v in row["objects"].values())
        summary.update(
            original_ray_error=row["before_px"],
            repaired_ray_error=row["after_px"],
            inconsistent_hits=row["bad_px"],
            hits=row["n_hits"],
        )
        summary["current"] = fingerprint(DATA / (name + ".npz"))
        summary["source"] = info["source"]
        records.append(summary)
        print(name, info["changed"], info["dis"], flush=True)
    if args.report and records:
        with args.report.open("w") as stream:
            out = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            out.writeheader()
            out.writerows(records)


if __name__ == "__main__":
    main()
