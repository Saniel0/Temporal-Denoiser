"""Atomically install the verified test suite, retaining all original captures."""

import argparse
import csv
import ctypes
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

from rill.datasets.rebuild_tests import LEGACY, RENDER, REPORT, TARGET, inspect_bundle

BACKUP = Path("data/test_legacy_v1")
PLAN = REPORT / "installation.json"


def exchange(a, b):
    # This utility runs only on the Linux render host. Both directories stay
    # addressable throughout, including after a crash. Never fall back to
    # removing a directory or installing a partial test set.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:
        n = ctypes.get_errno()
        raise OSError(n, os.strerror(n))
    d = os.open(a.parent, os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(old, new):
    a, b = [json.loads(p.with_suffix(".json").read_text()) for p in (old, new)]
    check = json.loads((REPORT / (old.stem + ".json")).read_text())
    with (REPORT / (old.stem + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    methods = {r["model"] for r in rows}
    if (
        new.is_symlink()
        or new.with_suffix(".json").is_symlink()
        or b["motion_version"] != 2
        or b["albedo_guide_version"] != 2
        or b["reference_spp"] != 1024
        or b["reference_chunk_spp"] != 256
        or b["reference_sampler"] != "multijitter"
        or a["base_seed"] != b["base_seed"]
        or b["base_seed"] != check["base_seed"]
        or check["scene"] != old.stem
        or b["name"] != old.stem
        or len(rows) != 37
        or len(methods) != 37
        or not {"RR", "ReLAX"} <= methods
        or any(r["scene"] != old.stem for r in rows)
        or abs(check["mean8_over_ref"] - 1) > 0.05
        or any(
            check[k]
            for k in (
                "duplicates",
                "bad_depth",
                "bad_normals",
                "albedo_on_miss",
                "ref_identical",
                "identical_miss",
            )
        )
    ):
        raise ValueError(f"Incomplete verification {new}")
    with ZipFile(new) as z:
        if z.testzip() is not None:
            raise ValueError(new)
    return {
        f.name: [digest(f), digest(TARGET / f.name)]
        for f in (old, old.with_suffix(".json"))
    }


def check_version(base, records, version):
    if base.is_symlink():
        raise ValueError(base)
    for name, pair in records.items():
        path = base / name
        if path.is_symlink() or digest(path) != pair[version]:
            raise ValueError(path)


def prepare():
    bundle = inspect_bundle()
    names = {q.name for p in bundle.values() for q in (p, p.with_suffix(".json"))}
    for path in (LEGACY, TARGET):
        if path.is_symlink() or {p.name for p in path.iterdir()} != names:
            raise ValueError(path)
    if any(p.is_symlink() for p in LEGACY.iterdir()):
        raise ValueError(LEGACY)
    records = {}
    for i, old in bundle.items():
        new = TARGET / old.name
        if i in RENDER:
            records.update(validate(old, new))
            print("Verified", old.stem, flush=True)
        elif not all(
            p.samefile(TARGET / p.name) for p in (old, old.with_suffix(".json"))
        ):
            raise ValueError(old)
    if any(a == b for a, b in records.values()):
        raise ValueError("Missing new versions")
    PLAN.with_suffix(".tmp").write_text(json.dumps(records, indent=2) + "\n")
    PLAN.with_suffix(".tmp").replace(PLAN)
    with tempfile.TemporaryDirectory(dir=LEGACY.parent, prefix=".install_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=LEGACY.stat().st_mode & 0o777)
        for name in sorted(names):
            src = (TARGET if name in records else LEGACY) / name
            (stage / name).hardlink_to(src)
        if BACKUP.exists():
            raise FileExistsError(BACKUP)
        stage.rename(BACKUP)
    return records


def run(action):
    if not BACKUP.exists():
        if action != "install":
            raise FileNotFoundError(BACKUP)
        records = prepare()
    else:
        records = json.loads(PLAN.read_text())
    required = {
        p.with_suffix(s).name
        for i, p in inspect_bundle().items()
        if i in RENDER
        for s in (".npz", ".json")
    }
    if set(records) != required:
        raise ValueError(PLAN)
    for path in (LEGACY, BACKUP):
        if {p.name for p in path.iterdir()} != {p.name for p in TARGET.iterdir()}:
            raise ValueError(path)
        if any(
            p.is_symlink()
            or (p.name not in required and not p.samefile(TARGET / p.name))
            for p in path.iterdir()
        ):
            raise ValueError(path)
    version = int(all((LEGACY / n).samefile(TARGET / n) for n in required))
    check_version(LEGACY, records, version)
    check_version(BACKUP, records, 1 - version)
    if action != "audit" and version != int(action == "install"):
        exchange(LEGACY, BACKUP)
        version = 1 - version
        check_version(LEGACY, records, version)
    if action == "audit" and version != 1:
        raise ValueError("Original captures are active")
    print("Default test archive", "corrected" if version else "original", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "audit", "restore"])
    run(parser.parse_args().action)
