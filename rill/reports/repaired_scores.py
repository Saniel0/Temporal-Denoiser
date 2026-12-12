"""Evaluate the additional checkpoints on the seven rebuilt scenes, then join by ID."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from rill.datasets.rebuild_tests import LEGACY, RENDER, REPORT, TARGET
from rill.evaluate import predict, stats, tensor
from rill.model import load
from rill.reports.comparison import read
from rill.studies.regions import save


@torch.inference_mode()
def supplement(weights, extended=False):
    from src.data.dataset import load_sequence_npz

    if not TARGET.is_dir() or len(list(TARGET.glob("*.npz"))) != 16:
        raise ValueError("The rebuilt suite has not been published")
    models = {p.stem: load(p, "cuda", True) for p in weights}
    if not models or len(models) != len(weights):
        raise ValueError("Provide unique checkpoint stems")
    for number in RENDER:
        (path,) = TARGET.glob(f"{number:02d}_*.npz")
        if path.is_symlink() or not (REPORT / (path.stem + ".json")).is_file():
            raise ValueError(path)
        seq = load_sequence_npz(path, spp=1)
        del seq["samples_4spp"]
        ref = tensor(seq["reference"], "cuda")
        flow = tensor(seq["motion_vectors"], "cuda")
        dis = torch.as_tensor(seq["disocclusion"], device="cuda")[:, None]
        rows = []
        for name, model in models.items():
            value = predict(model, seq)
            rows.append(
                {"scene": path.stem, "model": name, **stats(value, ref, flow, dis)}
            )
        dst = REPORT / (path.stem + ("_extra.csv" if extended else "_more.csv"))
        tmp = dst.with_suffix(".partial")
        save(tmp, rows)
        tmp.replace(dst)
        print(path.stem, len(rows), flush=True)
        del seq, ref, flow, dis, value
    for p in TARGET.glob("*.npz"):
        if int(p.name[:2]) not in RENDER and p.resolve() != (LEGACY / p.name).resolve():
            raise ValueError(p)


def include_current(root, result, models, scenes):
    """Add complete corrected-only experiments. Require exact agreement on controls."""
    controls = {
        (r["scene"], r["model"]): r for r in result if r["model"] in ("RR", "ReLAX")
    }
    if len(controls) != 2 * len(scenes):
        raise ValueError("Missing controls in the restored suite")
    for path in sorted(root.glob("*/corrected.csv")):
        name = path.parent.name
        if name in models:
            raise ValueError(f"Duplicate checkpoint {name}")
        rows = read(path)
        keys = {(s, m) for s in scenes for m in ("RR", "ReLAX", "Rill")}
        for row in rows:
            key = row["scene"], row["model"]
            keys.remove(key)
            if set(row) != set(result[0]):
                raise ValueError(f"Metric fields differ in {path}")
            if row["model"] == "Rill":
                result.append({**row, "model": name})
            elif row != controls[key]:
                raise ValueError(f"Different control in {path} at {key}")
        if keys:
            raise ValueError(f"Incomplete suite {path}")
        models.append(name)
    result.sort(key=lambda r: (r["scene"], r["model"]))
    models.sort()


def merge(root, extended=False, latest=False):
    extended = extended or latest
    # Source the model inventory and path from measured, completed originals.
    original = {}
    paths = sorted(root.rglob("test.csv"))
    if extended:
        paths.extend(sorted(root.glob("*/stress.csv")))
    for path in paths:
        timing = path.with_name("latency.json")
        name = (
            Path(json.loads(timing.read_text())["model"]).stem
            if timing.exists()
            else path.parent.name
        )
        for row in read(path):
            label = name if row["model"] == "Rill" else row["model"]
            key = (row["scene"], label)
            value = {**row, "model": label}
            if original.setdefault(key, value) != value:
                raise ValueError(f"Different controls at {key}")
    models = sorted({m for _, m in original})
    scenes = sorted({s for s, _ in original})
    if [int(s[:2]) for s in scenes] != list(range(1, 17)):
        raise ValueError("Original inventory mismatch")
    result = []
    for s in scenes:
        if int(s[:2]) in RENDER:
            rows = read(root / "repaired" / (s + ".csv")) + read(
                root / "repaired" / (s + "_more.csv")
            )
            if extended:
                rows.extend(read(root / "repaired" / (s + "_extra.csv")))
            if {r["scene"] for r in rows} != {s} or sorted(
                r["model"] for r in rows
            ) != models:
                raise ValueError(f"Wrong set of reruns in {s}")
        else:
            rows = [original[s, m] for m in models]
        result.extend(rows)
    if len(original) != len(result) or len(result) != len(models) * 16:
        raise ValueError("Missing or repeated method")
    if latest:
        include_current(root, result, models, scenes)
    metrics = [k for k in result[0] if k not in ("scene", "model", "trail_samples")]
    averages = []
    for m in models:
        summary = {"model": m}
        for field in metrics:
            xs = [float(r[field]) for r in result if r["model"] == m and r[field]]
            if not xs:
                raise ValueError(field)
            summary[field] = mean(xs)
            summary[field + "_n"] = len(xs)
        averages.append(summary)
    for k in metrics:
        if len({r[k + "_n"] for r in averages}) != 1:
            raise ValueError(k)
    if extended:
        for r in averages:
            paths = [root / r["model"] / name for name in ("speed.json", "perf.json")]
            if latest:
                paths.append(root / r["model"] / "deployment.json")
            if r["model"] not in ("RR", "ReLAX"):
                paths.extend(
                    p
                    for p in root.rglob("latency.json")
                    if Path(json.loads(p.read_text())["model"]).stem == r["model"]
                )
                (timing,) = [p for p in paths if p.exists()]
                data = json.loads(timing.read_text())
                if Path(data["model"]).stem != r["model"]:
                    raise ValueError(timing)
                for s, clip in data["clips"].items():
                    for backend in ("trt", "eager"):
                        for level in ("p50", "p95"):
                            r[f"{backend}_{s[:2]}_{level}_ms"] = clip.get(
                                backend, {}
                            ).get(level)
        fields = list(dict.fromkeys(k for r in averages for k in r))
        averages = [{k: r.get(k) for k in fields} for r in averages]
    stem = "latest" if latest else "expanded" if extended else ""
    save(root / "repaired" / ((stem or "all") + ".csv"), result)
    save(root / "repaired" / ((stem + "_" if stem else "") + "means.csv"), averages)
    print("New suite", len(result), len(models))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", nargs="*", type=Path)
    p.add_argument(
        "--extended",
        action="store_true",
        help="Include supplemental experiments and timing",
    )
    p.add_argument(
        "--latest",
        action="store_true",
        help="Include all additional 16-scene trials with verified controls and timings",
    )
    args = p.parse_args()
    if args.latest and args.weights:
        p.error("--latest is for merging completed trials only")
    if args.weights:
        supplement(args.weights, args.extended)
    merge(Path(__file__).resolve().parents[1] / "results", args.extended, args.latest)
