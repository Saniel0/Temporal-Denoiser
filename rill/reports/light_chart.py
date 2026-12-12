"""Reduce paired probe results to the offline lighting viewer."""

import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def traces(folder):
    raw = read(folder / "curve.csv")
    table = {}
    for stats in read(folder / "steady.csv"):
        key = stats.pop("model")
        values = {k: float(v) for k, v in stats.items()}
        sel = [r for r in raw if r["model"] == key]
        if len(sel) != 384:
            raise ValueError((folder, key, len(sel)))
        for axis in ("color", "energy"):
            positions = {}
            for r in sel:
                if r["axis"] != axis:
                    continue
                idx = int(r["stream"]), int(r["frame"])
                if idx in positions:
                    raise ValueError("Repeated probe row")
                positions[idx] = float(r["response"])
            pair = np.array([[positions[j, i] for i in range(96)] for j in range(2)])
            avg = pair.mean(0)
            if np.max(abs(pair[:, :24])) > 1.0e-4:
                raise ValueError("Pre-step response")
            # RMS of the four phase means after subtracting DC and ignoring
            # two cycles of transition. This includes an out-of-phase response.
            phase = avg[80:].reshape(-1, 4).mean(0)
            values[axis + "_rapid"] = float(phase.std())
            values[axis] = avg.round(6).tolist()
        if key in table:
            raise ValueError("Duplicate method")
        table[key] = values
    return table


def export(root):
    data = {"still": traces(root), "tracking": {}}
    for path in sorted(root.glob("*/steady.csv")):
        split = "tracking" if path.parent.name.startswith("tracking") else "still"
        for k, r in traces(path.parent).items():
            if k in data[split]:
                raise ValueError((path, k))
            data[split][k] = r
    for path in sorted(root.glob("*/memory.csv")):
        split = "tracking" if path.parent.name.startswith("memory_moving") else "still"
        field = "warm" if path.parent.name == "warm" else "history"
        rows = read(path)
        for key in sorted({r["model"] for r in rows}):
            # The translated memory probe also runs the default and ReLAX.
            # The response chart only offers methods with step data.
            if key not in data[split]:
                continue
            stats = data[split][key]
            if field in stats:
                raise ValueError((path, key))
            stats[field] = {}
            for axis in ("pixel", "energy", "color"):
                series = [r for r in rows if r["model"] == key and r["axis"] == axis]
                if [int(r["common"]) for r in series] != list(range(49)):
                    raise ValueError((path, key, axis))
                v = np.array([float(r["past_share"]) for r in series])
                if not (v[0] > 0.999 and np.all((v >= 0) & (v <= 1))):
                    raise ValueError((path, key, axis, v))
                stats[field][axis] = v.round(7).tolist()
    if "RR-F" in data["still"] and "RR" in data["still"]:
        for axis in ("color", "energy"):
            np.testing.assert_allclose(
                data["still"]["RR-F"][axis], data["still"]["RR"][axis], atol=1.0e-5
            )
    (root / "response.js").write_text(
        "window.responseData = " + json.dumps(data, allow_nan=False) + "\n"
    )
    for mode, methods in data.items():
        print(mode, list(methods))


if __name__ == "__main__":
    export(Path(__file__).resolve().parents[1] / "results" / "lighting")
