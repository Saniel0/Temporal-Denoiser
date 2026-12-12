"""Audit ordered dispatches for the 24 RR scaling captures, without an NGX installation."""

import argparse
import csv
import json
from pathlib import Path


def summarize(folder):
    runs = json.loads((folder / "runs.json").read_text())
    extents = {
        (960, 960),
        (960, 1440),
        (960, 1920),
        (1280, 1280),
        (1280, 1920),
        (1920, 1920),
    }
    expected = {(h, i, o) for h in (0, 4, 5, 6) for i, o in extents}
    by_input, by_target, hashes = {}, {}, {}
    table = []
    for r in runs:
        hint = r["hint"]
        w, h = r["input"]
        tw, th = r["output"]
        expected.remove((hint, w, tw))
        if w * 9 != h * 16 or tw * 9 != th * 16:
            raise ValueError(r["run"])
        rr2 = hint in (0, 6)
        if rr2 and hashes.setdefault((w, tw), r["sha256"]) != r["sha256"]:
            raise ValueError("Default and F disagree " + r["run"])
        with (folder / (r["run"] + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        for frame in range(4):
            launches = [a for a in rows if int(a["frame"]) == frame]
            if len(launches) != r["kernels"][frame]:
                raise ValueError("Incomplete trace " + r["run"])
            # These captures consistently use blocks of 32 x 1 x {1,2,4,8}
            # for the encoder and decoder. Some CUPTI labels repeat.
            core = [k for k, a in enumerate(launches) if a["block"].startswith("32x1x")]
            begin, end = core[0], core[-1] + 1
            if core != list(range(begin, begin + (16 if rr2 else 11))):
                raise ValueError("Unexpected launch order " + r["run"])

            def signature(seq):
                return tuple(
                    (a["grid"], a["block"], a["registers"], a["shared"]) for a in seq
                )

            sig = signature(launches[begin:end])
            if sig != by_input.setdefault((hint, frame, w), sig):
                raise ValueError("Core changed with target " + r["run"])
            dependent = launches[end:] if rr2 else launches[:begin]
            if rr2 and frame:
                dependent = [launches[0]] + dependent
            value = signature(dependent)
            if value != by_target.setdefault((hint, frame, tw), value):
                raise ValueError(
                    "Output-dependent grids changed with input " + r["run"]
                )

            def grids(seq):
                return " ".join(a["grid"].removesuffix("x1") for a in seq)

            table.append(
                [
                    hint,
                    w,
                    h,
                    tw,
                    th,
                    frame,
                    grids(launches[:begin]),
                    grids(launches[begin : begin + 6]),
                    grids(launches[begin + 6 : end]),
                    grids(launches[end:]),
                ]
            )
    if expected:
        raise ValueError(f"Missing runs {expected}")
    with (folder / "grids.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "hint",
                "width",
                "height",
                "target_width",
                "target_height",
                "frame",
                "before",
                "contracting",
                "expanding",
                "after",
            ]
        )
        writer.writerows(sorted(table))
    print(len(table), "frames checked,", len(hashes), "default/F output matches")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=Path("rill/results/rr_grid"), nargs="?")
    summarize(p.parse_args().folder)
