"""Freeze the three checkpoints for the full scene suite from held-out quality and timing."""

import json
from pathlib import Path

RUN = Path(__file__).parent


def select():
    shortlist = json.loads((RUN / "memory_shortlist.json").read_text())
    timings = json.loads((RUN / "memory_timing_candidates.json").read_text())
    costs = shortlist["scores"]
    compact = "phase4_compact_792"
    native = shortlist["fully_native"]
    p95 = {}
    for key in shortlist["timing"]:
        entry = timings[key]
        if not entry["engine_prefix"].endswith("_comparison_renderer"):
            raise RuntimeError(f"Missing idle comparison for {key}")
        (row,) = (r for r in entry["timings"] if r["mode"] == "synchronized_wall")
        if int(row["frames"]) != 3840:
            raise RuntimeError(f"Incomplete timing for {key}")
        p95[key] = float(row["p95_ms"])

    # A working definition for comparing a modest overrun with the fast anchor.
    # Slower quality-oriented alternatives remain in the evaluation.
    nearby = [k for k in p95 if k in costs and p95[k] <= 2.5]
    primary = min(nearby, key=costs.get) if nearby else min(p95, key=p95.get)
    alternatives = list(
        dict.fromkeys(
            [
                compact,
                native,
                shortlist["practical"],
                shortlist["by_family"]["compact_blob10"],
                shortlist["mixed"],
            ]
        )
    )
    alternatives = [k for k in alternatives if k != primary]
    if native in alternatives:
        extras = [next(k for k in alternatives if k != native), native]
    else:
        extras = alternatives[:2]
    record = {
        "selected": primary,
        "hybrid-alternate": extras[0],
        "hybrid-native": extras[1],
        "fully_native": native,
        "p95_ms": p95,
        "engine_prefix": timings[primary]["engine_prefix"],
        "selection": "Minimum held-out mottle, noise and detail cost among measured synchronized p95 up to 2.5 ms. If all exceed it, select the fastest p95.",
        "validation_costs": costs,
    }
    output = RUN / "selected_memory.json"
    if output.is_file() and json.loads(output.read_text()) != record:
        raise RuntimeError(
            "The test checkpoint mapping already exists with different inputs"
        )
    output.write_text(json.dumps(record, indent=2) + "\n")
    return [primary, *extras]


if __name__ == "__main__":
    print(" ".join(select()))
