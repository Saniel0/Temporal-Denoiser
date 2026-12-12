"""Form a validation shortlist across spatial resolution, RGB encoding and temporal reuse."""

import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).parent


def shortlist():
    studies = [
        "memory_validation",
        "full_native_validation",
        "blob_validation",
        "reuse_phase4_compact_792_validation",
        "reuse_band_phase4_compact_792_validation",
        "reuse_full_native_atrous8_1056_validation",
    ]
    pool = {}
    for s in studies:
        d = json.loads((RUN / (s + ".json")).read_text())
        pool.update({k: v for k, v in d.items() if isinstance(v, dict) and "1" in v})
    compact = pool["phase4_compact_792"]

    def rank(k):
        v = pool[k]
        ratios = {
            n: np.asarray([v[s][n] / compact[s][n] for s in ("1", "4")])
            for n in ("flat_mottle", "seed_noise", "strong_edge", "contrast_transfer")
        }
        cost = (
            0.50 * ratios["flat_mottle"]
            + 0.15 * ratios["seed_noise"]
            + 0.175 * ratios["strong_edge"]
            + 0.175 / ratios["contrast_transfer"]
        ).mean()
        return float(cost)

    families = (
        "phase4_compact",
        "phase4_memory",
        "native_spatial",
        "native_luma",
        "native_history",
        "full_native8",
        "full_native_atrous8",
        "compact_point",
        "compact_blob10",
    )
    by_family = {
        f: min((k for k in pool if k.rsplit("_", 1)[0] == f), key=rank)
        for f in families
    }
    tuned = [
        json.loads((RUN / (s + ".json")).read_text())["selected"] for s in studies[3:]
    ]
    mixed = min(
        (
            by_family[f]
            for f in (
                "phase4_memory",
                "native_spatial",
                "native_luma",
                "native_history",
            )
        ),
        key=rank,
    )
    native = min(
        [by_family["full_native8"], by_family["full_native_atrous8"], tuned[-1]],
        key=rank,
    )
    practical = min(
        [
            by_family["phase4_compact"],
            *tuned[:2],
            by_family["compact_point"],
            by_family["compact_blob10"],
            mixed,
        ],
        key=rank,
    )
    # Time each distinct implementation represented by the principal comparisons.
    # A linked temporal setting also needs its source checkpoint for matched lag tests.
    timings = list(
        dict.fromkeys(
            [
                by_family["phase4_compact"],
                by_family["phase4_memory"],
                mixed,
                by_family["native_spatial"],
                native,
                by_family["full_native_atrous8"],
                by_family["compact_point"],
                by_family["compact_blob10"],
                *tuned[:2],
            ]
        )
    )
    contenders = list(
        dict.fromkeys(
            [
                "phase4_compact_792",
                practical,
                mixed,
                native,
                by_family["compact_blob10"],
            ]
        )
    )
    return {
        "by_family": by_family,
        "temporal_selections": tuned,
        "timing": timings,
        "contenders": contenders,
        "mixed": mixed,
        "fully_native": native,
        "practical": practical,
        "scores": {k: rank(k) for k in dict.fromkeys([*by_family.values(), *tuned])},
    }


if __name__ == "__main__":
    record = shortlist()
    (RUN / "memory_shortlist.json").write_text(json.dumps(record, indent=2))
    print(" ".join(record["timing"]), flush=True)
