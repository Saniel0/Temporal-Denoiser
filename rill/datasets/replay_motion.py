"""Reproduce the recorded fixed-camera motion discrepancy without tracing paths."""

import json

import numpy as np

from rill.datasets.flow_audit import DATA, SPLIT


def replay(key, version):
    from src.rendering.renderer import SequenceRenderer, ensure_mitsuba_variant
    from src.rendering.train_generator import build_random_training_scene

    ensure_mitsuba_variant()
    if key not in json.loads(SPLIT.read_text())["train"]:
        raise ValueError("Expected a training scene")
    meta = json.loads((DATA / (key + ".json")).read_text())
    scene, move, guide, info = build_random_training_scene(
        meta["seed"], 384, 384, 32, meta["archetype"], motion_version=version
    )
    assert info["motion_version"] == version and info["static_cam"]
    renderer = SequenceRenderer(scene, 384, 384, guide)
    with np.load(DATA / (key + ".npz")) as z:
        old = z["depth"]
    frames = []
    ids = []
    for t in range(12):
        move(scene, renderer.params, t)
        renderer.params.update()
        gb = renderer._extract_gbuffers({})
        frames.append(gb["depth"])
        ids.append(gb["instance_id"])
    matches = np.isclose(np.stack(frames), old[: len(frames)], atol=2e-5, rtol=2e-5)
    change = np.abs(frames[0] - frames[-1]) > 1e-4
    return {
        "version": version,
        "match_archive": float(matches.mean()),
        "depth_changes": int(change.sum()),
        "id_changes": int((ids[0] != ids[-1]).sum()),
    }


if __name__ == "__main__":
    a, b = (replay("train_v2_226", v) for v in (1, 2))
    print(json.dumps([a, b], indent=2))
    assert a["match_archive"] > 0.995 and a["id_changes"] == 0 and b["id_changes"] > 100
