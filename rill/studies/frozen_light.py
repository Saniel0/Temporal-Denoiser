"""Render a frozen test-only pose for temporal-response measurements."""

import argparse
from pathlib import Path

import numpy as np

N = 96
NAME = "15_lantern_alley"
POSE = 79
SEED = 832100000


def main(dst):
    from src.rendering.renderer import SequenceRenderer, ensure_mitsuba_variant
    from src.rendering.scenarios import build_scenario

    ensure_mitsuba_variant()
    import mitsuba as mi

    if dst.exists():
        raise FileExistsError(dst)
    scene, move, guides, _ = build_scenario(NAME, width=512, height=512, num_frames=120)
    renderer = SequenceRenderer(scene, 512, 512, roughness_overrides=guides)
    sample = renderer.render_sequence(
        1,
        reference_spp=1024,
        include_8spp=False,
        base_seed=SEED,
        update_fn=lambda sc, p, _: move(sc, p, POSE),
        qmc_reference=True,
    )
    data = {
        k: sample[k][0]
        for k in (
            "normal",
            "depth",
            "roughness",
            "position",
            "instance_id",
            "c2w",
            "reference",
            "albedo",
        )
    }
    data["x_fov"] = float(sample["x_fov"].item())
    with np.load(Path("data/test") / (NAME + ".npz")) as z:
        np.testing.assert_allclose(
            z["c2w"][POSE], data["c2w"], rtol=1.0e-5, atol=1.0e-5
        )
        # Compact object numbers can be assigned in a different order between
        # processes. Check both the partition and the physical guides.
        old = z["instance_id"][POSE]
        new = data["instance_id"]
        keys = np.unique(np.stack((old.ravel(), new.ravel()), 1), axis=0)
        print(
            "IDs",
            float((old == new).mean()),
            len(keys),
            len(np.unique(old)),
            len(np.unique(new)),
            flush=True,
        )
        for field in ("depth", "roughness", "normal", "albedo"):
            rate = np.isclose(
                z[field][POSE], data[field], rtol=1.0e-4, atol=1.0e-4
            ).mean()
            print(field, rate, flush=True)
            if rate < 0.999:
                raise ValueError(f"{field} mismatch")
        if (
            not np.array_equal(old == 0, new == 0)
            or len(keys) != len(np.unique(old))
            or len(keys) != len(np.unique(new))
        ):
            raise ValueError("Different object partition")
        data["second_ref"] = z["reference"][POSE]
        print("Matched pose", POSE, flush=True)
    paths = np.empty((2, N, 512, 512, 3), "f2")
    for j in range(2):
        for i in range(N):
            v = np.asarray(mi.render(scene, spp=1, seed=SEED + 50000 + j * 1000 + i))
            if not np.isfinite(v).all():
                raise ValueError("Invalid ray")
            paths[j, i] = np.clip(v, 0, 65504)
        print(
            j,
            float(paths[j].mean(dtype="f8") / data["reference"].mean(dtype="f8")),
            flush=True,
        )
    if np.array_equal(paths[0], paths[1]):
        raise ValueError("Duplicated streams")
    with dst.open("xb") as f:
        np.savez(f, **data, rays=paths, seed=SEED, pose=POSE)
    print(dst, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
