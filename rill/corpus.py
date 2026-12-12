"""Audit the release without storing ray data. Run from the repository root."""

import argparse
import json
from pathlib import Path

from rill.playback import sha

MANIFEST = Path("rill/results/dataset_manifest.json")
WEIGHTS = Path("results/weights/rill")


def assets():
    root = Path("assets")
    paths = [root / "train_meshes/spot.obj", *root.glob("hdris/*.exr")]
    paths.extend(
        p
        for p in (root / "scenes").rglob("*")
        if p.is_file()
        and p.parts[2] in {"car2", "spaceship", "volumetric-caustic", "veach-ajar"}
        and not p.name.startswith((".", "TungstenRender"))
        and p.suffix.lower() not in {".txt", ".zip"}
    )
    return {p.as_posix(): sha(p) for p in sorted(paths)}


def snapshot():
    import numpy as np

    from rill.datasets import audit, facets, luminous, rigid_clips
    from rill.datasets.flow_repair import fingerprint
    from src.data.dataset import albedo_guide_version, capture_signature
    from src.rendering.scenarios import SCENARIOS

    split, meta = audit.metadata()
    if split != luminous.expanded() or split != json.loads(
        luminous.EXTENDED.read_text()
    ):
        raise ValueError("Check main dataset and extension split")
    train = []
    for part in ("train", "validation"):
        for name in split[part]:
            m = meta[name]
            archive = audit.DATA / (name + ".npz")
            if m.get("motion_guide_version", m.get("motion_version")) != 2:
                raise ValueError(name)
            if "motion_guide_version" in m and fingerprint(archive) != m.get(
                "motion_guide_fingerprint"
            ):
                raise ValueError(name)
            row = {
                k: m[k]
                for k in (
                    "name",
                    "seed",
                    "archetype",
                    "real_scene",
                    "cam_speed_tier",
                    "cam_motion_profile",
                    "dyn_motion_profile",
                    "static_cam",
                    "moving_hair",
                    "has_moving_light",
                    "motion_version",
                    "motion_guide_version",
                    "legacy_shading_may_move",
                    "generator",
                )
                if k in m
            }
            row.update(
                split=part,
                ray_seed=m.get("ray_seed", m["seed"] + 7),
                reference_sampler=m.get(
                    "reference_sampler",
                    "multijitter" if name in luminous.IDS else "unrecorded",
                ),
                signature=capture_signature(archive),
            )
            train.append(row)
    test = []
    for name in sorted(SCENARIOS):
        path = Path("data/test") / (name + ".npz")
        m = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as a:
            guide = albedo_guide_version(a)
        # 01 and 02 have the original marker. See the first-hit replay in archives.md.
        if guide != m.get("albedo_guide_version", 1) or (
            guide != 2 and not (guide == 1 and name.startswith(("01_", "02_")))
        ):
            raise ValueError(name)
        if (
            m["name"],
            m["width"],
            m["height"],
            m["num_frames"],
            m["reference_spp"],
        ) != (name, 512, 512, 120, 1024):
            raise ValueError(name)
        test.append(
            {
                "name": name,
                "base_seed": m["base_seed"],
                "albedo_guide_version": guide,
                "motion_version": m.get("motion_version"),
                "reference_sampler": m.get("reference_sampler"),
                "signature": capture_signature(path),
            }
        )
    if len(test) != 16:
        raise ValueError("Incomplete test definitions")
    supplements = {}
    for family, module in (("facets", facets), ("rigid", rigid_clips)):
        items = []
        for part in ("train", "validation"):
            for i, clip in enumerate(module.clips(part)):
                p = clip[0] if family == "facets" else clip
                items.append(
                    dict(**module.recipe(part, i), signature=capture_signature(p))
                )
        if len(items) != (20 if family == "facets" else 16):
            raise ValueError(family)
        supplements[family] = items
    return dict(assets_sha256=assets(), main=train, test=test, **supplements)


def weights():
    import torch

    from rill.model import load
    from rill.screening import MODELS

    for folder, names in (
        (WEIGHTS, MODELS),
        (WEIGHTS / "initializers", ("crest", "linen")),
    ):
        selection = json.loads((folder / "selection.json").read_text())
        if set(selection) != set(names):
            raise ValueError(folder)
        for name in names:
            record = selection[name]
            path = folder / (name + ".pt")
            if sha(path) != record["sha256"]:
                raise ValueError(name)
            net = load(path)
            if sum(p.numel() for p in net.parameters()) != record["parameters"]:
                raise ValueError(name)
            with torch.inference_mode():
                color = torch.full((1, 3, 64, 96), 0.2)
                flow = torch.zeros_like(color[:, :2])
                state = net.empty_state(color)
                for _ in range(2):
                    out, state = net(
                        color,
                        color,
                        color,
                        torch.ones_like(color[:, :1]),
                        color[:, :1],
                        flow,
                        state,
                    )
                    if out.shape != color.shape or not torch.isfinite(out).all():
                        raise ValueError(name)
            print(name, record["validation_step"], "ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", action="store_true")
    mode.add_argument("--assets", action="store_true")
    mode.add_argument(
        "--record", type=Path, help="Write a new inventory, refusing existing files"
    )
    args = parser.parse_args()
    if args.weights:
        return weights()
    if args.assets:
        expected = json.loads(MANIFEST.read_text())["assets_sha256"]
        found = assets()
        diff = sorted(
            k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k)
        )
        if diff:
            raise ValueError(f"Different or missing assets {diff}")
        print(len(expected), "asset hashes verified")
        return
    record = snapshot()
    if args.record:
        with args.record.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    else:
        expected = json.loads(MANIFEST.read_text())
        diff = [k for k in record if record[k] != expected[k]]
        if diff:
            raise ValueError(f"Sections differ from the published capture {diff}")
    print({k: len(v) for k, v in record.items()})


if __name__ == "__main__":
    main()
