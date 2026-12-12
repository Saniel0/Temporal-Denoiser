"""Verify the current DaND grids and index both collections for streaming."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg as ff

from rill.datasets.rebuild_tests import RENDER
from rill.playback import sha
from rill.refresh_videos import LOG
from src.data.dataset import capture_signature
from src.rendering.scenarios import SCENARIOS
from src.video_paths import DAND_SETS

STANDARD = (
    "noisy",
    "A-SVGF",
    "OIDN-High",
    "ReLAX",
    "NPPD-Small",
    "OptiX",
    "RR",
    "DaND",
    "DaND-fast",
    "reference",
)
HYBRID = ("ReLAX", "compact792", "DaND", "reference")
OUT = Path("rill/results/dand.js")


def verify(path, size):
    source = ff.read_frames(str(path), input_params=["-threads", "3"])
    try:
        meta = next(source)
        if tuple(meta["size"]) != size or abs(meta["fps"] - 24) > 0.001:
            raise ValueError(path)
        if sum(1 for frame in source if len(frame) == size[0] * size[1] * 3) != 120:
            raise ValueError(path)
    finally:
        source.close()


def inventory(first):
    records = []
    for scene in sorted(SCENARIOS):
        changed = int(scene[:2]) in RENDER
        if changed == first:
            continue
        signature = capture_signature(Path("data/test") / (scene + ".npz"))
        for spp in (1, 4):
            key = f"{scene}_{spp}spp"
            if changed:
                tag = json.loads((LOG / (key + ".json")).read_text())
                if tag["source"] != signature:
                    raise ValueError(key)
            for i, (family, order, label) in enumerate(
                [("standard", STANDARD, 30), ("hybrid", HYBRID, 32)]
            ):
                folder = DAND_SETS[family]
                path = folder / (key + ".mp4")
                cols = len(order) // 2
                size = (512 * cols, (512 + label) * 2)
                digest = sha(path)
                if changed:
                    if digest != tag["sha256"][i]:
                        raise ValueError(path)
                else:
                    verify(path, size)
                records.append(
                    {
                        "stem": family + "_" + key,
                        "scene": scene,
                        "spp": spp,
                        "family": family,
                        "side": 512,
                        "columns": cols,
                        "size": size,
                        "order": order,
                        "label": label,
                        "frames": 120,
                        "fps": 24,
                        "sha256": digest,
                        "source": signature,
                        "refreshed": changed,
                        "bytes": path.stat().st_size,
                    }
                )
        print("Verified", scene, flush=True)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--unchanged", action="store_true", help="Check unchanged clips in advance"
    )
    args = p.parse_args()
    saved = LOG / "unchanged.json"
    if args.unchanged:
        LOG.mkdir(exist_ok=True, parents=True)
        saved.write_text(json.dumps(inventory(True)))
    else:
        if saved.exists():
            items = json.loads(saved.read_text())
            for r in items:
                folder = DAND_SETS[r["family"]]
                key = r["scene"] + "_" + str(r["spp"]) + "spp"
                if (
                    sha(folder / (key + ".mp4")) != r["sha256"]
                    or capture_signature(Path("data/test") / (r["scene"] + ".npz"))
                    != r["source"]
                ):
                    raise ValueError(key)
        else:
            items = inventory(True)
        items.extend(inventory(False))
        if (
            len({r["stem"] for r in items}) != 64
            or len({r["sha256"] for r in items}) != 64
            or sum(r["refreshed"] for r in items) != 28
        ):
            raise ValueError("Incomplete collections")
        OUT.write_text(
            "window.dand = "
            + json.dumps(sorted(items, key=lambda r: r["stem"]), indent=2)
            + "\n"
        )
        print("Verified", len(items), "videos")
