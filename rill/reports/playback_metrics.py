"""Display-space diagnostics for the ten-panel DaND videos, including relighting."""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np

from rill.playback import sha
from src.video_paths import DAND


def read(r):
    path = DAND / (r["stem"].removeprefix("standard_") + ".mp4")
    if sha(path) != r["sha256"]:
        raise ValueError(path)
    # Split the label bars away before averaging. 512 and 2560 are divisible by 8.
    graph = (
        "split=2[a][b];[a]crop=2560:512:0:30[top];[b]crop=2560:512:0:572[bottom];"
        "[top][bottom]vstack=inputs=2,scale=320:128:flags=area,format=rgb24"
    )
    data = subprocess.check_output(
        [
            ff.get_ffmpeg_exe(),
            "-v",
            "error",
            "-threads",
            "3",
            "-i",
            str(path),
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            graph,
            "-f",
            "rawvideo",
            "-",
        ]
    )
    pixels = np.frombuffer(data, "u1").reshape(120, 2, 64, 5, 64, 3)
    return pixels.transpose(1, 3, 0, 2, 4, 5).reshape(10, 120, 64, 64, 3).astype("f4")


def measure(r):
    x = read(r)
    ref = x[-1]
    result = []
    # Screen-space stability in regions with little reference change. Omit startup.
    d = x[:, 16:] - x[:, 12:-4]
    quiet = np.abs(d[-1]).max(-1) <= 3
    if not quiet.any():
        raise ValueError(r["scene"])
    for i, name in enumerate(r["order"][:-1]):
        row = {
            "scene": r["scene"],
            "spp": r["spp"],
            "method": name,
            "quiet_blocks": int(quiet.sum()),
            "quiet_change": float(abs(d[i] - d[-1])[quiet].mean()),
            "quiet_rms": float(np.sqrt(((d[i] - d[-1])[quiet] ** 2).mean())),
        }
        if r["scene"].startswith("14_"):
            # Camera locked through frame 58. Select solely by the reference.
            active = np.ptp(ref[10:59], axis=0).max(-1) >= 40
            delta = x[i, 18:59][:, active] - x[i, 10:51][:, active]
            target = ref[18:59][:, active] - ref[10:51][:, active]

            # Compare exactly 37 frames for every tested delay. Subtract the
            # average of each color at each location to remove constant bias.
            def center(a, mask=active):
                q = a[:, mask]
                return q - q.mean(0)

            obs = center(x[i, 22:59])
            lags = [
                float(abs(obs - center(ref[22 - k : 59 - k])).mean()) for k in range(13)
            ]
            row.update(
                active_blocks=int(active.sum()),
                light_change_mae=float(abs(delta - target).mean()),
                light_amplitude=float((delta * target).sum() / (target**2).sum()),
                best_delay_frames=int(np.argmin(lags)),
                centered_mae=lags[0],
            )
        result.append(row)
    print("Measured", r["stem"], flush=True)
    return result


if __name__ == "__main__":
    root = Path("rill/results")
    films = json.loads((root / "dand.js").read_text().split(" = ", 1)[1])
    with ThreadPoolExecutor(3) as pool:
        rows = [
            y
            for x in pool.map(measure, [r for r in films if r["family"] == "standard"])
            for y in x
        ]
    if len(rows) != 288:
        raise ValueError("Incomplete panel measurements")
    with (root / "playback_metrics.csv").open("w") as f:
        writer = csv.DictWriter(
            f, dict.fromkeys(k for row in rows for k in row), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    for spp in (1, 4):
        for r in rows:
            if r["spp"] == spp and "best_delay_frames" in r:
                clip = [
                    q["quiet_change"]
                    for q in rows
                    if q["spp"] == spp and q["method"] == r["method"]
                ]
                print(
                    spp,
                    r["method"],
                    round(float(np.mean(clip)), 3),
                    *[
                        round(r[k], 3)
                        for k in (
                            "light_change_mae",
                            "light_amplitude",
                            "best_delay_frames",
                            "centered_mae",
                        )
                    ],
                )
