"""Build the README's four synchronized demos from the two validated collections."""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg as ff
import matplotlib
import numpy as np

from rill.playback import sha
from src.video_paths import DAND, RILL, RILL_GALLERY

MEDIA = Path("docs/media")
SHOTS = {13: "rings", 14: "lightwell", 15: "alley", 16: "medusae"}
PANEL = {
    "ReLAX": "NRD ReLAX",
    "RR": "DLSS 4.5 RR",
    "DaND": "DaND",
    "reference": "1024 spp reference",
    "glint": "Rill / Glint",
    "lattice": "Rill / Lattice",
    "wick": "Rill / Wick",
    "fresco": "Rill / Fresco",
}
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"


def records(name):
    text = Path(f"rill/results/{name}.js").read_text()
    return {r["stem"]: r for r in json.loads(text.split(" = ", 1)[1])}


def encode(inputs, graph, output, *args):
    cmd = [ff.get_ffmpeg_exe(), "-v", "error", "-y"]
    for path in inputs:
        cmd.extend(["-threads", "4", "-i", str(path)])
    subprocess.run(
        [
            *cmd,
            "-filter_complex_threads",
            "3",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-an",
            *args,
            str(output),
        ],
        check=True,
    )


def samples(path, size):
    reader = ff.read_frames(str(path), input_params=["-threads", "4"])
    meta = next(reader)
    if meta["size"] != size or meta["fps"] != 24:
        raise ValueError(f"{path} has wrong size or fps")
    frames = []
    count = 0
    for i, buf in enumerate(reader):
        if i in (0, 40, 79, 119):
            frames.append(np.frombuffer(buf, np.uint8).reshape(size[1], size[0], 3))
        count += 1
    if count != 120:
        raise ValueError(f"{path} has {count} frames")
    return np.stack(frames)


def tile(frames, xy):
    x, y = xy
    return frames[:, y : y + 512, x : x + 512]


def error(a, b):
    return float(np.abs(a.astype(np.float32) - b).mean(axis=(1, 2, 3)).max())


def publish(r, d, name):
    if r["source"] != d["source"] or r["scene"] != d["scene"] or d["spp"] != 1:
        raise ValueError("Mismatched sources")
    inputs = [
        RILL_GALLERY / r["stem"] / "grid.mp4",
        DAND / (d["stem"].removeprefix("standard_") + ".mp4"),
    ]
    for path, record in zip(inputs, [r, d], strict=True):
        if sha(path) != record["sha256"]:
            raise ValueError(path)
    sources = [
        samples(p, tuple(m["size"])) for p, m in zip(inputs, [r, d], strict=True)
    ]

    def origin(stream, key):
        record = (r, d)[stream]
        row, col = divmod(record["order"].index(key), record["columns"])
        label = (40, d["label"])[stream]
        return 512 * col, (64, 0)[stream] + label + row * (512 + label)

    ref_error = error(*(tile(sources[k], origin(k, "reference")) for k in (0, 1)))
    if ref_error > 5:
        raise ValueError(f"{name} reference mismatch {ref_error}")
    graph = ["[0:v]split=7" + "".join(f"[{k}]" for k in PANEL if k != "DaND")]
    expected = []
    for i, (key, title) in enumerate(PANEL.items()):
        stream = int(key == "DaND")
        src = "1:v" if stream else key
        x, y = origin(stream, key)
        expected.append(tile(sources[stream], (x, y)))
        color = "75ECD3" if stream else ("A9C6FF" if i >= 4 else "F1F6FE")
        graph.append(
            f"[{src}]crop=512:512:{x}:{y},pad=512:556:0:44:color=0x101D2E,"
            f"drawtext=fontfile='{FONT}':text='{title}':x=16:y=11:fontsize=23:fontcolor=0x{color}[p{i}]"
        )
    graph.extend(
        [
            "[p0][p1][p2][p3]hstack=inputs=4[top]",
            "[p4][p5][p6][p7]hstack=inputs=4[bottom]",
            "[top][bottom]vstack=inputs=2[out]",
        ]
    )
    dest = MEDIA / f"{name}.mp4"
    encode(
        inputs,
        ";".join(graph),
        dest,
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-g",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    )
    demo = samples(dest, (2048, 1112))
    worst = 0
    for i, source in enumerate(expected):
        x, y = i % 4 * 512, i // 4 * 556
        if np.min((demo[:, y : y + 44, x : x + 512].mean(-1) > 135).sum((1, 2))) < 100:
            raise ValueError(f"Missing label {i}")
        worst = max(worst, error(source, tile(demo, (x, y + 44))))
    print(
        f"{name}: reference MAE {ref_error:.3f}, panel MAE {worst:.3f}, {dest.stat().st_size} bytes",
        flush=True,
    )
    if worst > 6:
        raise ValueError(f"{name} panel mismatch")


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    standard = records("dand")
    for r in records("screening").values():
        number = int(r["scene"][:2])
        if r["stem"].startswith("full_") and number in SHOTS:
            # The five-column releases omit Lattice, Wick and Fresco.
            folder = RILL_GALLERY / r["stem"]
            gallery = json.loads((folder / "info.json").read_text())
            if gallery["source"] != r["source"] or gallery["scene"] != r["scene"]:
                raise ValueError(f"Stale gallery inputs in {folder}")
            gallery["stem"] = r["stem"]
            publish(gallery, standard[f"standard_{r['scene']}_1spp"], SHOTS[number])
    preview(
        "rings",
        "mirror",
        "trim=start_frame=12:end_frame=108,setpts=PTS-STARTPTS",
        ("ReLAX", "glint", "RR"),
        48,
    )


def preview(movie, name, window, keys, count):
    graph = [f"[0:v]{window},fps=12,split=3[a][b][c]"]
    for label, key in zip("abc", keys, strict=True):
        row, col = divmod(list(PANEL).index(key), 4)
        crop = f"[{label}]crop=512:556:{512 * col}:{556 * row}"
        if key == "RR":
            crop += (
                ",drawbox=x=0:y=0:w=512:h=44:color=0x101D2E:t=fill,"
                f"drawtext=fontfile='{FONT}':text='DLSS 4.5 Ray Reconstruction':"
                "x=16:y=11:fontsize=23:fontcolor=0xF1F6FE"
            )
        graph.append(f"{crop}[{key}]")
    graph.append(
        "".join(f"[{key}]" for key in keys)
        + "hstack=inputs=3,scale=1152:-2:flags=lanczos[out]"
    )
    animate([MEDIA / f"{movie}.mp4"], graph, name, (1152, 418), count)


def animate(paths, graph, name, size, count, quality=76):
    """Write an inline, looping copy and decode every frame to check its integrity."""
    from PIL import Image

    dest = MEDIA / f"{name}.webp"
    encode(
        paths,
        ";".join(graph),
        dest,
        "-c:v",
        "libwebp_anim",
        "-loop",
        "0",
        "-quality",
        str(quality),
        "-compression_level",
        "3",
    )
    with Image.open(dest) as im:
        if im.size != size or im.n_frames != count or im.info["loop"] != 0:
            raise ValueError(f"{name}: {im.n_frames} preview frames, expected {count}")
        for i in range(count):
            im.seek(i)
            im.load()
    print(name, count, size, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
