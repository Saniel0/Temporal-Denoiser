"""Extract matched frames and the DaND comparison reel for the landing page."""

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from rill.reports.showcase import (
    DAND,
    FONT,
    MEDIA,
    RILL,
    encode,
    error,
    records,
    samples,
    sha,
    tile,
)

MOVIE = ("NPPD-Small", "OptiX", "DaND", "RR")
COLUMNS = 2
TITLES = {
    "noisy": "Input  /  1 spp",
    "RR": "DLSS RR",
    "OptiX": "OptiX Temporal",
    "reference": "1024 spp reference",
}
SHOTS = ("16_midnight_medusae", "11_moving_hair_strands", "14_chromatic_lightwell")


def origin(record, key):
    row, col = divmod(record["order"].index(key), record["columns"])
    header, label = (0, record["label"]) if "label" in record else (64, 40)
    side = record["side"]
    return col * side, header + row * (side + label) + label


def grid(record, keys, *, cols, crop, interval, stream=0):
    """Apply identical spatial/temporal cuts to all methods, retaining their display transform."""
    w, h, dx, dy = crop
    if dx + w > record["side"] or dy + h > record["side"] or len(keys) % cols:
        raise ValueError(crop)
    start, end = interval
    graph = [
        f"[{stream}:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,split={len(keys)}"
        + "".join(f"[v{stream}_{j}]" for j in range(len(keys)))
    ]
    for j, key in enumerate(keys):
        x, y = origin(record, key)
        color = (
            "75ECD3"
            if key == "DaND"
            else ("A9C6FF" if key.islower() and key not in TITLES else "F1F6FE")
        )
        name = TITLES.get(key, key.capitalize() if key.islower() else key)
        graph.append(
            f"[v{stream}_{j}]crop={w}:{h}:{x + dx}:{y + dy},pad={w}:{h + 44}:0:44:color=0x101D2E,"
            f"drawtext=fontfile='{FONT}':text='{name}':x=16:y=11:fontsize=23:fontcolor=0x{color}[p{stream}_{j}]"
        )
    rows = len(keys) // cols
    for row in range(rows):
        graph.append(
            "".join(f"[p{stream}_{row * cols + i}]" for i in range(cols))
            + f"hstack=inputs={cols}[r{stream}_{row}]"
        )
    graph.append(
        "".join(f"[r{stream}_{row}]" for row in range(rows))
        + (f"vstack=inputs={rows}" if rows > 1 else "null")
        + f"[g{stream}]"
    )
    return graph


def verify_reel(dest, sources):
    """Compare all panels with matching input frames after the final encode."""
    reader = ff.read_frames(str(dest), input_params=["-threads", "4"])
    meta = next(reader)
    width, height = COLUMNS * 512, (len(MOVIE) // COLUMNS) * 556
    if meta["size"] != (width, height) or meta["fps"] != 24:
        raise ValueError(meta)
    worst = 0
    check = (0, 40, 79, 119)
    count = 0
    for i, buf in enumerate(reader):
        count += 1
        shot, frame = divmod(i, 120)
        if frame not in check:
            continue
        record, original = sources[shot]
        image = np.frombuffer(buf, np.uint8).reshape(1, height, width, 3)
        idx = check.index(frame)
        for j, key in enumerate(MOVIE):
            x, y = j % COLUMNS * 512, j // COLUMNS * 556
            if (image[:, y : y + 44, x : x + 512].mean(-1) > 135).sum() < 100:
                raise ValueError(f"Missing label for {key}")
            expected = tile(original[idx : idx + 1], origin(record, key))
            worst = max(worst, error(expected, tile(image, (x, y + 44))))
    print(f"{count} frames, worst panel MAE {worst:.3f}")
    if count != 120 * len(sources) or worst > 6:
        raise ValueError(dest)


def reel(shots):
    sources = []
    graph = []
    for i, (r, p) in enumerate(shots):
        sources.append((r, samples(p, tuple(r["size"]))))
        graph.extend(
            grid(
                r,
                MOVIE,
                cols=COLUMNS,
                crop=(512, 512, 0, 0),
                interval=(0, 120),
                stream=i,
            )
        )
    graph.append(
        "".join(f"[g{i}]" for i in range(len(shots)))
        + f"concat=n={len(shots)}:v=1:a=0[out]"
    )
    dest = MEDIA / "dand.mp4"
    encode(
        [p for _, p in shots],
        ";".join(graph),
        dest,
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-g",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    )
    verify_reel(dest, sources)


def still(source, name, keys, crop, t):
    r, p = source
    graph = grid(r, keys, cols=len(keys), crop=crop, interval=(t, t + 1))
    dest = MEDIA / f"{name}.png"
    encode(
        [p],
        ";".join([*graph, "[g0]format=rgb24[out]"]),
        dest,
        "-frames:v",
        "1",
        "-threads",
        "3",
    )
    with Image.open(dest) as im:
        if im.size != (crop[0] * len(keys), crop[1] + 44):
            raise ValueError(dest)
        im.verify()


def medusae(sea, name, keys, size):
    graph = grid(
        sea[0],
        keys,
        cols=len(keys),
        crop=(512, 512, 0, 0),
        interval=(36, 108),
    )
    graph.append(f"[g0]fps=12,scale={size[0]}:-2:flags=lanczos[out]")
    dest = MEDIA / f"{name}.webp"
    encode(
        [sea[1]],
        ";".join(graph),
        dest,
        "-c:v",
        "libwebp_anim",
        "-loop",
        "0",
        "-quality",
        "76",
        "-compression_level",
        "3",
    )
    with Image.open(dest) as im:
        if im.size != size or im.n_frames != 36 or im.info["loop"] != 0:
            raise ValueError((im.size, im.n_frames))
        for i in range(im.n_frames):
            im.seek(i)
            im.load()


def highlights(shots, detail):
    sea, hair, light = shots
    medusae(sea, "dand", MOVIE, (1536, 418))
    medusae(sea, "oidn", ("noisy", "OIDN-High", "DaND"), (1104, 400))
    still(hair, "hair", MOVIE, (352, 324, 80, 40), 70)
    still(light, "light", (*MOVIE, "reference"), (352, 324, 90, 66), 32)
    still(
        detail,
        "filaments",
        ("glint", "lattice", "gauze", "wick"),
        (384, 324, 32, 62),
        79,
    )


def inputs():
    standard = records("dand")
    shots = [(standard[f"standard_{s}_1spp"], DAND / f"{s}_1spp.mp4") for s in SHOTS]
    key = "detail_" + SHOTS[0]
    detail = (records("screening")[key], RILL / key / "grid.mp4")
    for r, p in [*shots, detail]:
        if sha(p) != r["sha256"]:
            raise ValueError(p)
    return shots, detail


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    shots, detail = inputs()
    highlights(shots, detail)
    reel(shots)
