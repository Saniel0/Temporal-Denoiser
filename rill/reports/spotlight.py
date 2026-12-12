"""Extract matched frames and the DaND comparison reels for the landing page."""

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from rill.reports.showcase import (
    DAND,
    FONT,
    MEDIA,
    RILL,
    animate,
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
GALLERY = "13_kinetic_mirror_gallery"
LIGHT = "14_chromatic_lightwell"
ALLEY = "15_lantern_alley"
HAIR = "11_moving_hair_strands"
SEA = "16_midnight_medusae"
FOG = "10_volumetric_fog_godrays"
SHOTS = (GALLERY, LIGHT, HAIR)
FAST_SHOTS = (("08_subsurface_scattering", 1), ("05_high_freq_textures_thin_geo", 4))
FAST = ("DaND", "DaND-fast", "reference")
OIDN = ("noisy", "OIDN-High", "DaND")
# End-exclusive frame counts for the initial camera holds in 13–16.
# Show every frame at half speed. Keep the full fog shot at normal speed.
STABILITY = (
    (GALLERY, "gallery", 40),
    (LIGHT, "relight", 59),
    (ALLEY, "lantern", 41),
    (SEA, "medusae", 46),
    (FOG, "fog", 120),
)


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
        if keys == FAST and key != "reference":
            name += f"  /  {record['spp']} spp"
            if key == "DaND-fast":
                color = "FFCE88"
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


def verify_reel(dest, sources, keys, cols):
    """Compare all panels with matching input frames after the final encode."""
    reader = ff.read_frames(str(dest), input_params=["-threads", "4"])
    meta = next(reader)
    width, height = cols * 512, (len(keys) // cols) * 556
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
        for j, key in enumerate(keys):
            x, y = j % cols * 512, j // cols * 556
            if (image[:, y : y + 44, x : x + 512].mean(-1) > 135).sum() < 100:
                raise ValueError(f"Missing label for {key}")
            expected = tile(original[idx : idx + 1], origin(record, key))
            worst = max(worst, error(expected, tile(image, (x, y + 44))))
    print(f"{count} frames, worst panel MAE {worst:.3f}")
    if count != 120 * len(sources) or worst > 6:
        raise ValueError(dest)


def reel(shots, name, keys, cols):
    sources = []
    graph = []
    for i, (r, p) in enumerate(shots):
        sources.append((r, samples(p, tuple(r["size"]))))
        graph.extend(
            grid(
                r,
                keys,
                cols=cols,
                crop=(512, 512, 0, 0),
                interval=(0, 120),
                stream=i,
            )
        )
    graph.append(
        "".join(f"[g{i}]" for i in range(len(shots)))
        + f"concat=n={len(shots)}:v=1:a=0[out]"
    )
    dest = MEDIA / f"{name}.mp4"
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
    verify_reel(dest, sources, keys, cols)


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


def inline_reel():
    # Keep the presentation short vertically in the README. Preserve the MP4's
    # row-major panel order, timestamps and all 360 frames in a single row.
    graph = ["[0:v]split=4[a][b][c][d]"]
    for i, label in enumerate("abcd"):
        y, x = divmod(i, COLUMNS)
        graph.append(f"[{label}]crop=512:556:{512 * x}:{556 * y}[p{i}]")
    graph.append("[p0][p1][p2][p3]hstack=inputs=4,scale=1024:278:flags=lanczos[out]")
    animate([MEDIA / "dand.mp4"], graph, "comparison", (1024, 278), 360, quality=68)


def clip(source, name, keys, size, interval, slow=False):
    record, path = source
    graph = grid(record, keys, cols=len(keys), crop=(512, 512, 0, 0), interval=interval)
    clock = "setpts=2*PTS," if slow else ""
    graph.append(f"[g0]{clock}fps=12,scale={size[0]}:-2:flags=lanczos[out]")
    count = (interval[1] - interval[0]) // (1 if slow else 2)
    animate([path], graph, name, size, count)


def stability():
    keys = (*MOVIE, "reference")
    for scene, name, end in STABILITY:
        one, four = source(scene, 1), source(scene, 4)
        if one[0]["source"] != four[0]["source"]:
            raise ValueError(f"Mismatched captures for {scene}")
        for item, suffix in ((one, ""), (four, "4")):
            clip(item, name + suffix, keys, (1280, 278), (0, end), slow=scene != FOG)


def oidn_comparison():
    fog = source(FOG)
    still(fog, "oidn", OIDN, (512, 512, 0, 0), 33)
    clip(fog, "oidn", OIDN, (1104, 400), (0, 120))


def highlights():
    stability()
    oidn_comparison()
    clip(source(SEA), "dand", MOVIE, (1536, 418), (36, 108))
    still(source(HAIR), "hair", MOVIE, (352, 324, 80, 40), 70)
    still(
        source(SEA, detail=True),
        "filaments",
        ("glint", "lattice", "gauze", "wick"),
        (384, 324, 32, 62),
        79,
    )


def source(scene, spp=1, *, detail=False):
    if detail:
        key = "detail_" + scene
        record = records("screening")[key]
        path = RILL / key / "grid.mp4"
    else:
        stem = f"{scene}_{spp}spp"
        record = records("dand")["standard_" + stem]
        path = DAND / f"{stem}.mp4"
    if (
        record["scene"] != scene
        or record.get("spp", 1) != spp
        or sha(path) != record["sha256"]
    ):
        raise ValueError(path)
    return record, path


def fast_reel():
    reel([source(scene, spp) for scene, spp in FAST_SHOTS], "fast", FAST, len(FAST))
    animate(
        [MEDIA / "fast.mp4"],
        ["[0:v]fps=12,scale=1104:-2:flags=lanczos[out]"],
        "fast",
        (1104, 400),
        120,
    )


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    reel([source(s) for s in SHOTS], "dand", MOVIE, COLUMNS)
    inline_reel()
    highlights()
    fast_reel()
