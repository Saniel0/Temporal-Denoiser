"""Extract matched frames and the DaND comparison reels for the landing page."""

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from rill.reports.showcase import (
    DAND,
    FONT,
    MEDIA,
    PANEL,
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
INTRO = (*MOVIE, "reference")
TITLES = {
    "noisy": "Input  /  1 spp",
    "RR": PANEL["RR"],
    "OptiX": "OptiX Temporal",
    "reference": "1024 spp reference",
}
GALLERY = "13_kinetic_mirror_gallery"
LIGHT = "14_chromatic_lightwell"
ALLEY = "15_lantern_alley"
HAIR = "11_moving_hair_strands"
SEA = "16_midnight_medusae"
FOG = "10_volumetric_fog_godrays"
SHOTS = (GALLERY, LIGHT, ALLEY, SEA)
FAST_SHOTS = (("08_subsurface_scattering", 1), ("05_high_freq_textures_thin_geo", 4))
FAST = ("DaND", "DaND-fast", "reference")
OIDN = ("OIDN-High", "DaND")


def origin(record, key):
    row, col = divmod(record["order"].index(key), record["columns"])
    header, label = (0, record["label"]) if "label" in record else (64, 40)
    side = record["side"]
    return col * side, header + row * (side + label) + label


def grid(record, keys, *, cols, crop, interval, stream=0, show_spp=False):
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
        if show_spp and keys == INTRO and key != "reference":
            name = f"{record['spp']} spp   /   {name}"
        if keys == FAST and key != "reference":
            name += f"  /  {record['spp']} spp"
            if key == "DaND-fast":
                color = "FFCE88"
        font_size = 27 if show_spp else 23
        graph.append(
            f"[v{stream}_{j}]crop={w}:{h}:{x + dx}:{y + dy},pad={w}:{h + 44}:0:44:color=0x101D2E,"
            f"drawtext=fontfile='{FONT}':text='{name}':x=16:y={9 if show_spp else 11}:fontsize={font_size}:fontcolor=0x{color}[p{stream}_{j}]"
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
    width, height = cols * 512, len(sources[0]) * (len(keys) // cols) * 556
    if meta["size"] != (width, height) or meta["fps"] != 24:
        raise ValueError(meta)
    errors = dict.fromkeys(keys, 0.0)
    color_errors = dict.fromkeys(keys, 0.0)
    check = (0, 40, 79, 119)
    count = 0
    for i, buf in enumerate(reader):
        count += 1
        shot, frame = divmod(i, 120)
        if frame not in check:
            continue
        image = np.frombuffer(buf, np.uint8).reshape(1, height, width, 3)
        idx = check.index(frame)
        for j, key in enumerate(keys * len(sources[shot])):
            record, original = sources[shot][j // len(keys)]
            x, y = j % cols * 512, j // cols * 556
            if (image[:, y : y + 44, x : x + 512].mean(-1) > 135).sum() < 100:
                raise ValueError(f"Missing label for {key}")
            expected = tile(original[idx : idx + 1], origin(record, key))
            actual = tile(image, (x, y + 44))
            panel_error = error(expected, actual)
            errors[key] = max(errors[key], panel_error)
            # Measure local color shifts as well as individual pixel errors.
            residual = actual.astype(np.float32) - expected
            blocks = residual.reshape(64, 8, 64, 8, 3).mean(axis=(1, 3))
            color_errors[key] = max(color_errors[key], float(np.abs(blocks).mean()))
    print(f"{count} frames, maximum per-panel RGB MAE", errors, flush=True)
    print("Maximum 8x8 color MAE", color_errors, flush=True)
    if count != 120 * len(sources):
        raise ValueError(f"{dest}: unexpected frame count")
    for key in keys:
        if errors[key] > 6 or (keys == INTRO and color_errors[key] > 2):
            raise ValueError(f"{dest}: {key} compression error")
    if len(sources[0]) > 1 and dest.stat().st_size >= 100 * 1024**2:
        raise ValueError(dest)


def reel(shots, name, keys, cols, *, crf=18):
    """Stack the synchronized source rows of each scene before joining scenes."""
    sources, paths, graph, scenes = [], [], [], []
    for shot in shots:
        if len(shot) != len(shots[0]):
            raise ValueError("Inconsistent row count")
        sources.append([])
        rows = []
        for record, path in shot:
            stream = len(paths)
            paths.append(path)
            sources[-1].append((record, samples(path, tuple(record["size"]))))
            graph.extend(
                grid(
                    record,
                    keys,
                    cols=cols,
                    crop=(512, 512, 0, 0),
                    interval=(0, 120),
                    stream=stream,
                    show_spp=len(shot) > 1,
                )
            )
            rows.append(f"[g{stream}]")
        if len(rows) == 1:
            scenes.append(rows[0])
        else:
            label = f"[scene{len(scenes)}]"
            graph.append("".join(rows) + f"vstack=inputs={len(rows)}{label}")
            scenes.append(label)
    graph.append("".join(scenes) + f"concat=n={len(shots)}:v=1:a=0[out]")
    dest = MEDIA / f"{name}.mp4"
    paired = len(shots[0]) > 1
    encode(
        paths,
        ";".join(graph),
        dest,
        "-c:v",
        "libx264",
        "-threads",
        "12" if paired else "8",
        "-preset",
        "slow" if paired else "medium",
        "-crf",
        str(crf),
        "-g",
        "120" if paired else "24",
        *(["-force_key_frames", "5,10,15"] if paired else []),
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


def clip(source, name, keys, size, interval, slow=False):
    record, path = source
    graph = grid(record, keys, cols=len(keys), crop=(512, 512, 0, 0), interval=interval)
    clock = "setpts=2*PTS," if slow else ""
    graph.append(f"[g0]{clock}fps=12,scale={size[0]}:-2:flags=lanczos[out]")
    count = (interval[1] - interval[0]) // (1 if slow else 2)
    animate([path], graph, name, size, count)


def animated_avif(source_path, graph, name, size, frames, crf):
    """Check that the 24 fps inline encode preserves every source frame and timestamp."""
    path = MEDIA / f"{name}.avif"
    encode(
        [source_path],
        graph,
        path,
        "-c:v",
        "libsvtav1",
        "-preset",
        "4",
        "-crf",
        str(crf),
        "-svtav1-params",
        "tune=0:lp=6",
        "-g",
        "120",
        "-loop",
        "0",
    )
    with Image.open(path) as image:
        if image.size != size or image.n_frames != frames:
            raise ValueError(path)
        for index in range(image.n_frames):
            image.seek(index)
            image.load()
            if abs(image.info["timestamp"] - index * 1000 / 24) > 1:
                raise ValueError(f"{path} frame {index} timing")
        ms = image.info["timestamp"] + image.info["duration"]
        if abs(ms - frames * 1000 / 24) > 2:
            raise ValueError(f"{path} duration {ms} ms")
    print(path, path.stat().st_size, "bytes", ms, "ms", flush=True)


def introduction():
    pairs = [(source(scene, 1), source(scene, 4)) for scene in SHOTS]
    for one, four in pairs:
        if one[0]["source"] != four[0]["source"]:
            raise ValueError(f"Mismatched captures for {one[0]['scene']}")
    reel(pairs, "dand-comparison", INTRO, len(INTRO))
    animated_avif(
        MEDIA / "dand-comparison.mp4",
        "[0:v]scale=1280:556:flags=lanczos[out]",
        "dand-comparison",
        (1280, 556),
        480,
        28,
    )
    # Serve a full-size still for reduced motion and clients without AVIF.
    poster = MEDIA / "dand-comparison.webp"
    encode(
        [MEDIA / "dand-comparison.mp4"],
        "[0:v]trim=start_frame=101:end_frame=102[out]",
        poster,
        "-frames:v",
        "1",
        "-c:v",
        "libwebp",
        "-quality",
        "96",
    )
    with Image.open(poster) as image:
        if image.size != (2560, 1112) or image.n_frames != 1:
            raise ValueError(poster)
        image.load()


def oidn_comparison():
    fog = source(FOG)
    # The still includes the input. All moving comparisons use the two outputs.
    still(fog, "oidn", ("noisy", *OIDN), (512, 512, 0, 0), 33)
    reel([(fog,)], "oidn", OIDN, len(OIDN), crf=12)
    record, path = fog
    graph = grid(record, OIDN, cols=len(OIDN), crop=(512, 512, 0, 0), interval=(0, 120))
    graph.append("[g0]null[out]")
    animated_avif(path, ";".join(graph), "oidn", (1024, 556), 120, 12)
    animate([path], graph, "oidn", (1024, 556), 120, quality=91)


def gallery_extras():
    """Keep the original hair reel and individual clips available off the front page."""
    hair_reel()
    stability_clips()


def hair_reel():
    reel([(source(s),) for s in (GALLERY, LIGHT, HAIR)], "dand", MOVIE, 2)
    # Rebuild the alternate single-row version of the original three-scene reel.
    graph = ["[0:v]split=4[a][b][c][d]"]
    for i, label in enumerate("abcd"):
        y, x = divmod(i, 2)
        graph.append(f"[{label}]crop=512:556:{512 * x}:{556 * y}[p{i}]")
    graph.append("[p0][p1][p2][p3]hstack=inputs=4,scale=1024:278:flags=lanczos[out]")
    animate([MEDIA / "dand.mp4"], graph, "comparison", (1024, 278), 360, quality=68)


def stability_clips():
    for scene, name, end in (
        (GALLERY, "gallery", 40),
        (LIGHT, "relight", 59),
        (ALLEY, "lantern", 41),
        (SEA, "medusae", 46),
        (FOG, "fog", 120),
    ):
        for spp, suffix in ((1, ""), (4, "4")):
            clip(
                source(scene, spp),
                name + suffix,
                INTRO,
                (1280, 278),
                (0, end),
                slow=scene != FOG,
            )


def highlights():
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
    reel([(source(scene, spp),) for scene, spp in FAST_SHOTS], "fast", FAST, len(FAST))
    animate(
        [MEDIA / "fast.mp4"],
        ["[0:v]fps=12,scale=1104:-2:flags=lanczos[out]"],
        "fast",
        (1104, 400),
        120,
    )


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    introduction()
    gallery_extras()
    highlights()
    fast_reel()
