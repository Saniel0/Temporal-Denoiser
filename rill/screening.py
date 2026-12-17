"""Publish synchronized 1-spp full clips and native detail reels on the render host."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from rill.controls import checked_cache
from rill.evaluate import predict, sequence_frames, tensor
from rill.layers import GUIDES
from rill.model import load
from src.data.dataset import capture_signature
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from src.video_paths import RILL as OUTPUT
from src.video_paths import RILL_GALLERY

WEIGHTS = Path("results/weights/rill")
MODELS = ("glint", "lattice", "gauze", "wick", "atrium", "fresco")
FULL = ("noisy", "ReLAX", "glint", "RR", "reference")
DETAIL = ("ReLAX", "RR", *MODELS)
TITLES = {
    "noisy": "Noisy input",
    "ReLAX": "NRD ReLAX",
    "RR": "DLSS RR",
    "reference": "Reference",
}
# Use fixed windows in the 1920 x 1080 renders. No recentering during motion.
CROPS = {13: (728, 312), 14: (552, 94), 15: (1080, 180), 16: (880, 398)}
LENGTH = 120
HEADER = 64
LABEL = 40
FPS = 24


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(folder, names=MODELS):
    """Export selected validation minima as inference-only records."""
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in names:
        path = Path("rill/work") / (name + ".pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        record = Path("rill/results") / name / "training.jsonl"
        best = min(
            map(json.loads, record.read_text().splitlines()), key=lambda r: r["score"]
        )
        if best["step"] != ckpt["step"] or best["score"] != ckpt["score"]:
            raise ValueError(f"{name} is not the selected checkpoint")
        dst = folder / path.name
        if not dst.exists():
            with tempfile.NamedTemporaryFile(dir=folder) as temp:
                torch.save({k: ckpt[k] for k in ("config", "weights")}, temp)
                temp.flush()
                dst.hardlink_to(temp.name)
        release = torch.load(dst, map_location="cpu", weights_only=True)
        if set(release) != {"config", "weights"} or release["config"] != ckpt["config"]:
            raise ValueError(dst)
        torch.testing.assert_close(release["weights"], ckpt["weights"], rtol=0, atol=0)
        net = load(dst, "cpu")
        records[name] = {
            "sha256": sha(dst),
            "parameters": sum(p.numel() for p in net.parameters()),
            "validation_step": best["step"],
            "validation_score": best["score"],
        }
    manifest = folder / "selection.json"
    if manifest.exists() and json.loads(manifest.read_text()) != records:
        raise ValueError("An existing selection changed")
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    print("Verified", list(records))


def native(name):
    import drjit as dr

    from src.rendering.renderer import SequenceRenderer, ensure_mitsuba_variant
    from temporal_denoiser.runs.fp16_speed01.compare_videos import widescreen_scene

    ensure_mitsuba_variant()
    scene, move, guides, meta = widescreen_scene(name)
    renderer = SequenceRenderer(scene, 1920, 1080, roughness_overrides=guides)
    seq = renderer.render_sequence(
        LENGTH,
        reference_spp=1,
        include_8spp=False,
        base_seed=meta["base_seed"],
        update_fn=move,
        custom_prev_pos_fn=meta.get("custom_prev_pos_fn"),
    )
    seq["color"] = seq.pop("samples_4spp")[:, 0].astype("f4")
    # The low-spp auxiliary estimate is unused. It must never be shown as reference.
    for k in ("reference", "disocclusion"):
        seq.pop(k, None)
    for k in ("normal", "roughness", "albedo"):
        seq[k] = seq[k].astype("f4")
    seq["x_fov"] = float(seq["x_fov"].item())
    dr.sync_thread()
    dr.flush_malloc_cache()
    return seq


@torch.inference_mode()
def native_prediction(net, seq, x, y, side):
    frames = (
        [tensor(seq[k][t : t + 1], "cuda") for k in ("color", *GUIDES)]
        for t in range(LENGTH)
    )
    tiles = [
        rgb[0, :, y : y + side, x : x + side].permute(1, 2, 0).contiguous().cpu()
        for rgb in sequence_frames(net, frames)
    ]
    return torch.stack(tiles).numpy()


def display(frames, exposure, side):
    if frames.shape != (LENGTH, side, side, 3):
        raise ValueError(frames.shape)
    out = np.empty(frames.shape, "u1")
    for t, a in enumerate(frames):
        if not np.isfinite(a).all():
            raise FloatingPointError(t)
        rgb = a.clip(0, 65504).astype("f2").astype("f4")
        out[t] = np.rint(hdr_to_srgb(rgb, exposure) * 255)
    return out


def layout(name, names, side, cols):
    from matplotlib import get_data_path

    def font(n, bold=False):
        file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / file), n)

    width = side * cols
    height = HEADER + (side + LABEL) * (len(names) // cols)
    canvas = Image.new("RGB", (width, height), "#101922")
    title = ImageDraw.Draw(canvas)
    title.text(
        (18, 15),
        name[:2] + "   /   " + name[3:].replace("_", " ").title(),
        font=font(23, True),
        fill="#f3f6f7",
    )
    mode = (
        "1920 × 1080   /   native crop" if cols == 4 else "512 × 512   /   full frame"
    )
    title.text(
        (width - 205, 31),
        mode + "     •     1 spp     •     24 fps",
        anchor="rm",
        font=font(18),
        fill="#c9d3dc",
    )
    for i, k in enumerate(names):
        x = i % cols * side
        y = HEADER + i // cols * (side + LABEL)
        color = (
            "#82dfc9" if k in MODELS else "#b1cafa" if k != "reference" else "#ffcf89"
        )
        title.rectangle((x, y, x + side - 1, y + LABEL - 1), fill="#202f3b")
        title.rectangle((x + 12, y + 10, x + 15, y + LABEL - 11), fill=color)
        title.text(
            (x + 26, y + 20),
            TITLES.get(k, k.title()),
            font=font(18, True),
            fill="#f6f8fb",
            anchor="lm",
        )
        label = {"noisy": "1 spp", "reference": "1,024 spp"}.get(
            k, "RILL" if k in MODELS else "BASELINE"
        )
        title.text(
            (x + side - 16, y + 20), label, font=font(14, True), fill=color, anchor="rm"
        )
    return canvas, font(18, True)


def encode(out, name, images, side, cols, poster):
    labels = list(images)
    template, font = layout(name, labels, side, cols)
    width, height = template.size
    writer = ff.write_frames(
        str(out),
        (width, height),
        fps=FPS,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        pix_fmt_out="yuv420p",
        output_params=[
            "-crf",
            "12",
            "-preset",
            "fast",
            "-threads",
            "6" if "noisy" in labels else "10",
            "-g",
            "24",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for t in range(LENGTH):
            canvas = template.copy()
            ImageDraw.Draw(canvas).text(
                (width - 20, 31),
                f"{t:03} / 119",
                anchor="rm",
                font=font,
                fill="#f3f6f7",
            )
            frame = np.asarray(canvas).copy()
            for i, arr in enumerate(images.values()):
                x = i % cols * side
                y = HEADER + LABEL + i // cols * (side + LABEL)
                frame[y : y + side, x : x + side] = arr[t]
            if t == 79:
                Image.fromarray(frame).save(poster)
            writer.send(frame.tobytes())
    finally:
        writer.close()
    # Decode the entire stream and check every label and panel at four frames.
    reader = ff.read_frames(str(out), input_params=["-threads", "4"])
    worst = 0.0
    noisy_luma = noisy_rgb2 = 0.0
    count = 0
    try:
        meta = next(reader)
        if meta["size"] != (width, height) or abs(meta["fps"] - FPS) > 0.001:
            raise ValueError(meta)
        for t, raw in enumerate(reader):
            count += 1
            if t not in (0, 40, 79, 119):
                continue
            decoded = np.frombuffer(raw, "u1").reshape(height, width, 3)
            for i, arr in enumerate(images.values()):
                x = i % cols * side
                y = HEADER + LABEL + i // cols * (side + LABEL)
                label = np.asarray(template)[y - LABEL : y, x : x + side]
                mask = label.mean(2) > 135
                if (
                    np.abs(
                        decoded[y - LABEL : y, x : x + side][mask].astype("f4")
                        - label[mask]
                    ).mean()
                    > 18
                ):
                    raise ValueError(f"Bad label {labels[i]} at {t}")
                diff = decoded[y : y + side, x : x + side].astype("f4") - arr[t]
                err = np.abs(diff).mean()
                worst = max(worst, float(err))
                if labels[i] == "noisy":
                    # H.264 4:2:0 shares chroma across 2x2 blocks. Check single
                    # colored rays at full luma and at the stored chroma scale.
                    luma = diff @ np.array([0.299, 0.587, 0.114], dtype="f4")
                    rgb2 = diff.reshape(side // 2, 2, side // 2, 2, 3).mean((1, 3))
                    noisy_luma = max(noisy_luma, float(abs(luma).mean()))
                    noisy_rgb2 = max(noisy_rgb2, float(abs(rgb2).mean()))
                    if noisy_luma > 8 or noisy_rgb2 > 12:
                        raise ValueError((out, t, noisy_luma, noisy_rgb2))
                elif err > 12:
                    raise ValueError((out, labels[i], t, err))
        if count != LENGTH:
            raise ValueError((out, count, worst))
    finally:
        reader.close()
    info = {
        "size": [width, height],
        "frames": count,
        "fps": FPS,
        "largest_panel_mae_u8": worst,
    }
    if "noisy" in labels:
        info.update(noisy_luma_mae_u8=noisy_luma, noisy_rgb2_mae_u8=noisy_rgb2)
    return info


def render(cache, dst, weights, num, detail, gallery=False):
    from src.baselines.dlss_rr import DLSSRayReconstruction
    from src.baselines.nrd_relax import NRDRelaxDenoiser

    if detail and num not in CROPS:
        raise ValueError(num)
    if detail:
        order, cols = DETAIL, 4
    elif gallery:
        order, cols = ("ReLAX", "RR", "reference", *MODELS), 3
    else:
        order, cols = FULL, len(FULL)
    (path,) = cache.glob(f"{num:02d}_*.npz")
    scene = path.stem
    stem = ("detail_" if detail else "full_") + scene
    folder = dst / stem
    selection = json.loads((weights / "selection.json").read_text())
    for k in MODELS:
        if sha(weights / (k + ".pt")) != selection[k]["sha256"]:
            raise ValueError(k)
    signature = capture_signature(Path("data/test") / path.name)
    if folder.exists():
        info = json.loads((folder / "info.json").read_text())
        if (
            info["source"] != signature
            or info["order"] != list(order)
            or info["columns"] != cols
            or info["weights"] != selection
            or sha(folder / "grid.mp4") != info["sha256"]
            or sha(folder / "frame79.png") != info["poster_sha256"]
        ):
            raise ValueError(f"Existing render changed: {folder}")
        print("Already verified", stem)
        return
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dst).free < 3 * 2**30:
        raise RuntimeError("Low disk space")
    print("Rendering", stem, flush=True)
    with checked_cache(path) as a:
        exposure = auto_exposure_for_reference(a["reference"].astype("f4"))
        if not detail:
            seq = {k: a[k] for k in ("color", *GUIDES, "reference", "ReLAX", "RR")}
    if detail:
        seq = native(scene)
        x, y = CROPS[num]
        side = 448
    else:
        x = y = 0
        side = 512
    images = {}
    for k in order:
        if k == "noisy":
            rgb = seq["color"]
        elif k in MODELS:
            net = load(weights / (k + ".pt"), "cuda", True)
            if detail:
                rgb = native_prediction(net, seq, x, y, side)
            else:
                rgb = predict(net, seq).permute(0, 2, 3, 1).cpu().numpy()
            del net
        elif detail:
            method = NRDRelaxDenoiser() if k == "ReLAX" else DLSSRayReconstruction()
            rgb = method.denoise_sequence(seq)[:, y : y + side, x : x + side]
        else:
            rgb = seq.pop(k)
        images[k] = display(rgb, exposure, side)
        del rgb
        print("Finished", k, flush=True)
    del seq
    if capture_signature(Path("data/test") / path.name) != signature:
        raise ValueError("Capture changed during render")
    with tempfile.TemporaryDirectory(dir=dst) as temp:
        stage = Path(temp) / stem
        stage.mkdir()
        movie = stage / "grid.mp4"
        still = stage / "frame79.png"
        info = encode(movie, scene, images, side, cols, still)
        info.update(
            scene=scene,
            source=signature,
            weights=selection,
            order=order,
            side=side,
            columns=cols,
            crop=[x, y] if detail else None,
            exposure=exposure,
            sha256=sha(movie),
            poster_sha256=sha(still),
        )
        (stage / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(folder)
    print("Verified", stem, info["frames"], info["largest_panel_mae_u8"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--gallery", action="store_true", help="Build multi-model README sources"
    )
    p.add_argument("--full", nargs="+", type=int, choices=range(1, 17))
    p.add_argument("--detail", type=int, choices=CROPS)
    args = p.parse_args()
    if args.gallery and args.detail:
        p.error("--gallery only applies to full scenes")
    if args.out is None:
        args.out = RILL_GALLERY if args.gallery else OUTPUT
    if args.freeze:
        freeze(args.weights)
        freeze(args.weights / "initializers", ("crest", "linen"))
    if args.detail or args.full:
        if args.cache is None:
            p.error("Supply the checked evaluation cache")
        if args.detail:
            render(args.cache, args.out, args.weights, args.detail, True)
        for i in args.full or []:
            render(args.cache, args.out, args.weights, i, False, args.gallery)
