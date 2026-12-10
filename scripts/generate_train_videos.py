"""Generate side-by-side H.264 MP4 preview videos for training sequences (1/4/8 SPP, 4 SPP QMC, Reference)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb


def _load_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _resolve_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _read_meta(npz_path: Path) -> dict:
    json_path = npz_path.with_suffix(".json")
    if not json_path.exists():
        return {}
    try:
        return json.loads(json_path.read_text())
    except Exception:
        return {}


def _format_ref_label(ref_spp: int | None) -> str:
    if not ref_spp:
        return "Reference (QMC)"
    spp = int(ref_spp)
    if spp > 256 and spp % 256 == 0:
        return f"Reference {spp} SPP (QMC {spp // 256}x16x16)"
    g = int(round(spp**0.5))
    if spp <= 256 and g * g == spp:
        return f"Reference {spp} SPP (QMC {g}x{g})"
    return f"Reference {spp} SPP (QMC)"


def _extract_panels(d: np.lib.npyio.NpzFile, meta: dict) -> list[tuple[str, np.ndarray]]:
    panels: list[tuple[str, np.ndarray]] = []
    files = set(d.files)
    if "samples_8spp" in files:
        s8 = d["samples_8spp"].astype(np.float32)
        panels.append(("1 SPP", s8[:, 0]))
        panels.append(("4 SPP (indep)", s8[:, :4].mean(axis=1)))
        panels.append(("8 SPP (indep)", s8.mean(axis=1)))
    elif "samples_4spp" in files:
        s4 = d["samples_4spp"].astype(np.float32)
        panels.append(("1 SPP", s4[:, 0]))
        panels.append(("4 SPP (indep)", s4.mean(axis=1)))
        if "color_8spp" in files:
            panels.append(("8 SPP", d["color_8spp"].astype(np.float32)))

    if "color_4spp_qmc" in files:
        panels.append(("4 SPP (QMC 2x2)", d["color_4spp_qmc"].astype(np.float32)))

    ref_label = _format_ref_label(meta.get("reference_spp"))
    panels.append((ref_label, d["reference"].astype(np.float32)))
    return panels


def _encode_one(task: tuple[Path, Path, str, int, int, int, int, bool]) -> tuple[str, str]:
    npz_path, out_dir, ffmpeg_bin, fps, loops, tile_size, crf, overwrite = task
    out_mp4 = out_dir / f"{npz_path.stem}.mp4"
    if out_mp4.exists() and not overwrite and out_mp4.stat().st_size > 50_000:
        return npz_path.stem, f"skipped ({out_mp4.stat().st_size / (1024 * 1024):.1f} MB)"

    meta = _read_meta(npz_path)
    with np.load(npz_path, allow_pickle=False) as d:
        panels = _extract_panels(d, meta)
        mv = d["motion_vectors"].astype(np.float32) if "motion_vectors" in d.files else None

    ref = panels[-1][1]
    exp = auto_exposure_for_reference(ref)
    T, H, W, _ = ref.shape

    tile_w = tile_size + (tile_size % 2)
    tile_h = tile_w
    header_h = 32
    canvas_w = tile_w * len(panels)
    canvas_w += canvas_w % 2
    canvas_h = tile_h + header_h
    canvas_h += canvas_h % 2

    font_hdr = _load_font(14)
    font_lbl = _load_font(13)
    arch = meta.get("archetype", "unknown")
    cam_tier = meta.get("cam_speed_tier", "?")
    cam_prof = meta.get("cam_motion_profile", "?")
    dyn_prof = meta.get("dyn_motion_profile", "n/a")

    tmp_mp4 = out_dir / f".{npz_path.stem}.tmp.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{canvas_w}x{canvas_h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-movflags",
            "+faststart",
            "-threads",
            "2",
            str(tmp_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    try:
        need_resize = (W != tile_w) or (H != tile_h)
        for _ in range(max(1, loops)):
            for t in range(T):
                canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 18))
                draw = ImageDraw.Draw(canvas)

                mv_mag = float(np.mean(np.linalg.norm(mv[t], axis=-1))) if mv is not None else 0.0
                hold_tag = " [HOLD]" if (t > 0 and mv is not None and mv_mag < 0.02) else ""
                hdr = (
                    f"{npz_path.stem} | {arch} | cam: {cam_tier}/{cam_prof} | dyn: {dyn_prof}"
                    f" | exp={exp:.2f} | frame {t:02d}/{T - 1:02d} | mean |MV|={mv_mag:.2f} px{hold_tag}"
                )
                draw.text((10, 8), hdr, fill=(235, 235, 235), font=font_hdr)

                for i, (label, arr) in enumerate(panels):
                    srgb = (hdr_to_srgb(arr[t], exposure=exp) * 255.0).clip(0, 255).astype(np.uint8)
                    im = Image.fromarray(srgb)
                    if need_resize:
                        im = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                    rx, ry = i * tile_w, header_h
                    canvas.paste(im, (rx, ry))
                    if i > 0:
                        draw.line([(rx, header_h), (rx, canvas_h - 1)], fill=(36, 36, 36), width=1)
                    bbox = draw.textbbox((0, 0), label, font=font_lbl)
                    pill_w = (bbox[2] - bbox[0]) + 14
                    pill_h = (bbox[3] - bbox[1]) + 10
                    draw.rectangle([rx + 6, ry + 6, rx + 6 + pill_w, ry + 6 + pill_h], fill=(0, 0, 0))
                    draw.text((rx + 13, ry + 10), label, fill=(255, 255, 255), font=font_lbl)

                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
    finally:
        rc = proc.wait()
        if rc != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg exited with code {rc} for {out_mp4}")

    os.replace(tmp_mp4, out_mp4)
    return npz_path.stem, f"saved ({out_mp4.stat().st_size / (1024 * 1024):.1f} MB)"


def _select_npz_files(
    data_dir: Path,
    names: list[str] | None,
    archetype: str | None,
    one_per_archetype: bool,
    limit: int,
) -> list[Path]:
    all_npz = [p for p in sorted(data_dir.glob("*.npz")) if not p.name.startswith(".")]
    if names:
        wanted = {n[:-4] if n.endswith(".npz") else n for n in names}
        all_npz = [p for p in all_npz if p.stem in wanted]
    if archetype:
        all_npz = [p for p in all_npz if _read_meta(p).get("archetype") == archetype]
    if one_per_archetype:
        seen: set[str] = set()
        picked: list[Path] = []
        for p in all_npz:
            arch = _read_meta(p).get("archetype", "unknown")
            if arch not in seen:
                seen.add(arch)
                picked.append(p)
        all_npz = picked
    if limit > 0:
        all_npz = all_npz[:limit]
    return all_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode 5-panel training preview MP4s (1/4/8 SPP, 4 SPP QMC, Reference).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/train_rtx3090"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/train_videos"))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--loops", type=int, default=1, help="Repeat clip frames N times for longer playback")
    parser.add_argument("--tile-size", type=int, default=384)
    parser.add_argument("--crf", type=int, default=22)
    parser.add_argument("--workers", type=int, default=min(6, max(1, os.cpu_count() or 4)))
    parser.add_argument("--limit", type=int, default=0, help="Encode at most N matching sequences (0 = all)")
    parser.add_argument("--one-per-archetype", action="store_true", help="Encode first available sequence per archetype")
    parser.add_argument("--archetype", type=str, default=None, help="Filter to a single archetype")
    parser.add_argument("--names", nargs="*", default=None, help="Specific sequence stems to encode")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    npz_files = _select_npz_files(
        args.data_dir,
        names=args.names,
        archetype=args.archetype,
        one_per_archetype=args.one_per_archetype,
        limit=args.limit,
    )
    if not npz_files:
        raise SystemExit(f"No matching .npz files found in {args.data_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_ffmpeg()
    tasks = [
        (p, args.out_dir, ffmpeg_bin, args.fps, args.loops, args.tile_size, args.crf, args.overwrite)
        for p in npz_files
    ]
    n_workers = min(max(1, args.workers), len(tasks))
    t0 = time.perf_counter()
    print(f"Encoding {len(tasks)} training preview video(s) into {args.out_dir} (workers={n_workers}, fps={args.fps})...")

    encoded = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, (stem, status) in enumerate(pool.map(_encode_one, tasks), start=1):
            print(f"  [{idx}/{len(tasks)}] {stem}.mp4 -> {status}")
            if status.startswith("saved"):
                encoded += 1

    dt = time.perf_counter() - t0
    print(f"Done: {encoded} new, {len(tasks) - encoded} skipped in {dt:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
