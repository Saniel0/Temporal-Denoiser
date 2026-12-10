"""Generate publication-quality benchmark plots, failure-mode crop sheets, and MP4 videos."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw

import flip_evaluator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baselines import ASVGFDenoiser, NPPDDenoiser, OIDNDenoiser, OptiXTemporalDenoiser, SpatialAtrousDenoiser
from src.data.dataset import albedo_guide_version, compatible_prediction_cache, load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.preview_stage4 import encode, video_label_font

METHODS_ORDER = ["Noisy", "OIDN-2.5-Fast", "OIDN-2.5-High", "SVGF", "A-SVGF", "T-OIDN", "OptiX-Temporal", "NPPD-Small", "NPPD-Large"]
METHOD_COLORS = {
    "Noisy": "#888888",
    "OIDN-2.5-Fast": "#6baed6",
    "OIDN-2.5-High": "#2171b5",
    "SVGF": "#fd8d3c",
    "A-SVGF": "#e6550d",
    "T-OIDN": "#31a354",
    "OptiX-Temporal": "#76b900",
    "NPPD-Small": "#9e9ac8",
    "NPPD-Large": "#6a51a3",
}


def load_rows(csv_path: Path) -> list[dict]:
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["spp"] = int(r["spp"])
        for k in ("ms_per_frame", "exposure", "HDR-FLIP", "LDR-FLIP", "RelMSE", "SMAPE", "Log-L1", "PSNR", "SSIM", "FovVideoVDP", "tWarp_gt", "tGrad", "tFlicker"):
            r[k] = float(r[k])
    return rows


def plot_pareto(rows: list[dict], out_path: Path) -> None:
    n_sc = len({r["scenario"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    offsets_1 = {
        "Noisy": (0.015, 0.14),
        "NPPD-Large": (-0.010, 0.16),
        "A-SVGF": (0.025, 0.22),
        "SVGF": (-0.012, -0.26),
        "OIDN-2.5-Fast": (0.048, -0.20),
        "OIDN-2.5-High": (0.055, 0.02),
        "T-OIDN": (0.068, 0.14),
        "OptiX-Temporal": (0.015, 0.28),
        "NPPD-Small": (-0.004, -0.22),
    }
    offsets_4 = {
        "Noisy": (0.010, 0.12),
        "SVGF": (0.012, -0.22),
        "A-SVGF": (-0.008, 0.16),
        "OIDN-2.5-Fast": (0.035, -0.18),
        "OIDN-2.5-High": (0.052, -0.02),
        "T-OIDN": (0.055, 0.14),
        "OptiX-Temporal": (-0.008, -0.34),
        "NPPD-Small": (0.048, 0.25),
        "NPPD-Large": (-0.006, 0.18),
    }
    for ax, spp, offs in zip(axes, [1, 4], [offsets_1, offsets_4]):
        sub = [r for r in rows if r["spp"] == spp]
        for m in METHODS_ORDER:
            m_rows = [r for r in sub if r["method"] == m]
            if not m_rows:
                continue
            x = float(np.mean([r["HDR-FLIP"] for r in m_rows]))
            y = float(np.mean([r["FovVideoVDP"] for r in m_rows]))
            sz = 95 if m == "Noisy" else 160
            ax.scatter(x, y, s=sz, color=METHOD_COLORS[m], label=m, edgecolors="black", linewidths=0.8, zorder=3)
            dx, dy = offs.get(m, (0.005, 0.08))
            ax.annotate(
                m,
                (x, y),
                xytext=(x + dx, y + dy),
                fontsize=8.5,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7, shrinkA=2, shrinkB=4),
            )
        ax.invert_xaxis()
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.30)
        ax.set_xlabel("Mean HDR-FLIP ↓ (right is better)", fontsize=10)
        ax.set_ylabel("Mean FovVideoVDP JOD ↑ (up is better)", fontsize=10)
        ax.set_title(f"Spatial vs. Temporal Pareto @ {spp} spp ({n_sc} Scenarios)", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25, linestyle="--")
    fig.suptitle("Baseline SOTA Trade-offs: Spatial Fidelity vs. Spatiotemporal Stability", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_and_bars(rows: list[dict], out_dir: Path) -> None:
    scenarios = sorted({r["scenario"] for r in rows})
    denoisers = [m for m in METHODS_ORDER if m != "Noisy"]

    fig_h = max(5.6, 0.52 * len(scenarios) + 1.4)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, fig_h), dpi=160)
    for ax, metric, title, fmt, cmap in [
        (axes[0], "HDR-FLIP", "HDR-FLIP ↓ @ 4 spp (lower is better)", ".3f", "YlOrRd"),
        (axes[1], "tWarp_gt", "Temporal Warped Error tWarp_gt ↓ @ 4 spp (lower is better)", ".3f", "PuBu"),
    ]:
        mat = np.zeros((len(scenarios), len(denoisers)))
        for i, sc in enumerate(scenarios):
            for j, m in enumerate(denoisers):
                vals = [r[metric] for r in rows if r["spp"] == 4 and r["scenario"] == sc and r["method"] == m]
                mat[i, j] = vals[0] if vals else np.nan
        im = ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(denoisers)))
        ax.set_xticklabels(denoisers, rotation=22, ha="right", fontsize=9)
        ax.set_yticks(range(len(scenarios)))
        ax.set_yticklabels([s.split("_", 1)[0] + ": " + s.split("_", 1)[1].replace("_", " ") for s in scenarios], fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for i in range(len(scenarios)):
            best_j = int(np.nanargmin(mat[i]))
            for j in range(len(denoisers)):
                val = mat[i, j]
                txt = format(val, fmt)
                weight = "bold" if j == best_j else "normal"
                color = "white" if val > np.nanmean(mat) * 1.25 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, fontweight=weight, color=color)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_dir / "scenario_heatmap_4spp.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    x = np.arange(len(denoisers))
    w = 0.36
    for ax, metric, ylabel, title in [
        (axes[0], "FovVideoVDP", "FovVideoVDP (JOD ↑)", "Mean Spatiotemporal Quality (FovVideoVDP ↑)"),
        (axes[1], "tFlicker", "Temporal Flicker (tFlicker ↓)", "Mean Temporal Flicker Error (tFlicker ↓)"),
    ]:
        v1 = [np.mean([r[metric] for r in rows if r["spp"] == 1 and r["method"] == m]) for m in denoisers]
        v4 = [np.mean([r[metric] for r in rows if r["spp"] == 4 and r["method"] == m]) for m in denoisers]
        ax.bar(x - w / 2, v1, width=w, label="1 spp", color="#9ecae1", edgecolor="black", linewidth=0.6)
        ax.bar(x + w / 2, v4, width=w, label="4 spp", color="#3182bd", edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(denoisers, rotation=18, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "scenario_bars_1spp_4spp.png", bbox_inches="tight")
    plt.close(fig)


def _render_crop_sheet(
    cache_files: list[Path],
    out_path: Path,
    title: str,
    spp_label: str = "4 spp",
    show_methods: list[tuple[str, str]] | None = None,
) -> None:
    if not cache_files:
        return
    if show_methods is None:
        show_methods = [
            ("pred_Noisy", f"Noisy ({spp_label})"),
            ("pred_OIDN_2_5_High", "OIDN 2.5 High"),
            ("pred_SVGF", "SVGF"),
            ("pred_A_SVGF", "A-SVGF"),
            ("pred_T_OIDN", "T-OIDN"),
            ("pred_OptiX_Temporal", "OptiX-Temporal"),
            ("pred_NPPD_Large", "NPPD-Large"),
            ("reference", "Reference"),
        ]
    with np.load(cache_files[0]) as d0:
        avail = set(d0.files)
    show_methods = [(k, lbl) for k, lbl in show_methods if k in avail]
    n_rows = len(cache_files)
    n_cols = len(show_methods)
    fig, axes = plt.subplots(n_rows * 2, n_cols, figsize=(2.6 * n_cols, 2.5 * n_rows * 2), dpi=140)
    for r_idx, cf in enumerate(cache_files):
        sc_title = cf.stem.rsplit("_", 1)[0]
        with np.load(cf) as d:
            exp = float(d["exposure"][0])
            ref = d["reference"].astype(np.float32)
            t = min(48, ref.shape[0] - 1)
            for c_idx, (key, label) in enumerate(show_methods):
                arr = d[key].astype(np.float32)
                srgb = hdr_to_srgb(arr[t], exposure=exp)
                ax_img = axes[2 * r_idx, c_idx]
                ax_img.imshow(srgb)
                ax_img.set_xticks([])
                ax_img.set_yticks([])
                if r_idx == 0:
                    ax_img.set_title(label, fontsize=9.5, fontweight="bold")
                if c_idx == 0:
                    ax_img.set_ylabel(sc_title.split("_", 1)[1].replace("_", " "), fontsize=8.5, fontweight="bold")

                ax_err = axes[2 * r_idx + 1, c_idx]
                if key == "reference":
                    tdiff = np.mean(np.abs(np.log1p(ref[t]) - np.log1p(ref[max(t - 1, 0)])), axis=-1)
                    ax_err.imshow(np.clip(tdiff * 4.0, 0.0, 1.0), cmap="magma")
                    if r_idx == 0:
                        ax_err.set_xlabel("|Δ_t Ref| (truth)", fontsize=7.5)
                else:
                    flip_map, _, _ = flip_evaluator.evaluate(
                        ref[t] * exp, arr[t] * exp, "HDR", inputsRGB=False, applyMagma=True, computeMeanError=True
                    )
                    ax_err.imshow(flip_map)
                    if r_idx == 0:
                        ax_err.set_xlabel("HDR-FLIP map", fontsize=7.5)
                ax_err.set_xticks([])
                ax_err.set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _panel_labels(spp, reference_spp, reference_sampler=None):
    # Counts of learned weights and biases for the exact shipped checkpoint/configuration.
    nppd = ("NPPD-Small  |  Temporal  |  15,593,341 params" if spp == 1
            else "NPPD-Large  |  Temporal  |  33,446,525 params")
    ref_label = f"Reference  |  {reference_spp:,} spp"
    if reference_sampler == "multijitter":
        ref_label += " QMC"
    return [
        f"Noisy input  |  {spp} spp",
        "à-trous  |  Spatial",
        "A-SVGF  |  Temporal",
        "OIDN-High  |  Spatial  |  3,848,387 params",
        nppd,
        "OptiX  |  Temporal  |  ~6.0M params (est.)",
        "Fine-tuned model  |  Temporal  |  4,299,902 params",
        ref_label,
    ]


def _refresh_video(source, out, labels, reference, exposure):
    """Reuse the seven display panels, preserving their exposure and native YUV samples before encoding."""
    frames, h, w, _ = reference.shape
    header = 30
    reader = imageio_ffmpeg.read_frames(str(source))
    try:
        meta = next(reader)
    finally:
        reader.close()
    if meta["size"] != (4*w, 2*(h+header)) or meta["fps"] != 24:
        raise ValueError(f"Unexpected source grid for {source}: {meta}")
    if imageio_ffmpeg.count_frames_and_secs(str(source))[0] != frames:
        raise ValueError(f"Source frame count differs for {source}")
    if source.resolve() == out.resolve():
        raise ValueError("Supply the original comparisons in a separate directory")

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        labels_image = Image.new("RGB", (4*w, 2*header), (22, 23, 24))
        draw = ImageDraw.Draw(labels_image)
        font = video_label_font()
        for i, label in enumerate(labels):
            draw.text((i%4*w+10, i//4*header+4), label, font=font)
        labels_image.save(tmp / "labels.png")
        filters = (f"[2:v]split=2[a][b];[a]crop=iw:{header}:0:0[top];[b]crop=iw:{header}:0:{header}[bottom];"
                   f"[0:v][top]overlay=0:0[t];[t][bottom]overlay=0:{h+header}[headers];"
                   f"[headers][1:v]overlay={3*w}:{h+2*header}:shortest=1[out]")
        output = tmp / out.name
        cmd = [shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
               "-threads", "2", "-i", str(source), "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{w}x{h}", "-framerate", "24", "-i", "pipe:0", "-i", str(tmp/"labels.png"),
               "-filter_complex_threads", "2", "-filter_complex", filters, "-map", "[out]", "-frames:v", str(frames),
               "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-threads", "5", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for frame in reference:
                if not np.isfinite(frame).all():
                    raise ValueError("Non-finite reference")
                rgb = np.rint(255*hdr_to_srgb(frame.astype(np.float32), exposure)).astype(np.uint8)
                proc.stdin.write(rgb.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"FFmpeg failed for {out}")
        if imageio_ffmpeg.count_frames_and_secs(str(output))[0] != frames:
            raise RuntimeError(f"Incomplete output for {out}")
        output.replace(out)


def _encode_one_video(task: tuple[Path, int, Path, Path, bool, Path | None]) -> None:
    scene, spp, cache_dir, video_dir, overwrite, reuse_video_dir = task
    out = video_dir / f"{scene.stem}_{spp}spp.mp4"
    if not overwrite and out.is_file() and out.stat().st_size > 100_000:
        return
    meta = json.loads(scene.with_suffix(".json").read_text())
    labels = _panel_labels(spp, meta["reference_spp"], meta.get("reference_sampler"))
    source = reuse_video_dir / out.name if reuse_video_dir else None
    with np.load(scene, allow_pickle=False) as archive:
        version = albedo_guide_version(archive)
        # Source MP4s have no material-guide provenance. Recompute all guided panels
        # for corrected archives, including learned denoisers.
        if source is not None and source.is_file() and version == 1:
            exposure = float(archive["comparison_exposure"].item())
            _refresh_video(source, out, labels, archive["reference"], exposure)
            print(f"Refreshed {out}", flush=True)
            return
    seq = load_sequence_npz(scene, spp=spp)
    with np.load(scene, allow_pickle=False) as archive:
        exposure = (float(archive["comparison_exposure"].item()) if "comparison_exposure" in archive
                    else auto_exposure_for_reference(seq["reference"]))
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    model = Stage4Denoiser("results/weights/temporal_finetuned.ckpt", device)
    prediction = model.denoise_sequence(seq)
    variant = "small_2_spp" if spp == 1 else "large_8_spp"
    nppd_name = "NPPD-Small" if spp == 1 else "NPPD-Large"
    methods = [
        ("OIDN-High", "pred_OIDN_2_5_High", lambda: OIDNDenoiser(quality="high").denoise_sequence(seq)),
        ("A-SVGF", "pred_A_SVGF", lambda: ASVGFDenoiser().denoise_sequence(seq)),
        ("OptiX-Temporal", "pred_OptiX_Temporal", lambda: OptiXTemporalDenoiser().denoise_sequence(seq)),
        (nppd_name, "pred_" + nppd_name.replace("-", "_"),
         lambda: NPPDDenoiser(variant=variant).denoise_sequence(seq, spp=spp)),
    ]
    baseline = {}
    cache_file = cache_dir / f"{out.stem}.npz"
    cached_predictions = (np.load(cache_file, allow_pickle=False)
                          if compatible_prediction_cache(cache_file, version) else nullcontext({}))
    with cached_predictions as cache:
        for label, key, run in methods:
            baseline[label] = cache[key] if key in cache else run()

    images = [seq["color"], SpatialAtrousDenoiser(device=device).denoise_sequence(seq),
              baseline["A-SVGF"], baseline["OIDN-High"], baseline[nppd_name], baseline["OptiX-Temporal"],
              prediction, seq["reference"]]
    encode(out, list(zip(labels, images, strict=True)), exposure, crf=13, columns=4)
    print(f"Saved {out}", flush=True)


def generate_crop_sheets_and_videos(
    cache_dir: Path,
    fig_dir: Path,
    vid_dir: Path,
    videos_only: bool = False,
    overwrite_videos: bool = False,
    data_dir: Path = Path("data/test"),
    video_workers: int = 2,
    reuse_video_dir: Path | None = None,
) -> None:
    vid_dir.mkdir(parents=True, exist_ok=True)
    if not videos_only:
        core_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("02_fast_camera_disocclusion", "03_moving_light_shadows", "04_glossy_specular_reflections", "08_complex_real_scene")
            if (cache_dir / f"{s}_4spp.npz").exists()
        ]
        hard_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("09_subsurface_scattering", "10_hair_strands_anisotropic", "11_translucent_frosted_layered", "12_volumetric_fog_godrays")
            if (cache_dir / f"{s}_4spp.npz").exists()
        ]
        new_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("13_moving_hair_strands", "14_realistic_face_sss")
            if (cache_dir / f"{s}_4spp.npz").exists()
        ]
        _render_crop_sheet(
            core_4spp,
            fig_dir / "crops_failure_modes.png",
            "Visual Failure Modes @ 4 spp (Top: Tonemapped Render | Bottom: HDR-FLIP Error)",
        )
        _render_crop_sheet(
            hard_4spp,
            fig_dir / "crops_hard_phenomena.png",
            "Hard Optical Phenomena @ 4 spp: SSS, Hair, Frosted Translucency, Volumetric God-Rays",
        )
        _render_crop_sheet(
            new_4spp,
            fig_dir / "crops_hair_and_face.png",
            "Dynamic Hair & Realistic Human Skin SSS @ 4 spp (Top: Tonemapped | Bottom: HDR-FLIP)",
        )

        mv_cache = cache_dir / "03_moving_light_shadows_4spp.npz"
        if mv_cache.exists():
            with np.load(mv_cache) as d:
                exp = float(d["exposure"][0])
                ref = d["reference"].astype(np.float32)
                t = min(48, ref.shape[0] - 1)
                cols = [
                    (k, title)
                    for k, title in [
                        ("pred_OIDN_2_5_High", "OIDN-2.5-High"),
                        ("pred_SVGF", "SVGF"),
                        ("pred_A_SVGF", "A-SVGF"),
                        ("pred_T_OIDN", "T-OIDN"),
                        ("pred_OptiX_Temporal", "OptiX-Temporal"),
                        ("pred_NPPD_Large", "NPPD-Large"),
                        ("reference", "Reference"),
                    ]
                    if k in d.files
                ]
                fig, axes = plt.subplots(2, len(cols), figsize=(2.8 * len(cols), 5.8), dpi=150)
                for j, (k, title) in enumerate(cols):
                    arr = d[k].astype(np.float32)
                    axes[0, j].imshow(hdr_to_srgb(arr[t], exposure=exp))
                    axes[0, j].set_title(title, fontsize=9.5, fontweight="bold")
                    axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
                    tdiff = np.mean(np.abs(np.log1p(arr[t]) - np.log1p(arr[t - 1])), axis=-1)
                    axes[1, j].imshow(np.clip(tdiff * 6.0, 0.0, 1.0), cmap="inferno")
                    axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
                axes[0, 0].set_ylabel(f"Frame t={t}", fontsize=9.5, fontweight="bold")
                axes[1, 0].set_ylabel("|I_t - I_{t-1}| (log)", fontsize=9.5, fontweight="bold")
                fig.suptitle("Scenario 03 (Moving Light, MV=0): Shadow Ghosting vs. Temporal Flicker", fontsize=12, fontweight="bold")
                fig.tight_layout()
                fig.savefig(fig_dir / "moving_light_temporal_diff.png", bbox_inches="tight")
                plt.close(fig)

    scenes = sorted(data_dir.glob("*.npz"))
    if not scenes:
        raise FileNotFoundError(f"No test archives in {data_dir}")
    tasks = [(scene, spp, cache_dir, vid_dir, overwrite_videos, reuse_video_dir) for scene in scenes for spp in (1, 4)]
    if video_workers < 1:
        raise ValueError("video_workers must be positive")
    with ProcessPoolExecutor(max_workers=min(video_workers, len(tasks)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(_encode_one_video, tasks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--video-workers", type=int, default=2, help="Concurrent inference and encoding processes")
    parser.add_argument("--reuse-video-dir", type=Path, help="Reuse matching native 2x4 videos at the saved comparison exposure")
    args = parser.parse_args()

    out_dir = Path("results")
    fig_dir = out_dir / "figures"
    vid_dir = out_dir / "videos"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not args.videos_only:
        rows = load_rows(out_dir / "baseline_benchmark.csv")
        plot_pareto(rows, fig_dir / "pareto_spatial_vs_temporal.png")
        plot_heatmap_and_bars(rows, fig_dir)
    generate_crop_sheets_and_videos(
        out_dir / "cache",
        fig_dir,
        vid_dir,
        videos_only=args.videos_only,
        overwrite_videos=args.overwrite,
        data_dir=args.data_dir,
        video_workers=args.video_workers,
        reuse_video_dir=args.reuse_video_dir,
    )
    print(f"Generated all diagnostic figures in {fig_dir} and videos in {vid_dir}")


if __name__ == "__main__":
    main()
