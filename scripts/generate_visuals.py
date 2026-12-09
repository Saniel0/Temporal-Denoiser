"""Generate publication-quality benchmark plots, failure-mode crop sheets, and MP4 videos."""
from __future__ import annotations

import csv
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import shutil
import subprocess
from pathlib import Path

import flip_evaluator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from src.metrics.evaluator import hdr_to_srgb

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


def _encode_one_video(task: tuple[Path, Path, str, bool]) -> None:
    """Render 3x2 labeled 24-fps comparison MP4 via preloaded arrays + raw ffmpeg pipe."""
    cf, vid_dir, ffmpeg_bin, overwrite = task
    stem = cf.stem
    is_1spp = stem.endswith("_1spp")
    out_mp4 = vid_dir / f"{stem}.mp4"
    if out_mp4.exists() and not overwrite and out_mp4.stat().st_size > 100_000:
        print(f"  Skipping existing video -> {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    grid_methods = [
        ("pred_Noisy", "Noisy 1spp" if is_1spp else "Noisy 4spp"),
        ("pred_OIDN_2_5_High", "OIDN-High"),
        ("pred_A_SVGF", "A-SVGF"),
        ("pred_OptiX_Temporal", "OptiX-Temporal"),
        ("pred_NPPD_Small" if is_1spp else "pred_NPPD_Large", "NPPD-Small" if is_1spp else "NPPD-Large"),
        ("reference", "Reference"),
    ]
    with np.load(cf) as d:
        grid_methods = [
            (k, lbl) if k in d.files else ("pred_SVGF", "SVGF")
            for k, lbl in grid_methods
        ]
        exp = float(d["exposure"][0])
        # Preload each method array once (eliminates T x redundant zlib decompression!)
        arrays = {k: d[k].astype(np.float32) for k, _ in grid_methods}

    T = next(iter(arrays.values())).shape[0]
    tile_w, tile_h = 384, 384
    canvas_w, canvas_h = tile_w * 3, tile_h * 2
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
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-threads",
            "4",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    try:
        for t in range(T):
            canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for idx, (key, label) in enumerate(grid_methods):
                srgb = (hdr_to_srgb(arrays[key][t], exposure=exp) * 255.0).clip(0, 255).astype(np.uint8)
                im = Image.fromarray(srgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                rx, ry = (idx % 3) * tile_w, (idx // 3) * tile_h
                canvas.paste(im, (rx, ry))
                draw.rectangle([rx + 6, ry + 6, rx + 148, ry + 28], fill=(0, 0, 0))
                draw.text((rx + 12, ry + 10), f"{label} (f={t:02d})", fill=(255, 255, 255))
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
    finally:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} for {out_mp4}")
    print(f"  Saved video -> {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.1f} MB)")


def generate_crop_sheets_and_videos(
    cache_dir: Path,
    fig_dir: Path,
    vid_dir: Path,
    videos_only: bool = False,
    overwrite_videos: bool = False,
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

    import imageio_ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    cache_files = sorted(cache_dir.glob("*.npz"))
    tasks = [(cf, vid_dir, ffmpeg_bin, overwrite_videos) for cf in cache_files]
    n_workers = min(12, max(1, os.cpu_count() or 4), len(tasks))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(_encode_one_video, tasks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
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
    )
    print(f"Generated all diagnostic figures in {fig_dir} and videos in {vid_dir}")


if __name__ == "__main__":
    main()
