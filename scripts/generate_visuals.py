"""Generate publication-quality benchmark plots, failure-mode crop sheets, and MP4 videos."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
from tempfile import NamedTemporaryFile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import flip_evaluator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baselines import ASVGFDenoiser, NPPDDenoiser, OIDNDenoiser, OptiXTemporalDenoiser
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import albedo_guide_version, compatible_prediction_cache, load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from src.video_paths import DAND
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.preview_stage4 import encode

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
    # Vendor estimates and checkpoint counts are documented in the benchmark design.
    ref_label = f"Reference  |  {reference_spp:,} spp"
    if reference_sampler == "multijitter":
        ref_label += " QMC"
    return [
        f"Noisy input  |  {spp} spp",
        "A-SVGF  |  Temporal  |  handcoded",
        "OIDN-High  |  Spatial  |  3.8M FP16",
        "NRD RELAX  |  Temporal  |  handcoded",
        "NPPD-Small  |  Temporal  |  15.6M FP32",
        "OptiX  |  Temporal  |  ~6.0M FP16",
        "DLSS RR  |  Temporal  |  ~3.1M FP16",
        "DaND  |  Temporal  |  4.3M FP16",
        "DaND-fast  |  Temporal  |  3.9M FP16",
        ref_label,
    ]


def _comparison_prediction(cache_dir, scene, spp, method, dependencies, run):
    """Keep the new linear HDR predictions independently of the encoded videos."""
    if cache_dir is None:
        return np.clip(run(), 0, 65504).astype(np.float16)
    directory = cache_dir / "comparison_predictions" / method
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scene.stem}_{spp}spp.npz"
    signature = np.array([(p.stat().st_size, p.stat().st_mtime_ns) for p in (scene, *dependencies)],
                         dtype=np.int64)
    if path.is_file():
        with np.load(path, allow_pickle=False) as cache:
            if np.array_equal(cache["signature"], signature):
                return cache["prediction"]
    prediction = np.clip(run(), 0, 65504).astype(np.float16)
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez(tmp_path, prediction=prediction, signature=signature)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return prediction


def _encode_one_video(task: tuple[Path, int, Path, Path, bool]) -> None:
    scene, spp, cache_dir, video_dir, overwrite = task
    out = video_dir / f"{scene.stem}_{spp}spp.mp4"
    if not overwrite and out.is_file() and out.stat().st_size > 100_000:
        return
    meta = json.loads(scene.with_suffix(".json").read_text())
    labels = _panel_labels(spp, meta["reference_spp"], meta.get("reference_sampler"))
    seq = load_sequence_npz(scene, spp=spp)
    with np.load(scene, allow_pickle=False) as archive:
        version = albedo_guide_version(archive)
        exposure = (float(archive["comparison_exposure"].item()) if "comparison_exposure" in archive
                    else auto_exposure_for_reference(seq["reference"]))
    images = comparison_images(scene, spp, seq, cache_dir, version)
    encode(out, list(zip(labels, images, strict=True)), exposure, crf=13, columns=5)
    print(f"Saved {out}", flush=True)


def comparison_images(scene, spp, seq, cache_dir=None, version=None):
    """Run the video lineup on the supplied rays. Alternate samplers bypass archive caches."""
    rr = DLSSRayReconstruction()
    model = Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", "cuda")
    prediction = model.denoise_sequence(seq)
    fast_weights = Path("temporal_denoiser/runs/fast02/fp16.pt")
    fast = _comparison_prediction(
        cache_dir, scene, spp, "DaND-fast", [fast_weights, Path("temporal_denoiser/inference.py"),
                                              Path("temporal_denoiser/model/fast_temporal.py")],
        lambda: Stage4Denoiser(fast_weights, "cuda").denoise_sequence(seq),
    )
    relax = NRDRelaxDenoiser()
    relaxed = _comparison_prediction(
        cache_dir, scene, spp, relax.name, [relax.binary, Path("src/baselines/nrd_relax.py"),
                                             relax.binary.with_name("libNRD.so")],
        lambda: relax.denoise_sequence(seq),
    )
    variant = "small_2_spp" if spp == 1 else "small_4_spp"
    methods = [
        ("OIDN-High", "pred_OIDN_2_5_High", lambda: OIDNDenoiser(quality="high").denoise_sequence(seq)),
        ("A-SVGF", "pred_A_SVGF", lambda: ASVGFDenoiser().denoise_sequence(seq)),
        ("OptiX-Temporal", "pred_OptiX_Temporal", lambda: OptiXTemporalDenoiser().denoise_sequence(seq)),
        ("NPPD-Small", "pred_NPPD_Small",
         lambda: NPPDDenoiser(variant=variant).denoise_sequence(seq, spp=spp)),
    ]
    baseline = {}
    cache_file = cache_dir / f"{scene.stem}_{spp}spp.npz" if cache_dir is not None else None
    cached_predictions = (np.load(cache_file, allow_pickle=False)
                          if cache_file is not None and compatible_prediction_cache(cache_file, version, scene) else nullcontext({}))
    with cached_predictions as cache:
        for label, key, run in methods:
            baseline[label] = cache[key] if key in cache else run()

    return [
        seq["color"], baseline["A-SVGF"], baseline["OIDN-High"], relaxed, baseline["NPPD-Small"],
        baseline["OptiX-Temporal"], rr.denoise_sequence(seq), prediction, fast, seq["reference"],
    ]


def generate_crop_sheets_and_videos(
    cache_dir: Path,
    fig_dir: Path,
    vid_dir: Path,
    videos_only: bool = False,
    overwrite_videos: bool = False,
    data_dir: Path = Path("data/test"),
    video_workers: int = 2,
    reuse_video_dir: Path | None = None,
    video_spps: tuple[int, ...] = (1, 4),
) -> None:
    vid_dir.mkdir(parents=True, exist_ok=True)
    if not videos_only:
        def current_cache(name):
            scene = data_dir / (name + ".npz")
            cache = cache_dir / (name + "_4spp.npz")
            if not scene.is_file() or not cache.is_file():
                return False
            with np.load(scene, allow_pickle=False) as archive:
                return compatible_prediction_cache(cache, albedo_guide_version(archive), scene)

        core_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("02_fast_camera_disocclusion", "03_moving_light_shadows", "04_glossy_specular_reflections", "07_complex_real_scene")
            if current_cache(s)
        ]
        hard_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("08_subsurface_scattering", "10_hair_strands_anisotropic", "09_translucent_frosted_layered", "10_volumetric_fog_godrays")
            if current_cache(s)
        ]
        new_4spp = [
            cache_dir / f"{s}_4spp.npz"
            for s in ("11_moving_hair_strands", "12_realistic_face_sss")
            if current_cache(s)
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
        if current_cache("03_moving_light_shadows"):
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
    if reuse_video_dir is not None:
        print("--reuse-video-dir is deprecated. Rebuilding the RR layout from HDR inputs.", flush=True)
    tasks = [(scene, spp, cache_dir, vid_dir, overwrite_videos)
             for scene in scenes for spp in dict.fromkeys(video_spps)]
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
    parser.add_argument("--video-spps", type=int, nargs="+", choices=(1, 4), default=(1, 4),
                        help="Sample counts to encode (default: 1 and 4)")
    parser.add_argument("--reuse-video-dir", type=Path, help="Deprecated. The RR layout is rebuilt from the HDR sequences.")
    args = parser.parse_args()

    out_dir = Path("results")
    fig_dir = out_dir / "figures"
    vid_dir = DAND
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
        video_spps=tuple(args.video_spps),
    )
    print(f"Generated all diagnostic figures in {fig_dir} and videos in {vid_dir}")


if __name__ == "__main__":
    main()
