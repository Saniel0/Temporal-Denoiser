# Temporally Stable Ray-Tracing Neural Denoiser (Stages 1–3)

Research & engineering foundation for a **cross-platform, temporally stable neural denoiser for Monte Carlo path-traced image sequences**, benchmarked across **14 stress-test scenarios (120 frames, 5s @ 24 fps, `512×512`, `768–2048 spp` references)** against **8 SOTA & classical baselines** (`NPPD-Large`, `NPPD-Small`, `NVIDIA OptiX-Temporal`, `T-OIDN`, `Intel OIDN 2.5.1 High / Fast`, `A-SVGF`, `SVGF`).

## Key Features & Results

- **Comprehensive 120-Frame Benchmark (`data/test/`):** 14 scenarios spanning indirect GI, fast disocclusions, zero-MV moving shadows, glossy parallax, thin geometry, refractive caustics, `veach-ajar`, volumetric SSS, static & **non-rigid wind-swaying hair strands (`bsplinecurve` + exact non-rigid MVs)**, frosted translucency, volumetric god-rays, and a **realistic human head skin-SSS portrait (`Lee Perry-Smith`)**.
- **8-Baseline Evaluation @ `1 spp` & `4 spp`:** Includes **NVIDIA OptiX AI Temporal Denoiser** (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` at **`9.8 ms/frame`** on RTX 3090), **Intel OIDN 2.5.1** via persistent C-API (**`7.4–9.2 ms/frame`**, 38× faster than CLI with zero numerical diff), **NPPD-Small / Large**, **T-OIDN**, **SVGF**, and **A-SVGF**.
- **Why Mitsuba 3 -> Transfers Cleanly to Blender Cycles:** Generated with Mitsuba 3.9.1 (`cuda_ad_rgb` / `metal_ad_rgb`) for deterministic Python/Dr.Jit control and exact analytical rigid + non-rigid motion vectors; designed so the Stage 4 pure-PyTorch denoiser transfers cleanly to **Blender Cycles** (averaged `Combined`-pass primary input + HDR log-luminance normalization + G-buffer pass adapter).
- **24-fps Comparison Videos Tracked in Git:** Compact 5-second `1152×768` H.264 grids in [`results/videos/`](results/videos/) (`2.5–9.8 MB` each).

## Repository Structure

```text
├── docs/
│   ├── 01_project_definition.md           # Stage 1: Problem formulation, cross-platform rule & metrics
│   ├── 02_sota_survey.md                  # Stage 2: Industry & 2017–2026 academic SOTA survey
│   ├── 03_dataset_and_benchmark_design.md # Stage 3: 14-scenario (120f) datasets, MV checks, 8-baseline benchmarks
│   └── ARCHITECTURE_AND_HANDOFF.md        # Technical spec, Blender transfer guide & RTX-3090 handoff
├── src/
│   ├── rendering/
│   │   ├── renderer.py                    # Mitsuba 3 renderer, chunked 256-spp ref, async .npz, non-rigid MV hook
│   │   ├── scenarios.py                   # 14 stress-test scenarios (120f multi-cycle motion, SSS, moving hair, face)
│   │   ├── textures.py                    # Procedural wood, marble, plaster, tile, metal, weave bitmaps
│   │   └── train_generator.py             # 9-archetype scaled generator (incl. facial_sss_portrait & moving hair)
│   ├── data/
│   │   └── dataset.py                     # PyTorch SequenceDenoisingDataset loader (ready for Stage 4)
│   ├── metrics/
│   │   └── evaluator.py                   # HDR-FLIP, LDR-FLIP, FovVideoVDP (CUDA 24fps), tWarp_gt, tFlicker
│   └── baselines/
│       ├── oidn_wrapper.py                # Intel OIDN 2.5.1 (persistent libOpenImageDenoise C-API + CLI fallback)
│       ├── optix_bridge.cpp / optix_wrapper.py # NVIDIA OptiX AI Temporal Denoiser (TEMPORAL_AOV, ctypes)
│       ├── svgf.py                        # PyTorch CUDA/MPS SVGF (2017) & A-SVGF (2018)
│       ├── temporal_oidn.py               # Motion-compensated variance-clamped T-OIDN
│       └── nppd_wrapper.py                # Pretrained NPPD (15M ConvUNet & 30M ConvUNeXt)
├── scripts/
│   ├── verify_renderer.py                 # Analytical MV verification & GPU speed benchmark
│   ├── verify_metrics.py                  # Unit tests for spatial & temporal metrics
│   ├── verify_baselines.py                # Sanity check across baselines
│   ├── generate_test_suite.py             # Render all 14 scenarios (120f @ 512x512, sharded + async .npz)
│   ├── generate_train_set.py              # Scaled 9-archetype training generator (sharding/prefix/async)
│   ├── setup_rtx3090.sh                   # Linux RTX 3090 CUDA environment setup
│   ├── rtx3090_generate_train.sh          # Dual-shard RTX 3090 generator: 300 x 32f @ 384x384 (ref=384)
│   ├── run_benchmarks.py                  # Benchmark all 8 baselines at 1 spp & 4 spp (CUDA FovVideoVDP)
│   └── generate_visuals.py                # Pareto/heatmaps/crops + multi-core raw-pipe 24fps MP4s
├── data/                                  # Gitignored datasets (test: 14x120f ~20GB; train: 40 starter + train_rtx3090)
└── results/
    ├── baseline_benchmark.csv / .json     # Full 14-scenario x 9-method x 2-spp (252 rows) benchmark table
    ├── figures/                           # 7 diagnostic plots & failure-mode crop sheets
    └── videos/                            # 12 compact 5s 24-fps H.264 comparison MP4s (tracked in Git)
```

## Quick Start (macOS Apple Silicon or Linux RTX 3090)

- **macOS:** `uv sync --python /opt/homebrew/bin/python3.13 && brew install open-image-denoise`
- **RTX 3090 Server:** `bash scripts/setup_rtx3090.sh && bash scripts/rtx3090_generate_train.sh`

Verify renderer, metrics, and baselines:

```bash
.venv/bin/python scripts/verify_renderer.py
.venv/bin/python scripts/verify_metrics.py
.venv/bin/python scripts/verify_baselines.py
```

Reproduce full 14-scenario (120-frame @ 24 fps) benchmark & visuals:

```bash
.venv/bin/python scripts/generate_test_suite.py --frames 120
.venv/bin/python scripts/run_benchmarks.py --spps 1 4
.venv/bin/python scripts/generate_visuals.py
```
