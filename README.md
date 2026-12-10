# Temporally Stable Ray-Tracing Neural Denoiser (Stages 1–3)

Research & engineering foundation for a **cross-platform, temporally stable neural denoiser for Monte Carlo path-traced image sequences**, benchmarked across **14 stress-test scenarios (120 frames, 5s @ 24 fps, `512×512`, `768–2048 spp` references)** against **8 SOTA & classical baselines** (`NPPD-Large`, `NPPD-Small`, `NVIDIA OptiX-Temporal`, `T-OIDN`, `Intel OIDN 2.5.1 High / Fast`, `A-SVGF`, `SVGF`).

## Key Features & Results

- **Comprehensive Non-Looped 120-Frame Benchmark (`data/test/`):** 14 unique, non-repeating 5-second trajectories (`5s @ 24 fps`, `512×512`) spanning indirect GI, fast disocclusions, zero-MV moving shadows, glossy parallax, thin geometry, refractive caustics, `veach-ajar`, volumetric SSS, static & **non-rigid wind-swaying hair strands (`bsplinecurve` + exact non-rigid MVs)**, frosted translucency, volumetric god-rays, and a **realistic human head skin-SSS portrait (`Lee Perry-Smith`)**.
- **8-Baseline Evaluation @ `1 spp` & `4 spp`:** Includes **NVIDIA OptiX AI Temporal Denoiser** (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV`), **Intel OIDN 2.5.1** via persistent C-API (**38× faster** than CLI with zero numerical diff), **NPPD-Small / Large**, **T-OIDN**, **SVGF**, and **A-SVGF**.
- **Zero-Overlap 11-Archetype Training Generator (`src/rendering/train_generator.py`):** Pre-renders `32`-frame `@ 384×384` sequences at **constant `1024 spp` `multijitter` QMC reference** + **`samples_8spp`** (`8` independent `1-spp` buffers) + **`color_4spp_qmc`** (`1` stratified `4-spp` QMC pass), with strict zero 3D-mesh overlap against `data/test/` (using `stanford-bunny`, `armadillo`, `spot`, `max-planck`, `nefertiti`, 4 held-out Mitsuba scenes `car2`/`coffee`/`spaceship`/`volumetric-caustic`, and 6 Poly Haven CC0 1k HDRIs).
- **All 28 Comparison Videos Tracked in Git:** Compact 5-second `1152×768` 24-fps H.264 grids in [`results/videos/`](results/videos/) covering all **14 scenarios × `{1 spp, 4 spp}`**.

## Repository Structure

```text
├── AGENTS.md                              # AI agent onboarding: constraints, conventions, pitfalls & server rules
├── docs/
│   ├── 01_project_definition.md           # Stage 1: Problem formulation, cross-platform rule & metrics
│   ├── 02_sota_survey.md                  # Stage 2: Industry & 2017–2026 academic SOTA survey
│   ├── 03_dataset_and_benchmark_design.md # Stage 3: 14-scenario (120f) datasets, MV checks, 8-baseline benchmarks
│   └── ARCHITECTURE_AND_HANDOFF.md        # Technical spec, Blender transfer guide & RTX-3090 handoff
├── src/
│   ├── rendering/
│   │   ├── renderer.py                    # Mitsuba 3 renderer, chunked 256-spp ref, samples_8spp + 4spp_qmc, async .npz
│   │   ├── scenarios.py                   # 14 stress-test scenarios (120f unique non-looped motion, SSS, hair, face)
│   │   ├── textures.py                    # Procedural wood, marble, plaster, tile, metal, weave bitmaps
│   │   └── train_generator.py             # 11-archetype zero-overlap generator (multijitter QMC + HDRIs + 4 real scenes)
│   ├── data/
│   │   └── dataset.py                     # PyTorch SequenceDenoisingDataset (random 1-8 spp subsets + 4spp_qmc mix)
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
│   ├── generate_train_set.py              # Scaled 11-archetype training generator (samples_8spp + 4spp_qmc)
│   ├── setup_rtx3090.sh                   # Linux RTX 3090 CUDA environment setup
│   ├── rtx3090_render_test_suite.sh       # 4-shard time-balanced RTX 3090 test-suite launcher (isolated caches)
│   ├── rtx3090_generate_train.sh          # Configurable N-shard (default 4) RTX 3090 train generator (1024-spp ref)
│   ├── run_benchmarks.py                  # Benchmark all 8 baselines at 1 spp & 4 spp (caches all 28 sequences)
│   ├── generate_visuals.py                # Pareto/heatmaps/crops + multi-core raw-pipe 24fps MP4s
│   └── generate_train_videos.py           # 5-panel MP4 previews of training data (1/4/8 SPP, 4 SPP QMC, Reference)
├── data/                                  # Gitignored datasets (test: 14x120f ~20GB; train_rtx3090: 286x32f ~88-91GB)
└── results/
    ├── baseline_benchmark.csv / .json     # Full 14-scenario x 9-method x 2-spp (252 rows) benchmark table
    ├── figures/                           # 7 diagnostic plots & failure-mode crop sheets
    └── videos/                            # 28 compact 5s 24-fps H.264 comparison MP4s (14 x {1spp, 4spp}, 157 MB)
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
