# DaND temporal ray-tracing denoiser

A cross-platform temporal denoiser for Monte Carlo path-traced animation. The test suite contains 16 rendered scenes, each with 120 frames at 512 × 512 and a 1,024-spp reference. Lantern Alley (15) tests fast relighting on wet cobblestones. Midnight Medusae (16) combines moving colored beams, scattering water and translucent jellyfish. The numerical benchmark and seven figures report the earlier 14-scene evaluation. [Benchmark methods and reference revisions](docs/03_dataset_and_benchmark_design.md)

The primary training and test ray buffers use independently seeded 1-spp paths. Kinetic Mirror Gallery and Chromatic Lightwell (current slots 13 and 14, originally 15 and 16) also have a retained spatiotemporal blue-noise (STBN) evaluation set with matched independent controls at 1 and 4 spp. All eight denoisers kept the same 1-spp HDR-FLIP ranking under both samplers in both scenes. [Sampling verification and results](docs/03_dataset_and_benchmark_design.md#independent-sampling-and-stbn-in-the-comparison-videos)

## DaND

The model accepts averaged HDR radiance, albedo, normals, depth, roughness and backward motion vectors. It carries a recurrent state between frames. The release includes the frozen first-stage checkpoint and the fine-tuned checkpoint selected at update 2,800. Both can run with standard PyTorch operations. [Model and usage](temporal_denoiser/) · [Release weights](results/weights/)

## DaND-fast

DaND-fast, the selected `fast02` student, denoised native 1920 × 1080 frames in 7.84 ms median and 8.19 ms p95 on an RTX 3090 with TensorRT. The FP16 release took 46.31 ms median on the same clip. Across six held-out 512 × 512 scenes at 1 and 4 spp, the student increased mean HDR-FLIP by 3.2%. Glossy reflections and delayed response to lighting changes remain its largest weaknesses. The checkpoint supports standard PyTorch inference and has a dynamic ONNX export. [Student results and usage](temporal_denoiser/runs/fast02/) · [1080p comparisons with DLSS RR and NPPD-Small](temporal_denoiser/runs/fast02/native_comparison.md)

The later native-resolution, guided and INT8 trials are archived with their retained artifacts. Fast02 remains the realtime baseline. [Research results and model inventory](temporal_denoiser/runs/fast_guided01/)

## Key Features & Results

- **Comprehensive Non-Looped 120-Frame Benchmark (`data/test/`):** 16 unique, non-repeating 5-second trajectories (`5s @ 24 fps`, `512×512`) spanning indirect GI, fast disocclusions, zero-MV moving shadows, glossy parallax, thin geometry, refractive caustics, `veach-ajar`, volumetric SSS, **non-rigid wind-swaying hair strands (`bsplinecurve` + exact non-rigid MVs)**, frosted translucency, volumetric god-rays, a kinetic sculpture in angled mirrors, a chromatic lightwell with moving illumination, and a **realistic human head skin-SSS portrait (`Lee Perry-Smith`)**.
- **8-Baseline Evaluation @ `1 spp` & `4 spp`:** Includes **NVIDIA OptiX AI Temporal Denoiser** (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV`), **Intel OIDN 2.5.1** via persistent C-API (**38× faster** than CLI with zero numerical diff), **NPPD-Small / Large**, **T-OIDN**, **SVGF**, and **A-SVGF**.
- **Zero-Overlap 11-Archetype Training Generator (`src/rendering/train_generator.py`):** Pre-renders `32`-frame `@ 384×384` sequences at **constant `1024 spp` `multijitter` QMC reference** + **`samples_8spp`** (`8` independent `1-spp` buffers) + **`color_4spp_qmc`** (`1` stratified `4-spp` QMC pass), with strict zero 3D-mesh overlap against `data/test/` (using `stanford-bunny`, `armadillo`, `spot`, `max-planck`, `nefertiti`, 4 held-out Mitsuba scenes `car2`/`coffee`/`spaceship`/`volumetric-caustic`, and 6 Poly Haven CC0 1k HDRIs).
- **32 standard comparison videos.** The current renders are in `results/videos/` on the compute server. Each scene has a 1-spp and a 4-spp video at 24 fps. Each 2560 × 1084 grid preserves all ten 512 × 512 images at native resolution, with 30-pixel label bars. The top row shows noisy input, A-SVGF, OIDN-High, NRD RELAX and NPPD-Small. The bottom row shows OptiX-Temporal, DLSS RR, DaND, DaND-fast and the high-spp reference. [Previously published comparisons](https://github.com/Saniel0/Temporal-Denoiser/tree/5522a1760c6151402d3c77e10542d0a2be1266c999e02c9c68b51e33bbbbed7a/results/videos)

## Repository Structure

```text
├── AGENTS.md                              # AI agent onboarding: constraints, conventions, pitfalls & server rules
├── docs/
│   ├── 01_project_definition.md           # Stage 1: Problem formulation, cross-platform rule & metrics
│   ├── 02_sota_survey.md                  # Stage 2: Industry & 2017–2026 academic SOTA survey
│   ├── 03_dataset_and_benchmark_design.md # Stage 3: 16-scenario (120f) dataset, MV checks, 8-baseline benchmarks
│   └── ARCHITECTURE_AND_HANDOFF.md        # Technical spec, Blender transfer guide & RTX-3090 handoff
├── src/
│   ├── rendering/
│   │   ├── renderer.py                    # Mitsuba 3 renderer, chunked 256-spp ref, samples_8spp + 4spp_qmc, async .npz
│   │   ├── scenarios.py                   # Registry for the 16 test scenarios
│   │   ├── lighting_scenes.py             # Lantern Alley and Midnight Medusae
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
├── temporal_denoiser/                     # Model, training scripts, documentation and run records
├── scripts/
│   ├── verify_renderer.py                 # Analytical MV verification & GPU speed benchmark
│   ├── verify_metrics.py                  # Unit tests for spatial & temporal metrics
│   ├── verify_baselines.py                # Sanity check across baselines
│   ├── generate_test_suite.py             # Render all 16 scenarios (120f @ 512x512, sharded + async .npz)
│   ├── generate_train_set.py              # Scaled 11-archetype training generator (samples_8spp + 4spp_qmc)
│   ├── setup_rtx3090.sh                   # Linux RTX 3090 CUDA environment setup
│   ├── rtx3090_render_test_suite.sh       # 4-shard RTX 3090 test-suite launcher (isolated caches)
│   ├── rtx3090_generate_train.sh          # Configurable N-shard (default 4) RTX 3090 train generator (1024-spp ref)
│   ├── run_benchmarks.py                  # Benchmark all 8 baselines at 1 spp & 4 spp
│   ├── generate_visuals.py                # Pareto/heatmaps/crops + multi-core raw-pipe 24fps MP4s
│   └── generate_train_videos.py           # 5-panel MP4 previews of training data (1/4/8 SPP, 4 SPP QMC, Reference)
├── data/                                  # Gitignored datasets (test: 16x120f; train_rtx3090: 286x32f ~88-91GB)
└── results/
    ├── baseline_benchmark.csv / .json     # Full 14-scenario x 9-method x 2-spp (252 rows) benchmark table
    ├── weights/                           # Frozen base and selected fine-tune
    ├── figures/                           # 7 diagnostic plots & failure-mode crop sheets
    └── videos/                            # 32 standard comparison MP4s (16 scenes at 1 and 4 spp)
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

Run the benchmark and build the comparison videos on the RTX server with the following commands.

```bash
.venv/bin/python scripts/generate_test_suite.py --frames 120
.venv/bin/python scripts/run_benchmarks.py --spps 1 4
PYTHONPATH=. .venv/bin/python scripts/generate_visuals.py --overwrite
```

To rerender just the comparison videos from the existing ray data on the compute server, run `PYTHONPATH=. .venv/bin/python scripts/generate_visuals.py --videos-only --overwrite`. Add `--video-spps 4` to replace only the 4-spp grids. The NPPD panel uses the authors’ `small_4_spp` checkpoint for 4-spp input and `small_2_spp` for 1-spp input. The generator uses the native NGX and Vulkan NRD backends installed on the RTX server. It saves DaND-fast and RELAX linear HDR sequences under `results/cache/comparison_predictions/`. The CSV, JSON and aggregate plots report the original eight-baseline benchmark. [RELAX build and archive inputs](docs/03_dataset_and_benchmark_design.md#nrd-relax-on-the-test-archives) · [RR build and guide conventions](docs/02_sota_survey.md#running-ray-reconstruction-on-the-archived-sequences)

For older test archives, run `PYTHONPATH=. .venv/bin/python scripts/refresh_test_albedo.py` before rebuilding videos. This removes spurious glossy highlights from the diffuse material guide. The released checkpoint accepts the corrected guide with its existing weights. [Guide and checkpoint evaluation](docs/03_dataset_and_benchmark_design.md#reflection-guides-and-checkpoint-transfer)

The server's 286 training sequences now use the corrected diffuse albedo guide. The migration preserved the original ray samples and reference images byte-for-byte and verified the training and validation crops. [Training migration and verification](temporal_denoiser/docs/04_model_and_training.md#training-albedo-migration)
