# AGENTS.md — AI Agent Onboarding & Technical Rules

This repository implements **Stages 1–4** of a **temporally stable neural denoiser for Monte Carlo ray-traced HDR image sequences (`1–8 spp`)** (NOT camera sensor noise). Every future agent or LLM session should read this file together with `docs/ARCHITECTURE_AND_HANDOFF.md` before modifying code or training models.

---

## 1. Core Goal & Mandatory Design Constraint

- **Objective:** Beat current state-of-the-art denoisers (`OptiX-Temporal`, `NPPD-Small`, `NPPD-Large`, `T-OIDN`, `OIDN 2.5.1`, `A-SVGF`, `SVGF`) across difficult dynamic path-tracing failure modes: zero-MV moving shadows & volumetric god-rays, glossy specular reflection parallax, frosted translucency, non-rigid swaying hair strands, and realistic dermal subsurface scattering (SSS).
- **Source Slide Erratum:** The original project prompt image ("6. Temporally stable neural denoiser") pasted 3 bullets from a separate topic ("Multi-resolution hash-grid for neural materials"). Ignore those neural-material bullets; only temporal Monte Carlo sequence denoising applies.
- **Cross-Platform Pure-PyTorch Rule (Stage 4+):**
  - Training runs on the NVIDIA RTX 3090 (`cuda`), **but the final denoiser MUST use strictly standard PyTorch operations** (`Conv2d`, `GroupNorm`, `GELU`, `grid_sample`, `unfold`, `MultiheadAttention`, standard tensor/linear/activation ops).
  - **NEVER** add custom CUDA C++ extensions (`torch.utils.cpp_extension`), Triton-only kernels, or OptiX/DLSS runtime dependencies to our proposed model (`src/baselines/optix_*` is a benchmark baseline only). Trained weights must run cleanly across **CUDA, Apple Silicon (MPS), ROCm, CPU, and ONNX**, including inside a **Blender Cycles** compositor pipeline.

---

## 2. Compute Environment & Repo Hygiene

- **Training / Rendering Host:** `~/Temporal-Denoiser` (`git@github.com:Saniel0/Temporal-Denoiser.git`) — one **Intel Xeon E5-2699 v3 (18 cores / 36 threads)**, **128 GiB DDR4** and an **RTX 3090 (24 GiB, 250 W limit, FP32 accumulation unlock)**. See the [benchmark system](README.md#benchmark-system) for the software versions and measurement conditions.
- **Security & Workspace Rules:**
  - **NEVER** commit or write SSH credentials/passwords into any file in the repo or docs.
  - Keep `.npz` datasets, Mitsuba scenes/meshes/HDRIs, `results/cache/`, `.venv/`, and raw logs on the RTX 3090 server (never copy multi-GB datasets or benchmark MP4s to local laptops).
- **Repository Layout & Tracked Artifacts:**
  - **Tracked:** `AGENTS.md`, `README.md`, `docs/*.md`, `src/`, `scripts/`, `results/baseline_benchmark.{csv,json}`, `results/figures/` (7 PNGs), the model workspace in `temporal_denoiser/` and the two release checkpoints in `results/weights/`.
  - Keep rendered videos on the compute server and exclude video paths from future commits, including replacements for the 28 comparison MP4s already published in commit `5522a17`. Git ignore rules cover new videos. The render-server checkout also marks the published MP4s `skip-worktree` in its local index. In other checkouts, stage source and documentation by path when tracked videos have changed.
  - **Gitignored:** `data/` (`data/test/` ~20 GB, `data/train_rtx3090/` ~88–91 GB), `assets/`, `third_party/`, `results/cache/`, `.venv/`, `*.npz`, `*.so`.

---

Both training stages and their run records live under `temporal_denoiser/`. Keep working checkpoints, preview videos and derived caches on the server. Publish the frozen base and validation-selected fine-tune under `results/weights/`. See [model workspace](temporal_denoiser/README.md).

## 3. Documentation Map

- `docs/01_project_definition.md` — Problem formulation, Stage 4 Blender Cycles compatibility rules, perceptual/spatial/temporal metrics (`HDR-FLIP`, `FovVideoVDP`, `tWarp_gt`, `tFlicker`).
- `docs/02_sota_survey.md` — Industry & 2017–2026 academic SOTA survey + baseline setup details (`OptiX-Temporal`, `OIDN 2.5.1` C-API, `NPPD`, `T-OIDN`, `A-SVGF`, `SVGF`).
- `docs/03_dataset_and_benchmark_design.md` — 16 non-looped 120-frame (`5s @ 24 fps`) stress-test scenarios, 8-baseline benchmark tables (`1 spp` & `4 spp`), failure-mode analysis, and the zero-overlap 11-archetype RTX 3090 training dataset spec.
- `docs/ARCHITECTURE_AND_HANDOFF.md` — Exact Mitsuba/G-buffer tensor schemas, coordinate conversions, Stage 4 `BaseDenoiser` integration API, and RTX 3090 + Xeon performance notes.

---

## 4. Critical Technical Conventions & Known Pitfalls

- **Camera & Motion Vectors (`src/rendering/renderer.py`):**
  - Mitsuba camera space: `+Z` forward, `+X` left, `+Y` up; pixel `(y, x)` center is `(x + 0.5, y + 0.5)`.
  - `motion_vectors[t]` (`[T, H, W, 2]`, `float32`) stores **backward screen-space flow** `(dx, dy)` in pixels such that `(x_prev, y_prev) = (x + 0.5 + dx, y + 0.5 + dy)`.
  - For `F.grid_sample(..., align_corners=False)`: `gx = 2.0 * (x_prev / W) - 1.0`, `gy = 2.0 * (y_prev / H) - 1.0`.
  - For **NPPD**: expects `(dy, dx)`. For **`OptiX-Temporal`**: expects **forward flow `-1.0 * motion_vectors`** + 3D camera-space normals.
- **G-Buffers & Albedo Safety:**
  - Version 2 of `albedo` is zero on misses and first hits whose BSDF has no diffuse-reflection lobe. Guard division before albedo demodulation. The released weights were trained with the original Mitsuba estimate. The current training corpus uses the corrected diffuse guide. Preserve the ray samples and reference targets. See the [training migration](temporal_denoiser/docs/04_model_and_training.md#training-albedo-migration) and [guide ablation](docs/03_dataset_and_benchmark_design.md#reflection-guides-and-checkpoint-transfer).
  - `roughness` (`[T, H, W]`, `float16`) feeds the Stage 4 model and the DLSS RR archive adapter. The original eight benchmark baselines did not consume this pass.
- **Strict Zero Train/Test 3D Mesh Overlap:**
  - **Test-only assets** (`src/rendering/scenarios.py`): `veach-ajar`, Stanford Dragon, `straight-hair`, and `lpshead.obj`. NEVER reference these in `src/rendering/train_generator.py`.
  - **Train-only assets** (`src/rendering/train_generator.py`): `stanford-bunny.obj`, `armadillo.obj`, `spot.obj`, `max-planck.obj`, `nefertiti.obj`, 4 held-out Mitsuba scenes (`car2`, `coffee`, `spaceship`, `volumetric-caustic`), and 6 CC0 Poly Haven 1k EXRs.
- **Mitsuba 3 / RTX 3090 Engineering Gotchas:**
  - **Cache Isolation:** Always give parallel Dr.Jit/Mitsuba shards separate `DRJIT_CACHE_DIR` and `OPTIX_CACHE_PATH` directories (`/tmp/drjit_shard$i`, `/tmp/optix_shard$i`).
  - **Long-Run Process Recycling:** Rendering >15 heterogeneous scenes in a single Mitsuba/Dr.Jit `cuda_ad_rgb` process can accumulate OptiX/Dr.Jit JIT state and fail with `CUDA_ERROR_ILLEGAL_ADDRESS` (`drjit-core/src/init.cpp:517`) or `optixModuleGetCompilationState 0x2363`. `scripts/rtx3090_generate_train.sh` uses `--max-seqs-per-run 6` (exit code `42`) with `dr.sync_thread()` + `dr.flush_malloc_cache()` so a supervisor restarts each shard cleanly with zero progress loss.
  - **BSDF Deduplication Bug:** Two shapes sharing identical BSDF parameters in `mi.load_dict` get merged into `object_<ptr>`, breaking `RigidAnimator.register_shape`. Give animated refractive/dielectric shapes distinct `int_ior` or BSDF values.
  - **VRAM Headroom:** References above 256 spp must use `renderer.py` chunked `256`-spp `float32` accumulation (never single-shot `>= 512` spp in Mitsuba wavefront mode).
- **Stage 4 Blender Cycles Transferability Rules:**
  1. Consume only **averaged HDR `Combined` color** (never depend on raw unaveraged 1-spp sample streams like `NPPD`).
  2. Apply **per-frame scale-invariant HDR log-luminance normalization**.
  3. Adapt Cycles passes cleanly (`Vector` bottom-up `dy` flip, `Denoising Albedo`, `Denoising Normal`, `Depth`, `Roughness` AOV).

---

## 5. Current Project Status & Essential Commands

- **Active test slots:** Original scenes 05 and 10 were retired. The surviving scenes occupy slots 01–14, with Kinetic Mirror Gallery at 13 and Chromatic Lightwell at 14. Slots 15 and 16 are Lantern Alley and Midnight Medusae. Published benchmark and STBN scores retain their capture identifiers. Test scene definitions specify the original ray seed.
- **Sampling policy:** Use independently seeded low-spp paths for the primary training and test archives. Preserve the existing 4-spp multijitter training input and the high-spp reference configuration. Keep the paired Mirror Gallery and Lightwell STBN and independent evaluation rays in `data/evaluation_stbn/` on the compute server. [Evaluation archive schema and findings](docs/03_dataset_and_benchmark_design.md#independent-sampling-and-stbn-in-the-comparison-videos)

- **Stage 4 release:** The frozen first-stage model and the validation-selected fine-tune are in `results/weights/`. The standard comparison videos on the compute server show a 2 × 5 grid with noisy input, A-SVGF, OIDN-High, NRD RELAX and NPPD-Small on top. The bottom row shows OptiX-Temporal, DLSS RR, DaND (the FP16 fine-tune), DaND-fast (fast02) and the reference. See [training and inference](temporal_denoiser/README.md).
- **Completed:** Stage 1 definition, Stage 2 8-baseline evaluation across **14 unique non-looped 120-frame (`512×512`) test scenarios (`252` benchmark rows)**, **7** diagnostic PNGs, and **32** standard H.264 comparison videos across **16 scenes with 1,024-spp references** (`results/videos/dand/`). The Rill comparisons and reproducibility instructions are in [the release guide](rill/release.md).
- **Training Dataset (`data/train_rtx3090/`):** The [six luminous training additions](rill/docs/archives.md#luminous-curves) bring the installed total to 292. The original split and launcher cover the first **286 × 32-frame `@ 384×384`** sequences (`26 × 11` zero-overlap archetypes, constant `1024 spp` `multijitter` QMC reference + `samples_8spp` + `color_4spp_qmc`, `~88–91 GB` total to remain 100% RAM-resident in `128 GB` DDR4), featuring **4 camera speed tiers** (`slow`, `medium`, `fast`, `whip_fast`), **8 acceleration/deceleration & exact zero-motion hold profiles** (`linear`, `ease_in_out`, `ease_in`, `ease_out`, `burst_brake`, `hold_then_move`, `move_then_hold`, `move_pause_move`), and independent object/light motion curves. Generated safely/resumably via 4 GPU shards:
  ```bash
  bash scripts/rtx3090_generate_train.sh
  ```
- **Verification & Benchmark Commands:**
  ```bash
  .venv/bin/python scripts/verify_renderer.py
  .venv/bin/python scripts/verify_metrics.py
  .venv/bin/python scripts/verify_baselines.py
  .venv/bin/python scripts/run_benchmarks.py --spps 1 4
  ```
