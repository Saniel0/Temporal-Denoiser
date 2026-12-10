# Stage 3: Dataset Design, Verification & 14-Scenario Benchmark Results

This document details the Mitsuba 3 rendering pipeline, **why Mitsuba 3 was chosen over Blender (and how Stage 4 ensures smooth Blender Cycles transfer)**, the **14-scenario 120-frame (5s @ 24 fps, unique non-looped motion) stress-test benchmark suite** (including non-rigid aperiodic wind-swaying hair strands and the realistic Lee Perry-Smith human head SSS portrait), the upgraded **11-archetype zero-overlap RTX 3090 training generator**, RTX 3090 4-shard performance engineering findings, and quantitative + visual findings across all **8 baselines** (`Noisy`, `OIDN-2.5-Fast`, `OIDN-2.5-High`, `SVGF`, `A-SVGF`, `T-OIDN`, `OptiX-Temporal`, `NPPD-Small`, `NPPD-Large`) at **1 spp** and **4 spp**.

---

## 1. Rendering Pipeline, Verification & Mitsuba-to-Blender Design

- **Renderer:** Mitsuba 3.9.1 (`cuda_ad_rgb` on RTX 3090 CUDA -> `metal_ad_rgb` on Apple Silicon Metal -> `llvm_ad_rgb`), using `box` reconstruction filtering for 1:1 pixel alignment with deterministic pixel-center G-buffers (`src/rendering/renderer.py`).
- **Chunked High-SPP Reference Accumulation:** References >256 spp are accumulated across independent seeds in **`256`-spp `float32` chunks** (`chunk_max = 256`) before averaging into `float16`, preventing Mitsuba wavefront VRAM OOM at `768–2048 spp`.
- **Exact Analytical Rigid + Non-Rigid Motion Vectors:** Computed per pixel from first-hit world coordinates, per-shape rigid delta transforms (`RigidAnimator` supporting `.to_world`, `Mesh` `vertex_positions`, and `bsplinecurve` scenes), optional **`custom_prev_pos_fn`** (closed-form wind displacement for deforming hair control points in `13_moving_hair_strands` & swaying `hair_strands`), and exact Mitsuba perspective projection (`+Z` forward, `+X` left, `+Y` up).
- **Pre-Render Verification (`scripts/verify_renderer.py` & Scenario 13 check):**
  - Camera projection round-trip error: **0.000107 px** max.
  - 5-frame combined camera + moving/rotating object test: **max warped albedo MAE = 0.01129** (< 0.02 threshold).
  - 5-frame `13_moving_hair_strands` non-rigid hair check: **overall mean `|mv| = 2.15 px`**, **hair pixels mean `|mv| = 3.34 px`**.

### Why Mitsuba 3 Instead of Blender for Training & Benchmark Data Generation
1. **In-Memory Python/Dr.Jit Mutation:** Scenes, cameras, `bsplinecurve` hair strands, and `volpath` media are updated frame-to-frame directly on the GPU without `.blend` reloads or subprocess serialization overhead.
2. **Exact Sub-Pixel Analytical Rigid + Non-Rigid Motion Vectors:** Eliminates Cycles rasterized vector-pass quantization bugs and lets us verify warp accuracy mathematically to `< 0.00011 px`.
3. **Flexible Unaveraged & Chunked Reference Splitting:** Cleanly extracts independent 1-spp renders (`samples_4spp` for test / `samples_8spp` for training), stratified `2×2` `multijitter` QMC `4-spp` passes (`color_4spp_qmc`), and `256`-spp-chunked `768–2048 spp` references in one pass.
4. **Cross-Platform Execution:** Identical codebase runs on RTX 3090 `cuda_ad_rgb` and Apple Silicon `metal_ad_rgb` (plus CPU `llvm_ad_rgb`).

### Stage 4 Design Characteristics for Smooth Blender Cycles Transfer
To ensure the Stage 4 neural denoiser generalizes cleanly when dropped into **Blender Cycles**:
- **Require only averaged HDR radiance (`Combined` pass)** at inference (unlike `NPPD`, which requires unaveraged 1-spp sample streams). Training combines `samples_8spp` subsets (`1–8 spp`) with native `multijitter` `color_4spp_qmc` passes matching Cycles' QMC spectrum, plus convex `16–64+ spp` clean-preservation mixes in Stage 4 so offline renders are never over-smoothed.
- **Use scale-invariant per-frame HDR log-luminance normalization** so arbitrary Cycles lighting intensities/HDRIs stay in-distribution (backed by 6 CC0 Poly Haven EXR HDRIs in `hdri_outdoor_clutter`).
- **Map Cycles passes cleanly via a lightweight adapter** (`Combined`, `Denoising Albedo`, `Denoising Normal`, `Depth`, `Vector` with `dy` sign flip for OpenGL bottom-up $Y$, plus `Roughness` AOV).
- **Pure standard PyTorch / ONNX ops** for native execution inside a Blender Python Compositor add-on across CUDA/MPS/CPU, plus optional fine-tuning on real Cycles demo scenes in Stage 4.

---

## 2. RTX 3090 + 36-Thread Xeon Performance Engineering Findings

1. **CUDA Driver Spin-Wait vs. GPU Saturation:** Live telemetry showed single-worker Mitsuba `cuda_ad_rgb` already hit high GPU load while leaving single-core CPU bottlenecks from CUDA spin-waiting + single-threaded `np.savez_compressed()` (~**70s** stall per `1.5 GB` 120-frame scene), and even 2 concurrent shards still dropped briefly to **`0% SM`** during inter-frame CPU G-buffer/MV extraction.
2. **Built-In Async Compression & 4-Shard GPU Workers (`100% SM` Sustained):** Moving `np.savez_compressed()` (atomic `.tmp.npz` rename) to `ThreadPoolExecutor(max_workers=4)` + scaling to **4 time-balanced GPU shards** with isolated `DRJIT_CACHE_DIR` / `OPTIX_CACHE_PATH` (`scripts/rtx3090_render_test_suite.sh`, `scripts/rtx3090_generate_train.sh` configurable `NUM_SHARDS=4`) eliminates inter-frame stalls and sustains **`100% SM` / `249–250 W` TDP** (`~3.7–4.0 GB / 24 GB` VRAM, `~71–72°C`) across ~`7–8 / 36` Xeon threads.
3. **Native OIDN C-API (`38×` Speedup):** Replacing per-frame `oidnDenoise` CLI + `.pfm` disk I/O with a persistent `ctypes` binding to `~/.local/oidn/lib/libOpenImageDenoise.so` (`OIDN_DEVICE_TYPE_DEFAULT`) cut OIDN latency from **`283.8 ms/f`** down to **`7.38 ms/f`** (`4.93 ms/f` Fast) with **`0.000000e+00`** bit difference on frame 0.
4. **OptiX-Temporal Ablation:** Verified `OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` requires **forward flow (`-mv`)** (`0.0618 / 9.253` vs `0.0889 / 8.544` for wrong-sign `+mv` on `02_fast_camera_disocclusion`) and GPU-accelerated camera-space normals.
5. **Multi-Core Evaluation & Visualization (`27×` Video Speedup):** Running `pyfvvdp` on CUDA @ 24 fps (`5.09s` for 120 frames) + sharding `run_benchmarks.py` across 4 parallel Xeon processes + preloading `.npz` arrays once before piping raw `rgb24` frames via `ProcessPoolExecutor` to `ffmpeg` cut remaining 4 MP4 encoding time from ~13 minutes to **29 seconds**.
6. **PyTorch Training Throughput on RTX 3090:** `TF32` GEMM = **`57.22 TFLOPS`** (`FP16` = **`124.62 TFLOPS`**, `BF16` = **`124.46 TFLOPS`**, `Conv2d` = **`0.72 ms`**), and keeping the compressed training set under `~92 GB` lets all training sequences stay completely **RAM-resident in the server's `128 GB` DDR4 page cache**.

---

## 3. Benchmark & Training Datasets

### 3.1 Fourteen Stress-Test Benchmark Scenarios (`data/test/*.npz`, 120 Frames @ `512×512`)
Each sequence contains **120 unique, non-looped frames (`5s @ 24 fps`) @ `512×512`** (`~20 GB` total compressed `.npz`).

| Scenario | Integrator | Ref SPP | Size (MB) | Render Time | Primary Stress Target |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `01_indirect_gi_interior` | `path` | 2048 | 1503.0 | 693.9s | Multi-bounce indirect GI blotchiness & temporal boiling |
| `02_fast_camera_disocclusion` | `path` | 1024 | 1554.7 | 500.9s | Rapid lateral strafe, heavy disocclusions, ghosting |
| `03_moving_light_shadows` | `path` | 1024 | 1297.8 | 399.9s | Static camera/geo + moving light (`MV=0` shadow lag vs flicker) |
| `04_glossy_specular_reflections` | `path` | 1024 | 1433.2 | 516.6s | Glossy floor + roughness sweep + moving emitters (parallax) |
| `05_moving_objects_contact` | `path` | 1024 | 1450.5 | 468.7s | Rigid object motion vectors + moving contact shadows (`MV=0` floor) |
| `06_high_freq_textures_thin_geo` | `path` | 1024 | 1474.9 | 265.3s | High-freq checkerboards + 2.5 cm thin slats (albedo/aliasing) |
| `07_glass_caustics_fireflies` | `path` | 2048 | 1542.8 | 1387.9s | Dielectric glass + intense small emitter (HDR fireflies & caustics) |
| `08_complex_real_scene` | `path` | 2048 | 848.4 | 1049.9s | Official Mitsuba 3 `veach-ajar` interior walkthrough |
| `09_subsurface_scattering` | `volpath` | 768 | 1477.6 | 4729.3s | Stanford Dragon + wax/jade SSS (`homogeneous` + `roughdielectric`) |
| `10_hair_strands_anisotropic` | `path` | 768 | 1481.1 | 2340.6s | Official Mitsuba 3 `straight-hair` (`bsplinecurve` + `hair` BSDF) |
| `11_translucent_frosted_layered` | `volpath` | 768 | 1439.1 | 1206.4s | Frosted `roughdielectric` & `principled` panes over moving objects |
| `12_volumetric_fog_godrays` | `volpath` | 768 | 1451.0 | 3903.6s | Participating fog medium + slatted window sweeping god-rays |
| `13_moving_hair_strands` | `path` | 768 | 1492.2 | 4041.3s | Non-rigid wind-swaying `bsplinecurve` hair + analytical non-rigid MVs |
| `14_realistic_face_sss` | `volpath` | 1024 | 1477.0 | 4602.6s | Realistic Lee Perry-Smith head scan: pore normal map + dermal SSS |

The 28 comparison videos cover all 14 test scenes at 1 and 4 spp. Each has 120 synchronized frames at 24 fps and shares one reference-derived exposure across the eight panels. The H.264 encodes use CRF 13, matching the six-way previews. Each 2048 × 1084 frame holds eight native 512 × 512 images and two 30-pixel label bars. A player that fits the full grid to a smaller window scales it during playback. [Watch the comparisons](../results/videos/)

| Row | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|---|
| Top | Noisy input | Spatial à-trous | A-SVGF | OIDN-High |
| Bottom | NPPD-Small (1 spp) or NPPD-Large (4 spp) | OptiX-Temporal | Fine-tuned temporal denoiser | High-spp reference |

The NPPD panel uses the authors' pretrained weights. At 4 spp the benchmark passes four separate radiance samples and repeats each pixel's albedo, normal and depth across them, since the archive stores one geometry guide per pixel. The published encoder takes per-sample radiance and geometry before averaging the features. At 1 spp the distinction between one radiance sample and its mean disappears. The numerical table reports both NPPD variants at both budgets. At 4 spp Small has a slightly better mean HDR-FLIP than the Large variant shown in the videos. [NPPD paper, §5.1](https://balint.io/nppd/nppd_paper.pdf#page=5) · [Benchmark wrapper](../src/baselines/nppd_wrapper.py)

The second and third panels are hand-coded. The spatial filter adapts edge-avoiding à-trous filtering to the archived color, albedo, normal and depth passes. It demodulates by guarded albedo, estimates illumination variance in a 5 × 5 neighborhood and filters at pixel spacings of 1, 2, 4 and 8. Normal and depth differences limit mixing across surfaces. It starts fresh each frame. The project's A-SVGF adaptation compares 9 × 9 smoothed current and reprojected luminance to estimate a temporal gradient. The published method estimates its gradient by resampling shading in the renderer. [Edge-Avoiding À-Trous Wavelet Transform](https://diglib.eg.org/server/api/core/bitstreams/577ad3dc-c7f5-467b-8dce-30e7b5a1f645/content) · [Adaptive Temporal Filtering](https://momentsingraphics.de/Media/HPG2018/Schied2018-AdaptiveTemporalFiltering.pdf)

We chose one spatial configuration for both sample budgets by mean HDR-FLIP. From each of the 11 training-scene families, we used the lower-numbered held-out seed for selection and the other for confirmation. Both sets use frames 2 and 6 (zero-based) of fixed 128 × 128 crops, with equal weight per scene and SPP. The sweep compared 12 wavelet settings and two bandwidths for log-HDR non-local means. Four passes with luminance bandwidth 24 scored lowest on selection (0.21182). The table shows confirmation scores. The 14 test scenes were reserved for the videos. [Reproduce the sweep](../scripts/compare_spatial_filters.py) · [Non-local means](https://www.ipol.im/pub/art/2011/bcm_nlm/)

| Confirmation HDR-FLIP (lower is better) | 1 spp | 4 spp | Mean |
|---|---:|---:|---:|
| Noisy input | 0.54667 | 0.35537 | 0.45102 |
| Non-local means, selected bandwidth | 0.44372 | 0.27921 | 0.36147 |
| Spatial à-trous, selected setting | 0.25027 | 0.21845 | 0.23436 |


### 3.2 Zero-Overlap 11-Archetype RTX 3090 Training Generator (`train_generator.py`)
- **Strict Zero Test-Mesh Overlap:** Training uses **5 distinct normalized open-source sculpts** (`stanford-bunny.obj`, `armadillo.obj`, `spot.obj`, `max-planck.obj`, `nefertiti.obj`), **4 held-out Mitsuba 3 production scenes** (`car2`, `coffee`, `spaceship`, `volumetric-caustic`), and **6 CC0 Poly Haven 1k EXR HDRIs** (`forest_slope`, `kiara_1_dawn`, `kloofendal_48d_partly_cloudy_puresky`, `modern_buildings_2`, `studio_small_08`, `venice_sunset`). All benchmark assets (`veach-ajar`, Stanford Dragon, `straight-hair`, `lpshead.obj`) are strictly held out (`grep` verified zero overlap).
- **11 Archetypes (`TRAIN_ARCHETYPES`):**
  1. `pbr_textured` (8 procedural bitmaps + `principled` BSDF + optional foreground disocclusion pillars/thin slats)
  2. `baffled_gi` (recessed ceiling baffle forcing multi-bounce indirect GI)
  3. `volumetric_sss` (`volpath` + `homogeneous` SSS on spheres/cubes + `stanford-bunny`/`armadillo`/`spot`)
  4. `frosted_translucency` (`roughdielectric` & `principled` `spec_trans` panes over moving objects/lights)
  5. `hair_strands` (procedural 420-strand curved `.m3hair` tufts — 65% with aperiodic non-rigid wind-swaying `control_points` & `custom_prev_pos_fn`)
  6. `volumetric_fog` (`volpath` + sensor-attached `homogeneous` fog + slatted god-rays)
  7. `caustics_fireflies` (dielectric glass with varied `int_ior` + intense small emitters)
  8. `glossy_parallax` (`roughconductor` floors/spheres + moving emissive panels + exact `rough_ov["floor"]`)
  9. `facial_sss_portrait` (`max-planck`/`nefertiti` bust on pedestal + dermal `blendbsdf` + `homogeneous` SSS + side-angled studio key/fill + rim backlight)
  10. `real_production_scenes` (non-looped randomized camera flythroughs on `car2`, `coffee`, `spaceship`, `volumetric-caustic` with `rfilter=box` & `multijitter`)
  11. `hdri_outdoor_clutter` (open-world Poly Haven EXR envmaps + colonnade pillars/beam + hero sculpt + foreground thin slats/occluders)
- **Noisy Inputs + Constant QMC Reference (`multijitter`):** Stores **`samples_8spp`** (`8` independent `1-spp` buffers -> combinatorial random per-frame subsetting in `SequenceDenoisingDataset` for `1/2/3/4/6/8 spp`) + **`color_4spp_qmc`** (`1` native `2×2` stratified `multijitter` 4-spp pass mixed 50/50 at `spp=4`), paired with a **constant `1024 spp`** `multijitter` chunked reference matching KPCN/Vogels et al.
- **Variable Camera Speeds, Acceleration & Zero-Motion Holds (`src/rendering/train_generator.py`):** Moving-camera clips sample **4 speed tiers** (`slow`, `medium`, `fast`, `whip_fast`, spanning `~10×` mean step amplitude `0.0188` -> `0.1823`) and **8 monotonic motion curves** (`linear`, `ease_in_out`, `ease_in`, `ease_out`, `burst_brake`, plus exact zero-velocity dwell segments `hold_then_move`, `move_then_hold`, `move_pause_move` verified with `6–12` exact still frames per hold clip alongside ~18% fully `static` camera scenes), plus independent time-warp curves for moving lights and objects.
- **RTX 3090 4-Shard Scaling (`scripts/rtx3090_generate_train.sh`):** Defaults to `NUM_SHARDS=4` with isolated `DRJIT_CACHE_DIR` / `OPTIX_CACHE_PATH`, calibrated from verified initial outputs (`train_v2_000`, `001`, `003`, `004`: `302.1–320.1 MB/seq`, `310.1 MB/seq` mean; `0` NaNs/Infs; validated in `SequenceDenoisingDataset` with `samples_8spp` random subsetting + `3/6` `color_4spp_qmc` draws at `spp=4`) to **`286` sequences (`26 × 11` archetypes = `9,152` frames, projected `~88–91 GB`)** so the entire dataset stays **100% RAM-resident inside `128 GB` DDR4** (~37–40 GB headroom for OS + PyTorch DataLoader workers) and within server disk capacity.

---

## 4. Quantitative 8-Baseline Benchmark Results (14 Scenarios × 120 Frames @ 24 fps)

### 4.1 Aggregate Mean Across All 14 Scenarios @ 1 spp *(on RTX 3090)*

| Method | Runtime (ms/f) | HDR-FLIP ↓ | LDR-FLIP ↓ | RelMSE ↓ | PSNR ↑ | SSIM ↑ | FovVideoVDP ↑ | tWarp_gt ↓ | tGrad ↓ | tFlicker ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Noisy` | — | 0.5114 | 0.4148 | 28.5158 | 10.12 | 0.0751 | 3.315 | 0.2315 | 0.2555 | 0.4594 |
| `NPPD-Large` *(8spp ckpt)* | 493.5 | 0.3440 | 0.2999 | 4.3377 | 16.70 | 0.3230 | 4.150 | 0.1214 | 0.1367 | 0.2401 |
| `A-SVGF` | 80.9 | 0.2001 | 0.1678 | 6.4157 | 25.23 | 0.6868 | 6.276 | 0.0310 | 0.0380 | 0.0664 |
| `SVGF` | 82.8 | 0.1726 | 0.1442 | 9.2020 | 25.12 | 0.6999 | 6.287 | 0.0256 | 0.0325 | 0.0563 |
| `OIDN-2.5-Fast` *(C-API)* | **6.9** | 0.1669 | 0.1344 | 0.0615 | 28.44 | 0.7359 | 6.514 | 0.0309 | 0.0348 | 0.0603 |
| `OIDN-2.5-High` *(C-API)* | 10.9 | 0.1509 | 0.1221 | 0.0545 | 28.70 | 0.7404 | 6.701 | 0.0292 | 0.0332 | 0.0576 |
| `T-OIDN` | 202.7 | 0.1416 | 0.1139 | 0.1085 | 29.25 | 0.7472 | 6.983 | 0.0231 | 0.0282 | 0.0482 |
| **`OptiX-Temporal`** | 13.1 | 0.1275 | 0.1072 | 0.0540 | 29.96 | **0.7750** | **7.479** | **0.0202** | **0.0241** | **0.0411** |
| **`NPPD-Small`** | 68.7 | **0.1103** | **0.0920** | **0.0324** | **30.69** | 0.7741 | 7.347 | 0.0206 | 0.0245 | 0.0416 |

### 4.2 Aggregate Mean Across All 14 Scenarios @ 4 spp *(on RTX 3090)*

| Method | Runtime (ms/f) | HDR-FLIP ↓ | LDR-FLIP ↓ | RelMSE ↓ | PSNR ↑ | SSIM ↑ | FovVideoVDP ↑ | tWarp_gt ↓ | tGrad ↓ | tFlicker ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Noisy` | — | 0.3405 | 0.2748 | 10.9659 | 15.06 | 0.1543 | 4.794 | 0.1657 | 0.1868 | 0.3315 |
| `SVGF` | 75.7 | 0.1540 | 0.1332 | 8.5334 | 25.82 | 0.7088 | 6.561 | 0.0250 | 0.0311 | 0.0538 |
| `A-SVGF` | 84.3 | 0.1501 | 0.1298 | 5.3103 | 26.99 | 0.7112 | 6.767 | 0.0270 | 0.0332 | 0.0577 |
| `OIDN-2.5-Fast` *(C-API)* | **5.6** | 0.1261 | 0.1028 | 0.0434 | 30.09 | 0.7529 | 7.174 | 0.0262 | 0.0301 | 0.0522 |
| `OIDN-2.5-High` *(C-API)* | 7.6 | 0.1181 | 0.0945 | 0.0420 | 30.22 | 0.7550 | 7.331 | 0.0251 | 0.0292 | 0.0508 |
| `T-OIDN` | 148.3 | 0.1113 | 0.0888 | 0.1065 | 30.48 | 0.7598 | 7.620 | 0.0209 | 0.0259 | 0.0444 |
| **`OptiX-Temporal`** | 9.4 | 0.1035 | 0.0868 | 0.0315 | 31.56 | **0.7878** | **7.966** | **0.0195** | **0.0231** | **0.0396** |
| **`NPPD-Small`** | 56.6 | **0.0908** | **0.0752** | **0.0217** | **31.95** | 0.7839 | 7.920 | 0.0198 | 0.0236 | 0.0404 |
| `NPPD-Large` | 295.5 | 0.0930 | 0.0763 | 0.0233 | 31.53 | 0.7753 | 7.912 | 0.0205 | 0.0246 | 0.0423 |

### 4.3 Hard Optical & New Dynamic Scenarios (`09`–`14`) `HDR-FLIP ↓` / `FovVideoVDP ↑` @ 4 spp

| Scenario | OIDN-2.5-High | SVGF | A-SVGF | T-OIDN | OptiX-Temporal | NPPD-Small | NPPD-Large |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `09_subsurface_scattering` | 0.125 / 7.06 | 0.190 / 5.97 | 0.148 / 6.47 | 0.119 / 7.31 | 0.114 / **7.66** | **0.104** / 7.49 | 0.107 / 7.40 |
| `10_hair_strands_anisotropic` | 0.236 / 5.17 | 0.244 / 3.96 | 0.238 / 4.05 | 0.223 / 5.39 | **0.122** / 6.61 | 0.126 / **6.66** | 0.142 / 6.36 |
| `11_translucent_frosted_layered` | 0.080 / 7.97 | 0.171 / 6.78 | 0.135 / 7.45 | 0.076 / 8.26 | 0.106 / 8.10 | 0.071 / 8.46 | **0.069 / 8.51** |
| `12_volumetric_fog_godrays` | 0.136 / 5.75 | 0.149 / 5.68 | 0.166 / 5.82 | 0.130 / 5.83 | 0.181 / 5.94 | 0.126 / 5.99 | **0.124 / 6.04** |
| `13_moving_hair_strands` | 0.246 / 5.19 | 0.254 / 3.94 | 0.246 / 4.08 | 0.232 / 5.40 | **0.125** / 6.60 | 0.129 / **6.68** | 0.146 / 6.39 |
| `14_realistic_face_sss` | 0.112 / 7.73 | 0.105 / 7.96 | 0.113 / 7.70 | 0.104 / 8.23 | 0.098 / **8.37** | **0.095** / 8.31 | 0.096 / 8.18 |

---

## 5. Key Empirical Failure Modes Across All 14 Scenarios

1. **`OptiX-Temporal` vs. `NPPD-Small` Pareto Tension:** `OptiX-Temporal` runs at **`9.4 ms/f`** (6× faster than `NPPD-Small`, 31× faster than `NPPD-Large`) and ranks **#1 on `FovVideoVDP`, `SSIM`, and all 3 temporal stability metrics (`tWarp_gt`, `tGrad`, `tFlicker`)** at both `1 spp` (`7.479 JOD`) and `4 spp` (`7.966 JOD`), yet loses to `NPPD-Small` on spatial `HDR-FLIP` (`0.1275` vs `0.1103` @ 1 spp; `0.1035` vs `0.0908` @ 4 spp) due to slight over-smoothing on GI (`01`), frosted glass (`11`), fog (`12`), and hair strands (`10`, `13`).
2. **Volumetric Fog & God-Rays (`12`):** Every baseline caps around **5.68–6.04 JOD** because mid-air scattering decouples from background surface G-buffers (`OptiX-Temporal` `0.181` FLIP lags behind even `OIDN-High` `0.136`).
3. **Static & Wind-Swaying Hair (`10`, `13`):** `OIDN-High` (`0.236 / 0.246`), `SVGF` (`0.244 / 0.254`), `A-SVGF`, and `T-OIDN` leave severe grain & boiling across thin strands (`3.94–5.40 JOD`); `OptiX-Temporal` & `NPPD-Small` jump to `6.60–6.68 JOD` (`0.122–0.129` FLIP), with `OptiX-Temporal` smearing fine strand crispness and `NPPD-Small` retaining better texture.
4. **Subsurface Scattering (`09` & `14` LPS Head):** `SVGF` & `A-SVGF` create bright error halos on `09` jade/rose spheres (`5.97 / 6.47 JOD`) due to normal/depth edge-stopping and zero-diffuse demodulation; on realistic human face skin (`14`), fine facial stubble/chin and warm backlit ear SSS remain the dominant residual HDR-FLIP error region (`NPPD-Small` leads spatial FLIP at `0.095`, `OptiX-Temporal` leads `FovVideoVDP` at `8.37 JOD`).
5. **Glossy Parallax & Frosted Translucency (`04`, `11`, `08`):** `SVGF` & `A-SVGF` suffer severe smear errors (`0.207 / 0.152` on `04`, `0.171 / 0.135` on `11`, `0.374 / 0.449` on `08` `veach-ajar`) and multi-order RelMSE spikes because surface MVs disagree with reflected/transmitted motion.
6. **1-spp Generalization Gap (`NPPD-Large`).** At `1 spp`, the Large checkpoint trained at `8 spp` reached `0.3440 HDR-FLIP` and `4.150 JOD`. The Small variant performed better overall, with scores of `6.0–6.7 JOD` on scenes `08`, `12`, `10`, and `13`. At this sample budget the benchmark feeds the noisy pixel directly into NPPD's sample encoder.
