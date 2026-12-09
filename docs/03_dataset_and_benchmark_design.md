# Stage 3: Dataset Design, Verification & 14-Scenario Benchmark Results

This document details the Mitsuba 3 rendering pipeline, **why Mitsuba 3 was chosen over Blender (and how Stage 4 ensures smooth Blender Cycles transfer)**, the **14-scenario 120-frame (5s @ 24 fps) stress-test benchmark suite** (including non-rigid wind-swaying hair strands and the realistic Lee Perry-Smith human head SSS portrait), the upgraded **9-archetype RTX 3090 training generator**, RTX 3090 performance engineering findings, and quantitative + visual findings across all **8 baselines** (`Noisy`, `OIDN-2.5-Fast`, `OIDN-2.5-High`, `SVGF`, `A-SVGF`, `T-OIDN`, `OptiX-Temporal`, `NPPD-Small`, `NPPD-Large`) at **1 spp** and **4 spp**.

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
3. **Flexible Unaveraged & Chunked Reference Splitting:** Cleanly extracts 4 independent 1-spp renders (`samples_4spp`, required by `NPPD`) + `color_8spp` + `768–2048 spp` references in one pass.
4. **Cross-Platform Execution:** Identical codebase runs on RTX 3090 `cuda_ad_rgb` and Apple Silicon `metal_ad_rgb`.

### Stage 4 Design Characteristics for Smooth Blender Cycles Transfer
To ensure the Stage 4 neural denoiser generalizes cleanly when dropped into **Blender Cycles**:
- **Require only averaged HDR radiance (`Combined` pass)** at inference (unlike `NPPD`, which requires unaveraged 1-spp sample streams).
- **Use scale-invariant per-frame HDR log-luminance normalization** so arbitrary Cycles lighting intensities/HDRIs stay in-distribution.
- **Map Cycles passes cleanly via a lightweight adapter** (`Combined`, `Denoising Albedo`, `Denoising Normal`, `Depth`, `Vector` with `dy` sign flip for OpenGL bottom-up $Y$, plus `Roughness` AOV).
- **Pure standard PyTorch / ONNX ops** for native execution inside a Blender Python Compositor add-on across CUDA/MPS/CPU, plus optional fine-tuning on HDRI + real Cycles demo scenes in Stage 4.

---

## 2. RTX 3090 + 36-Thread Xeon Performance Engineering Findings

1. **CUDA Driver Spin-Wait vs. GPU Saturation:** Live telemetry showed single-worker Mitsuba `cuda_ad_rgb` already drove the RTX 3090 to **94% GPU (`246.6 W`, `630 MiB` VRAM)** while showing high single-core CPU usage from CUDA driver spin-waiting + single-threaded `np.savez_compressed()` (~**70s** stall per `1.5 GB` 120-frame scene!).
2. **Built-In Async Compression & Dual-Shard GPU Workers:** Moving `np.savez_compressed()` (atomic `.tmp.npz` rename) to a GIL-free `ThreadPoolExecutor(max_workers=4)` + adding `--shard-id` / `--num-shards` across 2 concurrent GPU workers pushed RTX 3090 utilization to **100% (`2.2–2.6 GB / 24 GB` VRAM, `249.3 W`)** with zero inter-scene stalls.
3. **Native OIDN C-API (`38×` Speedup):** Replacing per-frame `oidnDenoise` CLI + `.pfm` disk I/O with a persistent `ctypes` binding to `~/.local/oidn/lib/libOpenImageDenoise.so` (`OIDN_DEVICE_TYPE_DEFAULT`) cut OIDN latency from **`283.8 ms/f`** down to **`7.38 ms/f`** (`4.93 ms/f` Fast) with **`0.000000e+00`** bit difference on frame 0.
4. **OptiX-Temporal Ablation:** Verified `OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` requires **forward flow (`-mv`)** (`0.0618 / 9.253` vs `0.0889 / 8.544` for wrong-sign `+mv` on `02_fast_camera_disocclusion`) and GPU-accelerated camera-space normals (**`9.8 ms/f` mean @ 4 spp**).
5. **Multi-Core Evaluation & Visualization (`27×` Video Speedup):** Running `pyfvvdp` on CUDA @ 24 fps (`5.09s` for 120 frames) + sharding `run_benchmarks.py` across 4 parallel Xeon processes + preloading `.npz` arrays once before piping raw `rgb24` frames via `ProcessPoolExecutor` to `ffmpeg` cut remaining 4 MP4 encoding time from ~13 minutes to **29 seconds**.
6. **PyTorch Training Throughput on RTX 3090:** `TF32` GEMM = **`57.22 TFLOPS`** (`FP16` = **`124.62 TFLOPS`**, `BF16` = **`124.46 TFLOPS`**, `Conv2d` = **`0.72 ms`**), and `DataLoader(num_workers=8)` iterates all 40 local sequences in `3.15s`.

---

## 3. Benchmark & Training Datasets

### 3.1 Fourteen Stress-Test Benchmark Scenarios (`data/test/*.npz`, 120 Frames @ `512×512`)
Each sequence contains **120 frames (5s @ 24 fps) @ `512×512`** with smooth multi-cycle `_wave` trajectories (`20 GB` total compressed `.npz`).

| Scenario | Integrator | Ref SPP | Size (MB) | Render Time | Primary Stress Target |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `01_indirect_gi_interior` | `path` | 2048 | 1502.2 | 250.2s | Multi-bounce indirect GI blotchiness & temporal boiling |
| `02_fast_camera_disocclusion` | `path` | 1024 | 1535.5 | 270.1s | Rapid lateral strafe, heavy disocclusions, ghosting |
| `03_moving_light_shadows` | `path` | 1024 | 1297.8 | 258.0s | Static camera/geo + moving light (`MV=0` shadow lag vs flicker) |
| `04_glossy_specular_reflections` | `path` | 1024 | 1426.3 | 297.7s | Glossy floor + roughness sweep + moving emitters (parallax) |
| `05_moving_objects_contact` | `path` | 1024 | 1430.8 | 289.4s | Rigid object motion vectors + moving contact shadows (`MV=0` floor) |
| `06_high_freq_textures_thin_geo` | `path` | 1024 | 1469.9 | 250.5s | High-freq checkerboards + 2.5 cm thin slats (albedo/aliasing) |
| `07_glass_caustics_fireflies` | `path` | 2048 | 1511.7 | 731.4s | Dielectric glass + intense small emitter (HDR fireflies & caustics) |
| `08_complex_real_scene` | `path` | 2048 | 851.4 | 659.2s | Official Mitsuba 3 `veach-ajar` interior walkthrough |
| `09_subsurface_scattering` | `volpath` | 768 | 1471.5 | 2447.3s | Stanford Dragon + wax/jade SSS (`homogeneous` + `roughdielectric`) |
| `10_hair_strands_anisotropic` | `path` | 768 | 1466.9 | 1404.5s | Official Mitsuba 3 `straight-hair` (`bsplinecurve` + `hair` BSDF) |
| `11_translucent_frosted_layered` | `volpath` | 768 | 1429.6 | 639.1s | Frosted `roughdielectric` & `principled` panes over moving objects |
| `12_volumetric_fog_godrays` | `volpath` | 768 | 1330.9 | 1916.8s | Participating fog medium + slatted window sweeping god-rays |
| `13_moving_hair_strands` | `path` | 768 | 1465.0 | 2045.8s | Non-rigid wind-swaying `bsplinecurve` hair + analytical non-rigid MVs |
| `14_realistic_face_sss` | `volpath` | 1024 | 1476.1 | 1767.9s | Realistic Lee Perry-Smith head scan: pore normal map + dermal SSS |

### 3.2 Upgraded 9-Archetype RTX 3090 Training Generator (`train_generator.py`)
- **Starter Split (`data/train/*.npz`, 40 seqs, `1.7 GB`):** `32` `train_000–031` + `8` `train_v2_000–007` (16 frames @ `256×256`, `ref=256`).
- **9 Optical Archetypes (`TRAIN_ARCHETYPES`):**
  1. `pbr_textured` (8 procedural bitmaps in `assets/textures/` + `principled` BSDF)
  2. `baffled_gi` (recessed ceiling baffle forcing multi-bounce indirect GI)
  3. `volumetric_sss` (`volpath` + `homogeneous` SSS on spheres/cubes/Stanford Dragon)
  4. `frosted_translucency` (`roughdielectric` & `principled` `spec_trans` panes over moving objects/lights)
  5. `hair_strands` (procedural 420-strand curved `.m3hair` tufts — 65% with non-rigid wind-swaying `control_points` & `custom_prev_pos_fn`)
  6. `volumetric_fog` (`volpath` + sensor-attached `homogeneous` fog + slatted god-rays)
  7. `caustics_fireflies` (dielectric glass + intense small emitters)
  8. `glossy_parallax` (`roughconductor` floors/spheres + moving emissive panels)
  9. `facial_sss_portrait` (Lee Perry-Smith `lpshead.obj` + pore normal map + randomized dermal `homogeneous` SSS + sweeping rim backlight)
- **Train/Test Separation:** `veach-ajar` (`08`) and `straight-hair` (`10`) are strictly held out from training generation; `facial_sss_portrait` and `volumetric_sss` currently reuse `lpshead.obj` and Stanford Dragon under randomized transforms, SSS parameters, lighting, and camera trajectories (swap in separate meshes before the full 300-sequence Stage 4 render if strict zero-mesh-overlap is desired).
- **RTX 3090 Dual-Shard Scaling (`scripts/rtx3090_generate_train.sh`):** Configured for **300 × 32-frame sequences @ `384×384`, `ref=384` spp** (`--include-8spp`, 2 GPU workers + 4-thread async `.npz` compression).
- **Starter 18-Sequence Verification Batch (`data/train_rtx3090/*.npz`, Verified):**
  - Rendered **18 sequences** (`train_v2_000`–`train_v2_017`, exact **2 per archetype** across all 9 archetypes), occupying **`3.8 GB`** (`3860.8 MB`, mean `214.5 MB/seq`, range `142.2–232.9 MB`).
  - Verified shape-exact `(32, 384, 384, 3)` `reference` and `(32, 4, 384, 384, 3)` `samples_4spp`, **zero NaNs/Infs**, and end-to-end loading via `SequenceDenoisingDataset('data/train_rtx3090', clip_len=8, crop_size=256, spp=(1, 2, 4, 8), augment=True)` (`len == 18`).
  - RTX 3090 render times (`32` frames @ `384×384`, `ref=384` spp): `19.4–37.6s` (`glossy_parallax`, `pbr_textured`, `baffled_gi`, `caustics_fireflies`), `40.7–66.7s` (`hair_strands`, `frosted_translucency`), and `121.6–197.5s` (`facial_sss_portrait`, `volumetric_fog`, `volumetric_sss`).
  - **Concurrent Cache Note:** Running 2 Mitsuba `cuda_ad_rgb` processes sharing the default Dr.Jit/OptiX cache triggered a transient `CUDA_ERROR_ILLEGAL_ADDRESS` on `train_v2_013` (`hair_strands`), which rendered cleanly in `40.7s` when run solo. Before launching the full 300-sequence Stage 4 batch, isolate per-shard `DRJIT_CACHE_DIR` / `OPTIX_CACHE_PATH` (or run hair shards solo).

---

## 4. Quantitative 8-Baseline Benchmark Results (14 Scenarios × 120 Frames @ 24 fps)

### 4.1 Aggregate Mean Across All 14 Scenarios @ 1 spp *(on RTX 3090)*

| Method | Runtime (ms/f) | HDR-FLIP ↓ | LDR-FLIP ↓ | RelMSE ↓ | PSNR ↑ | SSIM ↑ | FovVideoVDP ↑ | tWarp_gt ↓ | tGrad ↓ | tFlicker ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Noisy` | — | 0.5050 | 0.4110 | 26.3319 | 10.19 | 0.0795 | 3.473 | 0.2327 | 0.2563 | 0.4606 |
| `NPPD-Large` *(8spp ckpt)* | 454.9 | 0.3383 | 0.2957 | 4.0828 | 16.80 | 0.3307 | 4.308 | 0.1215 | 0.1383 | 0.2438 |
| `A-SVGF` | 85.1 | 0.2007 | 0.1693 | 6.0499 | 25.37 | 0.6945 | 6.372 | 0.0308 | 0.0387 | 0.0673 |
| `SVGF` | 83.5 | 0.1793 | 0.1507 | 8.9456 | 25.17 | 0.7066 | 6.283 | 0.0259 | 0.0347 | 0.0596 |
| `OIDN-2.5-Fast` *(C-API)* | **7.6** | 0.1634 | 0.1328 | 0.0595 | 28.52 | 0.7442 | 6.647 | 0.0303 | 0.0344 | 0.0597 |
| `OIDN-2.5-High` *(C-API)* | 11.1 | 0.1482 | 0.1208 | 0.0526 | 28.78 | 0.7490 | 6.824 | 0.0285 | 0.0327 | 0.0568 |
| `T-OIDN` | 207.3 | 0.1393 | 0.1130 | 0.1299 | 29.31 | 0.7556 | 7.090 | 0.0228 | 0.0282 | 0.0485 |
| **`OptiX-Temporal`** | 12.7 | 0.1271 | 0.1075 | 0.0552 | 29.99 | **0.7824** | **7.467** | 0.0208 | 0.0250 | 0.0425 |
| **`NPPD-Small`** | 65.9 | **0.1099** | **0.0919** | **0.0322** | **30.70** | 0.7806 | 7.409 | **0.0206** | **0.0248** | **0.0424** |

### 4.2 Aggregate Mean Across All 14 Scenarios @ 4 spp *(on RTX 3090)*

| Method | Runtime (ms/f) | HDR-FLIP ↓ | LDR-FLIP ↓ | RelMSE ↓ | PSNR ↑ | SSIM ↑ | FovVideoVDP ↑ | tWarp_gt ↓ | tGrad ↓ | tFlicker ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Noisy` | — | 0.3340 | 0.2703 | 6.5609 | 15.19 | 0.1602 | 4.972 | 0.1656 | 0.1861 | 0.3300 |
| `SVGF` | 85.8 | 0.1581 | 0.1373 | 8.0704 | 25.98 | 0.7164 | 6.577 | 0.0251 | 0.0331 | 0.0569 |
| `A-SVGF` | 83.9 | 0.1509 | 0.1314 | 2.9697 | 27.17 | 0.7196 | 6.838 | 0.0268 | 0.0340 | 0.0590 |
| `OIDN-2.5-Fast` *(C-API)* | **7.4** | 0.1239 | 0.1014 | 0.0418 | 30.17 | 0.7606 | 7.288 | 0.0256 | 0.0297 | 0.0515 |
| `OIDN-2.5-High` *(C-API)* | 9.2 | 0.1162 | 0.0937 | 0.0399 | 30.30 | 0.7633 | 7.439 | 0.0245 | 0.0287 | 0.0499 |
| `T-OIDN` | 130.3 | 0.1101 | 0.0885 | 0.1263 | 30.57 | 0.7679 | 7.700 | 0.0206 | 0.0258 | 0.0445 |
| **`OptiX-Temporal`** | 9.8 | 0.1030 | 0.0869 | 0.0311 | 31.59 | **0.7949** | 7.973 | **0.0197** | **0.0234** | **0.0402** |
| **`NPPD-Small`** | 61.1 | **0.0904** | **0.0751** | **0.0210** | **32.00** | 0.7902 | **7.976** | **0.0197** | 0.0237 | 0.0408 |
| `NPPD-Large` | 278.8 | 0.0929 | 0.0765 | 0.0225 | 31.54 | 0.7814 | 7.957 | 0.0204 | 0.0247 | 0.0426 |

### 4.3 Hard Optical & New Dynamic Scenarios (`09`–`14`) `HDR-FLIP ↓` / `FovVideoVDP ↑` @ 4 spp

| Scenario | OIDN-2.5-High | SVGF | A-SVGF | T-OIDN | OptiX-Temporal | NPPD-Small | NPPD-Large |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `09_subsurface_scattering` | 0.122 / 7.23 | 0.204 / 5.79 | 0.151 / 6.46 | 0.118 / 7.33 | 0.115 / **7.59** | **0.103** / 7.58 | 0.106 / 7.48 |
| `10_hair_strands_anisotropic` | 0.230 / 5.31 | 0.241 / 4.13 | 0.233 / 4.24 | 0.217 / 5.45 | **0.123** / 6.68 | 0.124 / **6.78** | 0.138 / 6.51 |
| `11_translucent_frosted_layered` | 0.079 / 8.09 | 0.195 / 6.32 | 0.151 / 7.21 | 0.077 / 8.21 | 0.111 / 7.85 | 0.075 / 8.31 | **0.073 / 8.39** |
| `12_volumetric_fog_godrays` | 0.137 / 5.77 | 0.167 / 5.42 | 0.174 / 5.78 | 0.132 / 5.83 | 0.165 / 5.99 | 0.131 / 5.97 | **0.126 / 6.03** |
| `13_moving_hair_strands` | 0.236 / 5.43 | 0.253 / 4.28 | 0.242 / 4.34 | 0.225 / 5.54 | 0.127 / 6.83 | **0.126 / 6.91** | 0.141 / 6.63 |
| `14_realistic_face_sss` | 0.107 / 8.05 | 0.092 / 8.20 | 0.091 / 8.16 | 0.100 / 8.52 | 0.099 / 8.55 | **0.082 / 8.62** | 0.086 / 8.44 |

---

## 5. Key Empirical Failure Modes Across All 14 Scenarios

1. **`OptiX-Temporal` vs. `NPPD-Small` Pareto Tension:** `OptiX-Temporal` runs at **`9.8 ms/f`** (6× faster than `NPPD-Small`, 28× faster than `NPPD-Large`), ranks **#1 at `1 spp` on `FovVideoVDP` (`7.467`)** and **#1 at `4 spp` on `tFlicker` (`0.0402`)**, yet loses to `NPPD-Small` on spatial `HDR-FLIP` (`0.1271` vs `0.1099` @ 1 spp; `0.1030` vs `0.0904` @ 4 spp) due to slight over-smoothing on GI (`01`), frosted glass (`11`), fog (`12`), and hair strands (`10`, `13`).
2. **Volumetric Fog & God-Rays (`12`):** Every baseline caps around **5.42–6.03 JOD** because mid-air scattering decouples from background surface G-buffers (`OptiX-Temporal` `0.165` FLIP lags behind even `OIDN-High` `0.137`).
3. **Static & Wind-Swaying Hair (`10`, `13`):** `OIDN-High` (`0.230 / 0.236`), `SVGF` (`0.241 / 0.253`), `A-SVGF`, and `T-OIDN` leave severe grain & boiling across thin strands (`4.13–5.54 JOD`); `OptiX-Temporal` & `NPPD-Small` jump to `6.68–6.91 JOD` (`0.123–0.126` FLIP), with `OptiX-Temporal` smearing fine strand crispness and `NPPD-Small` retaining better texture.
4. **Subsurface Scattering (`09` & `14` LPS Head):** `SVGF` & `A-SVGF` create bright error halos on `09` jade/rose spheres (`5.79 / 6.46 JOD`) due to normal/depth edge-stopping and zero-diffuse demodulation; on realistic human face skin (`14`), fine facial stubble/chin and warm backlit ear SSS remain the dominant residual HDR-FLIP error region (`NPPD-Small` leads at `0.082 / 8.62`).
5. **Glossy Parallax & Frosted Translucency (`04`, `11`):** `SVGF` & `A-SVGF` suffer severe smear errors (`0.236 / 0.173` on `04`, `0.195 / 0.151` on `11`) and multi-order RelMSE spikes across `08` (`veach-ajar`) + `04` because surface MVs disagree with reflected/transmitted motion.
6. **1-spp Generalization Gap (`NPPD-Large`):** `NPPD-Large` (`8 spp` ckpt) collapses out-of-distribution at `1 spp` (`0.3383 HDR-FLIP, 4.308 JOD`), whereas even `NPPD-Small` still leaves clear room on `08`, `12`, `10`, and `13` (`6.0–6.9 JOD`) — and requires raw 1-spp per-sample rays that standard Cycles animations do not emit.
