# Architecture & LLM Handoff Guide (Stages 1–5)

This document is a **complete, self-contained technical specification** written so any engineer or LLM session can immediately understand the problem setup, exact coordinate/buffer conventions, data schemas, metric contracts, baseline interfaces, and Stage 4–5 roadmap (including RTX 3090 scaling).

---

## 1. Core Objective & Project Scope

- **Task:** Temporally stable neural denoising for **Monte Carlo ray-traced HDR image sequences** (1–8 spp), NOT camera sensor noise.
- **Note on Source Slide:** The original slide ("6. Temporally stable neural denoiser") accidentally pasted bullets from Project 7 ("Multi-resolution hash-grid for neural materials"). Ignore the hash-grid material bullets; only temporal MC denoising applies.
- **Target Goal:** Beat current SOTA (`NPPD-Small`, `NPPD-Large`, `NVIDIA OptiX-Temporal`, `T-OIDN`, `Intel OIDN 2.5.1`, `A-SVGF`, `SVGF`)—specifically in scenarios where current denoisers break down:
  1. **Zero-MV dynamic lighting / moving shadows & volumetric god-rays** (`03_moving_light_shadows`, `05_moving_objects_contact`, `12_volumetric_fog_godrays`),
  2. **Glossy / mirror specular reflection parallax & frosted translucency** (`04_glossy_specular_reflections`, `11_translucent_frosted_layered`),
  3. **Non-rigid sub-pixel hair strands & realistic dermal SSS** (`10_hair_strands_anisotropic`, `13_moving_hair_strands`, `14_realistic_face_sss`),
  4. **Matching or beating OIDN/NPPD spatial sharpness while matching or beating `OptiX-Temporal` temporal stability — using a cross-platform pure-PyTorch architecture that also drops cleanly into Blender Cycles.**

---

## 2. Exact Coordinate, Projection, and Buffer Conventions

> **CRITICAL FOR ANY NEW MODEL OR BASELINE:** Mixing up Mitsuba, SVGF, PFM, and Noisebase/NPPD conventions is the #1 source of silent bugs. Every convention below has been empirically verified (`scripts/verify_renderer.py` & `scripts/verify_baselines.py`).

### 2.1 Mitsuba 3 Camera & Motion Vectors (`src/rendering/renderer.py`)
- **Mitsuba Camera Local Space (`c2w`):**
  - `+Z` (`c2w[:3, 2]`) = **Forward** (viewing direction)
  - `+X` (`c2w[:3, 0]`) = **Left** (pixel `x=0` is at `+X_cam`)
  - `+Y` (`c2w[:3, 1]`) = **Up** (pixel `y=0` is at `+Y_cam`)
- **Pixel Coordinates:** Pixel `(y, x)` center is `(x + 0.5, y + 0.5)` with `x in [0, W)`, `y in [0, H)`.
- **Backward Screen-Space Motion Vectors (`motion_vectors[t]`):**
  - Shape: `[T, H, W, 2]` (`float32`), stored in **`(dx, dy)` XY pixel units**.
  - Definition: Given pixel center `(x + 0.5, y + 0.5)` at frame `t`, its corresponding location in frame `t-1` is:
    `(x_prev, y_prev) = (x + 0.5 + dx, y + 0.5 + dy)`.
  - Computed analytically using first-hit world position `pos_w`, per-shape rigid delta matrices `M_obj(t-1) @ inv(M_obj(t))`, optional non-rigid `custom_prev_pos_fn` (e.g., closed-form wind-sway `bsplinecurve` displacement in `13_moving_hair_strands` & `hair_strands`), and `w2c_{t-1}`.
  - **For `F.grid_sample(..., align_corners=False)`:**
    `gx = 2.0 * (x_prev / W) - 1.0`, `gy = 2.0 * (y_prev / H) - 1.0`.
  - **For NPPD / Noisebase (`backproject_pixel_centers`):** Expects **IJ indexing `(dy, dx)`**! Pass `np.stack([mv[..., 1], mv[..., 0]], axis=0)`.
  - **For NVIDIA `OptiX-Temporal` (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV`):** Expects **forward flow** (`prev -> curr` in `(dx, dy)` pixel space = **`-1.0 * motion_vectors`**!). Empirically verified on `02_fast_camera_disocclusion`: `-mv` gives `0.0618` FLIP / `9.253` JOD vs `0.0889` / `8.544` for wrong-sign `+mv`.

### 2.2 G-Buffer Conventions
- `albedo`: `[T, H, W, 3]` (`float16`), linear `[0, 1]` from `bsdf.eval_diffuse_reflectance(si)` at pixel centers. Note: **0 on pure mirrors, glass, and emitters** — ALWAYS guard division in albedo demodulation (`safe_alb = where(alb > 0.02, alb, 1.0)` and skip demodulation when `max(alb) <= 0.04`).
- `normal`: `[T, H, W, 3]` (`float16`), **world-space** unit shading normals (`0` on miss).
  - *NPPD conversion:* Noisebase expects camera-space `[dot(n, W), dot(n, U), dot(n, V)]` where `W = c2w[:3,2]`, `U = -c2w[:3,0]` (right), `V = c2w[:3,1]` (up). Implemented in `src/baselines/nppd_wrapper.py`.
  - *OptiX-Temporal conversion:* Expects 3D camera-space normals `inv(c2w[t])[:3,:3] @ n` (normalized, `0` on miss), accelerated on CUDA in `src/baselines/optix_wrapper.py`.
- `depth`: `[T, H, W]` (`float32`), linear camera-space `z_cam` (`1e4` on miss).
  - *NPPD conversion:* Noisebase expects `log(1 + 1 / ||pos_w - cam_pos||_2)` (`0` on miss).
- `roughness`: `[T, H, W]` (`float16`), surface GGX/Beckmann roughness (`1.0` diffuse, `0.0` ideal dielectric/conductor). **Unused by all 8 baselines — key signal for Stage 4!**
- `instance_id`: `[T, H, W]` (`uint16`), `0` = sky/miss, `1..N` = compact shape ID.
- `disocclusion`: `[T, H, W]` (`bool`), `True` when `(x_prev, y_prev)` is out-of-bounds, 2×2 neighborhood lacks matching `instance_id`, relative depth error `> 0.05`, or rotated normal dot `< 0.85`.

### 2.3 OIDN Native C-API & PFM Convention (`src/baselines/oidn_wrapper.py`)
- On Linux/CUDA, loads `~/.local/oidn/lib/libOpenImageDenoise.so` via `ctypes` (`OIDN_DEVICE_TYPE_DEFAULT`), reusing buffers & filter across frames (**`7.38 ms/f` vs `283.8 ms/f` CLI**, `0.0` exact diff). Falls back to `oidnDenoise` CLI with bottom-to-top little-endian PFM (`np.flipud`) when the shared library is absent.

---

## 3. On-Disk Dataset Schema (`.npz`)

Each sequence in `data/test/*.npz` (**`120` frames @ `512×512`**, `768–2048 spp` references, 20 GB total across 14 scenarios) and `data/train_rtx3090/*.npz` (**`32` frames @ `384×384`**, `ref=384` spp) stores:

| Key | Shape | Dtype | Notes |
| :--- | :--- | :--- | :--- |
| `samples_4spp` | `[T, 4, H, W, 3]` | `float16` | 4 independent 1-spp renders (`1spp = [:,0]`, `2spp = [:,:2].mean(1)`, `4spp = mean(1)`) |
| `color_8spp` | `[T, H, W, 3]` | `float16` | 8-spp average (`--include-8spp`) |
| `reference` | `[T, H, W, 3]` | `float16` | Chunked 256-spp `float32`-accumulated `384–2048 spp` clean ground truth |
| `albedo` | `[T, H, W, 3]` | `float16` | Pixel-center diffuse reflectance |
| `normal` | `[T, H, W, 3]` | `float16` | World-space shading normal |
| `depth` | `[T, H, W]` | `float32` | Linear camera-space Z |
| `position` | `[T, H, W, 3]` | `float32` | World-space first-hit position |
| `roughness` | `[T, H, W]` | `float16` | Surface roughness `[0, 1]` |
| `instance_id` | `[T, H, W]` | `uint16` | Shape instance ID (`0` = miss) |
| `motion_vectors` | `[T, H, W, 2]` | `float32` | Backward pixel-space `(dx, dy)` |
| `disocclusion` | `[T, H, W]` | `bool` | Analytical disocclusion mask |
| `c2w` | `[T, 4, 4]` | `float32` | Camera-to-world matrix per frame |
| `x_fov` | `[1]` | `float32` | Horizontal FOV in degrees |

**PyTorch Loader:** `src/data/dataset.py` (`SequenceDenoisingDataset` & `load_sequence_npz`).

---

## 4. Interfaces for Stage 4 Model Integration

Any new denoiser simply subclasses `BaseDenoiser` (`src/baselines/base.py`):
```python
class MyStage4Denoiser(BaseDenoiser):
    name = "Ours"
    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        # seq keys: color [T,H,W,3], samples_4spp [T,4,H,W,3], albedo, normal,
        #           depth, roughness, motion_vectors, disocclusion, c2w, x_fov
        # returns: float32 linear HDR [T, H, W, 3] >= 0
```
And evaluates directly via `SequenceEvaluator` (`src/metrics/evaluator.py`) and `scripts/run_benchmarks.py`!

### Metric Definitions (`src/metrics/evaluator.py`)
- **Spatial:** `HDR-FLIP`, `LDR-FLIP` (ACES + sRGB), `RelMSE`, `SMAPE`, `Log-L1`, `PSNR`, `SSIM`.
- **Temporal:**
  - `FovVideoVDP` (JOD, max 10, on ACES sRGB @ **24 fps**, running on RTX 3090 CUDA in `5.09s` per 120-frame sequence)
  - `tWarp_gt`: Mean of `valid * |(log1p(I_t) - warp(log1p(I_{t-1}), mv_t)) - (log1p(R_t) - warp(log1p(R_{t-1}), mv_t))|` (isolates true temporal flicker/lag from legitimate motion & disocclusion)
  - `tGrad`: `|(log1p(I_t) - log1p(I_{t-1})) - (log1p(R_t) - log1p(R_{t-1}))|`
  - `tFlicker`: Second-order temporal Laplacian mismatch `|(L_{t+1} - 2L_t + L_{t-1}) - (L^{ref}_{t+1} - 2L^{ref}_t + L^{ref}_{t-1})|`.

---

## 5. Cross-Platform Requirement & RTX 3090 Migration (Stages 4–5)

### 5.1 Mandatory Cross-Platform Design Rule
- **Train on RTX 3090, Deploy Everywhere:** The final Stage 4 model MUST be written strictly with **pure standard PyTorch operations** (`Conv2d`, `GroupNorm`, `GELU`, `grid_sample`, `unfold`, `MultiheadAttention`, standard linear/activation ops) — **no custom CUDA C++ extensions (`cpp_extension`), no Triton-only kernels, and no OptiX/DLSS dependencies**.
- This guarantees that weights trained on CUDA run natively on **NVIDIA CUDA, Apple Silicon MPS, AMD ROCm, CPU, and ONNX** without hardware-specific fallbacks.

### 5.2 Why Mitsuba 3 Instead of Blender + Blender Cycles Transfer Guide
- **Why Mitsuba 3 for Generation:** Deterministic Python/Dr.Jit GPU scene mutation (`bsplinecurve` control points, rigid delta transforms, `volpath` media), sub-pixel (`0.0001 px`) analytical MVs, independent 1-spp splits + `256`-spp-chunked `float32` high-SPP accumulation, and portable `cuda_ad_rgb` / `metal_ad_rgb` execution.
- **Designing Stage 4 for Blender Cycles Transfer:**
  1. Require only **averaged HDR `Combined` radiance** (never rely on unaveraged per-sample rays like `NPPD`, so standard Cycles animations work out of the box).
  2. Apply **per-frame scale-invariant HDR log-luminance normalization**.
  3. Add a thin Cycles pass adapter (`Vector` bottom-up `dy` flip, `Denoising Albedo`, `Denoising Normal`, `Depth`, `Roughness` AOV).
  4. Keep ops 100% standard PyTorch/ONNX, and mix HDRI + Blender Cycles demo sequences during Stage 4 fine-tuning.

### 5.3 RTX 3090 + 36-Thread Xeon Performance Engineering Findings
1. **Chunked Reference Accumulation:** Accumulating >256 spp in `256`-spp `float32` passes (`renderer.py`) avoids Mitsuba wavefront VRAM OOM at `1024–2048 spp`, keeping per-worker VRAM around ~1–2.5 GB.
2. **Async GIL-Free `.npz` Compression + Dual GPU Shards:** `np.savez_compressed()` on 120-frame sequences (`~1.5 GB`) stalled single-threaded CPU zlib for ~70s between renders. Offloading writes to `ThreadPoolExecutor(max_workers=4)` + running **2 concurrent GPU shards** saturated the RTX 3090 at **100%** (`2.2–2.6 GB / 24 GB` VRAM) with zero inter-scene stalls.
3. **Native OIDN C-API & Multi-Core Visuals/Metrics:** `libOpenImageDenoise.so` via `ctypes` cut OIDN latency **38×** (`283.8 ms/f` CLI -> `7.38 ms/f`), `ProcessPoolExecutor` + array preloading + raw `rgb24` stdin pipe to `ffmpeg` sped up 24-fps video encoding **27×** (eliminating 120× redundant lazy `NpzFile` decompression), and sharding `run_benchmarks.py` across 4 parallel workers utilized Xeon cores + `125 GB` RAM.
4. **Scaled 9-Archetype Training Generation:** `bash scripts/rtx3090_generate_train.sh` launches 2 concurrent GPU workers (`300 × 32` frames @ `384×384`, `ref=384` spp) across `pbr_textured`, `baffled_gi`, `volumetric_sss`, `frosted_translucency`, `hair_strands` (65% non-rigid wind sway), `volumetric_fog`, `caustics_fireflies`, `glossy_parallax`, and `facial_sss_portrait` (LPS Head), strictly holding out `veach-ajar` (`08`) and `straight-hair` (`10`) (`facial_sss_portrait` and `volumetric_sss` currently reuse `lpshead.obj` and Stanford Dragon under randomized transforms/SSS/lighting unless swapped for Stage 4). Verified on the **18-sequence starter batch `data/train_rtx3090`** (`3.8 GB`, `214.5 MB/seq` mean, `19.4–197.5s/seq`, zero NaNs/Infs, `SequenceDenoisingDataset` validated). Before scaling to 300 sequences, isolate per-shard `DRJIT_CACHE_DIR` / `OPTIX_CACHE_PATH` to prevent transient dual-worker Dr.Jit/OptiX cache collisions seen on `hair_strands`.
5. **Stage 4 Training Ready:** `TF32` delivers **`57.22 TFLOPS`**, `FP16`/`BF16` **`124.62` / `124.46 TFLOPS`** (`0.72 ms` for `Conv2d(8,32->64,256x256)`), and `DataLoader(num_workers=8)` loads all 40 local sequences in `3.15s`. Train with multi-frame BPTT (`L = 8–16` frames) using combined `Log-L1 + SMAPE + GT-calibrated tWarp_gt + tFlicker` across mixed `1, 2, 4, 8` spp.
