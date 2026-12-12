# Stage 3: Dataset Design, Verification & 14-Scenario Benchmark Results

## Animation and guide revisions in December 2026

The [Rill archive audit](../rill/docs/repair.md) found that some legacy shape updates disagreed with the rendered intersections. Use the ordinary server training path `data/train_rtx3090`. It now contains corrected depth, position, backward motion and disocclusion where the camera and shape checks confirmed the defect. Independent samples, 4-spp QMC and references were preserved. The sidecar fields `motion_version` and `motion_guide_version` distinguish the scene callback from the installed guides. A legacy shading change cannot be reversed by editing motion. The small [rigid supplement](../rill/results/rigid.csv) adds working motion and inherits the original split. It is separate from the [glass supplement](../rill/results/facets.csv).

The server's default `data/test` now contains matched recaptures of both input and reference for scenes 03, 04 and 08–12. The other nine are unchanged. The prior 16-scene suite is retained as `data/test_legacy_v1`. The post-installation check of all 501,173,199 primary hits found maximum projection error below .0005 pixels. See the [test archive record](../rill/docs/archives.md) for the exact scenes, installation and historical comparison paths. The original published measurements below describe earlier captures. Do not mix the two sets of results, even for a scene with the same filename. The [research log](04_rill_research_log.md) covers model experiments, memory and moving-edge diagnostics.

## Luminous curves on the training server

The main directory `data/train_rtx3090/` now holds **292** sequences. The [expanded split](../rill/luminous_split.json) keeps the original 22 validation IDs in order and appends `train_v2_286` through `train_v2_291` to the 264 training IDs. The frozen [long01 split](../temporal_denoiser/runs/long01/split.json) still reproduces older experiments. Select the expanded split explicitly for new work. Counts of 286 below refer to the original generation.

All six sequences use the same new [procedural scene family](../rill/datasets/luminous.py). Separate depths for self-lit curved strips, unlit strips and a grooved backing create narrow gaps, occlusions and parallax. Three cameras hold before moving and three move continuously. The geometry is fixed within a clip. These examples exercise fine detail under camera motion, with no independently moving wires, test geometry or held-out camera paths. [Measurements and archive hashes](../rill/results/luminous.csv) · [Verification and use](../rill/docs/archives.md#luminous-curves)

## Active test indices

The moving-object contact scene (original 05) and static anisotropic hair scene (original 10) were retired. Original slots 01–04 keep their numbers, 06–09 move to 05–08, and 11–16 move to 09–14. Kinetic Mirror Gallery is now 13 and Chromatic Lightwell is 14. The new slots are 15 Lantern Alley, with moving spotlights on wet cobblestones, and 16 Midnight Medusae, with pulsing jellyfish and sweeping dive lamps. Published measurements, figures and native experiment records retain their capture indices. Each scene definition specifies a fixed `base_seed`. The generator records it in the capture metadata.

This document details the Mitsuba 3 rendering pipeline, **why Mitsuba 3 was chosen over Blender (and how Stage 4 ensures smooth Blender Cycles transfer)**, the **16-scenario 120-frame (5s @ 24 fps, unique non-looped motion) stress-test benchmark suite** (including non-rigid aperiodic wind-swaying hair strands and the realistic Lee Perry-Smith human head SSS portrait), the upgraded **11-archetype zero-overlap RTX 3090 training generator**, RTX 3090 4-shard performance engineering findings, and quantitative + visual findings across all **8 baselines** (`Noisy`, `OIDN-2.5-Fast`, `OIDN-2.5-High`, `SVGF`, `A-SVGF`, `T-OIDN`, `OptiX-Temporal`, `NPPD-Small`, `NPPD-Large`) at **1 spp** and **4 spp**.

---

## 1. Rendering Pipeline, Verification & Mitsuba-to-Blender Design

- **Renderer:** Mitsuba 3.9.1 (`cuda_ad_rgb` on RTX 3090 CUDA -> `metal_ad_rgb` on Apple Silicon Metal -> `llvm_ad_rgb`), using `box` reconstruction filtering for 1:1 pixel alignment with deterministic pixel-center G-buffers (`src/rendering/renderer.py`).
- **Chunked High-SPP Reference Accumulation:** References >256 spp are accumulated across independent seeds in **`256`-spp `float32` chunks** (`chunk_max = 256`) before averaging into `float16`, preventing Mitsuba wavefront VRAM OOM at `768–2048 spp`.
- **Exact Analytical Rigid + Non-Rigid Motion Vectors:** Computed per pixel from first-hit world coordinates, per-shape rigid delta transforms (`RigidAnimator` supporting `.to_world`, `Mesh` `vertex_positions`, and `bsplinecurve` scenes), optional **`custom_prev_pos_fn`** (closed-form wind displacement for deforming hair control points in `13_moving_hair_strands` & swaying `hair_strands`), and exact Mitsuba perspective projection (`+Z` forward, `+X` left, `+Y` up).
- **Pre-Render Verification (`scripts/verify_renderer.py` & moving-hair check):**
  - Camera projection round-trip error: **0.000107 px** max.
  - 5-frame combined camera + moving/rotating object test: **max warped albedo MAE = 0.01129** (< 0.02 threshold).
  - 5-frame non-rigid hair check (current scene 11): **overall mean `|mv| = 2.15 px`**, **hair pixels mean `|mv| = 3.34 px`**.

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

### Benchmark system

The [December 2026 benchmark configuration](../README.md#benchmark-system) applies to DaND, DaND-fast, the Rill budget comparisons and the native baseline timings. These measurements describe the compute server. The published PyTorch weights also run without the GPU modification.

| What we checked | Observation on the benchmark host |
|---|---|
| CPU topology from `lscpu` | One Intel Xeon E5-2699 v3, 18 physical cores, two threads per core, 36 online CPUs, one NUMA node. Base frequency 2.30 GHz, maximum 3.60 GHz. |
| Memory from SMBIOS and Linux | Four Samsung `M393A4K40CB1-CRC` DIMMs of 32 GiB each. All four report DDR4-2400 configured at 2,133 MT/s. Linux reports about 125.6 GiB usable out of 128 GiB installed. The kernel reports ECC disabled. |
| GPU from `nvidia-smi` | GeForce RTX 3090, 24,576 MiB, driver 620.85.02. The configured and enforced board power limits are both 250 W. The board default is 350 W. Power draw varies with workload. |
| Tensor Core configuration | The kernel reported `gpu_unlock: unlocked` on the RTX 3090 on 9, 11 and 12 December. The installed [gpu-unlock](https://github.com/Zagitta/gpu-unlock) module is version 2.0.0. It affects FP16, BF16 and TF32 Tensor Core operations with FP32 accumulation. The FP16 labels in the tables describe model or engine precision. Individual kernels can use different accumulation types. |
| System and inference software | Arch Linux x86-64, Linux `7.3.7-arch1-1`, CUDA Toolkit 13.5.1, PyTorch `2.15.0+cu132` built for CUDA 13.2, TensorRT `10.16.1.11`. |

For a repeat measurement, record these values on the host. The last two commands assume the project environment and optional TensorRT runtime are on the Python path.

```bash
lscpu
udevadm info -q property -p /sys/devices/virtual/dmi/id | grep -E '^MEMORY_DEVICE_[0-9]+_(SIZE|TYPE|SPEED_MTS|CONFIGURED_SPEED_MTS)='
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,enforced.power.limit,power.default_limit --format=csv
journalctl -k -b --grep='gpu_unlock: unlocked'
uname -srmo
cat /etc/os-release
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -c 'import tensorrt; print(tensorrt.__version__)'
```

[DaND and DaND-fast](../temporal_denoiser/runs/fast02/README.md#native-1920--1080-latency) used interleaved runs at 4 spp. The [Rill shortlist](../rill/shortlist.md#current-picks-by-time) reports the slower of two scene medians at 1 spp. The [native baseline study](../temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) used its own frame windows. The GPU timings cover denoising with resident inputs and exclude scene rendering and host transfers. No matched run isolated the effect of the power limit or the unlock. A stock RTX 3090 may give different times.

### Rendering and evaluation throughput

1. **CUDA Driver Spin-Wait vs. GPU Saturation:** Live telemetry showed single-worker Mitsuba `cuda_ad_rgb` already hit high GPU load while leaving single-core CPU bottlenecks from CUDA spin-waiting + single-threaded `np.savez_compressed()` (~**70s** stall per `1.5 GB` 120-frame scene), and even 2 concurrent shards still dropped briefly to **`0% SM`** during inter-frame CPU G-buffer/MV extraction.
2. **Built-In Async Compression & 4-Shard GPU Workers (`100% SM` Sustained):** Moving `np.savez_compressed()` (atomic `.tmp.npz` rename) to `ThreadPoolExecutor(max_workers=4)` + scaling to **4 time-balanced GPU shards** with isolated `DRJIT_CACHE_DIR` / `OPTIX_CACHE_PATH` (`scripts/rtx3090_render_test_suite.sh`, `scripts/rtx3090_generate_train.sh` configurable `NUM_SHARDS=4`) eliminates inter-frame stalls and sustains **`100% SM` / `249–250 W` board power draw** (`~3.7–4.0 GB / 24 GB` VRAM, `~71–72°C`) across ~`7–8 / 36` Xeon threads.
3. **Native OIDN C-API (`38×` Speedup):** Replacing per-frame `oidnDenoise` CLI + `.pfm` disk I/O with a persistent `ctypes` binding to `~/.local/oidn/lib/libOpenImageDenoise.so` (`OIDN_DEVICE_TYPE_DEFAULT`) cut OIDN latency from **`283.8 ms/f`** down to **`7.38 ms/f`** (`4.93 ms/f` Fast) with **`0.000000e+00`** bit difference on frame 0.
4. **OptiX-Temporal Ablation:** Verified `OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` requires **forward flow (`-mv`)** (`0.0618 / 9.253` vs `0.0889 / 8.544` for wrong-sign `+mv` on `02_fast_camera_disocclusion`) and GPU-accelerated camera-space normals.
5. **Multi-Core Evaluation & Visualization (`27×` Video Speedup):** Running `pyfvvdp` on CUDA @ 24 fps (`5.09s` for 120 frames) + sharding `run_benchmarks.py` across 4 parallel Xeon processes + preloading `.npz` arrays once before piping raw `rgb24` frames via `ProcessPoolExecutor` to `ffmpeg` cut remaining 4 MP4 encoding time from ~13 minutes to **29 seconds**.
6. **PyTorch Training Throughput on RTX 3090:** `TF32` GEMM = **`57.22 TFLOPS`** (`FP16` = **`124.62 TFLOPS`**, `BF16` = **`124.46 TFLOPS`**, `Conv2d` = **`0.72 ms`**), and keeping the compressed training set under `~92 GB` lets all training sequences stay completely **RAM-resident in the server's `128 GB` DDR4 page cache**.

---

## 3. Benchmark & Training Datasets

### 3.1 Stress-test scenes

Each test sequence contains 120 non-looped frames at 512 × 512 with a 1,024-spp reference. Each reference frame uses the training reference sampler: four separately seeded Mitsuba multijitter passes, each with a 16 × 16 stratification (256 spp). Their linear HDR radiance is averaged in float32 and stored as float16. Reference rendering uses a separate camera with the same projection, film, pose and participating medium. The low-spp samples keep their original sequence and sampler. The historical numerical benchmark and seven figures use the original 14 scenes with references ranging from 768 to 2,048 spp.

| Scene | Integrator | Stress target |
|---|---|---|
| `01_indirect_gi_interior` | `path` | Multi-bounce indirect GI blotchiness & temporal boiling |
| `02_fast_camera_disocclusion` | `path` | Rapid lateral strafe, heavy disocclusions, ghosting |
| `03_moving_light_shadows` | `path` | Static camera/geo + moving light (`MV=0` shadow lag vs flicker) |
| `04_glossy_specular_reflections` | `path` | Glossy floor + roughness sweep + moving emitters (parallax) |
| `05_high_freq_textures_thin_geo` | `path` | High-freq checkerboards + 2.5 cm thin slats (albedo/aliasing) |
| `06_glass_caustics_fireflies` | `path` | Dielectric glass + intense small emitter (HDR fireflies & caustics) |
| `07_complex_real_scene` | `path` | Official Mitsuba 3 `veach-ajar` interior walkthrough |
| `08_subsurface_scattering` | `volpath` | Stanford Dragon + wax/jade SSS (`homogeneous` + `roughdielectric`) |
| `09_translucent_frosted_layered` | `volpath` | Frosted `roughdielectric` & `principled` panes over moving objects |
| `10_volumetric_fog_godrays` | `volpath` | Participating fog medium + slatted window sweeping god-rays |
| `11_moving_hair_strands` | `path` | Non-rigid wind-swaying `bsplinecurve` hair + analytical non-rigid MVs |
| `12_realistic_face_sss` | `volpath` | Realistic Lee Perry-Smith head scan: pore normal map + dermal SSS |
| `13_kinetic_mirror_gallery` | `path` | Three rotating metal and enamel rings reflected in three angled aluminum mirrors. A stationary camera isolates reflected motion before a lateral dolly introduces parallax. |
| `14_chromatic_lightwell` | `volpath` | A moving, color-changing strip bounces light off the back wall. A spotlight sweeps through fog across a polished aluminum sphere and a frosted glass arch that partly obscures a copper sphere. |
| `15_lantern_alley` | `path` | Three moving spotlights change color across wet cobblestones, shop windows and fine lattice shadows. |
| `16_midnight_medusae` | `volpath` | Five translucent jellyfish drift and pulse independently as three colored dive lamps sweep through scattering water and across fine tentacles. |

In Chromatic Lightwell, during frames 0–58, the camera and exhibit stay fixed while the colored strip travels along its recess and the spotlight pans. Changes in the exhibit during this interval test temporal lag and boiling at zero surface motion. The cyan interval includes light movement at constant hue. The camera then slides sideways as the wall wash turns violet, exposing different parts of the copper sphere through and around the glass. Frames 109–119 hold both lighting and camera still for a final stability check. Compare lighting phases at one fixed exposure.

In Lantern Alley, frames 0–40 hold the camera fixed while the spotlights move. This isolates lighting changes on stationary surfaces, especially colored reflections and shadows. In Midnight Medusae the camera holds through frame 45 while the animals and lamps move independently. Moving tentacles reveal the water behind them, and illumination can change on pixels with little surface motion. Frame indices are zero-based. [Scene definitions](../src/rendering/lighting_scenes.py)

On the RTX 3090, capturing all 120 frames with their guides and references took 5 min 53 s for Lantern Alley and 61 min 41 s for Midnight Medusae, excluding compression, denoising and encoding. Both archives passed integrity checks. Their low-spp samples and references contained finite values throughout. All four new H.264 comparison videos decoded to 120 frames at 24 fps and 2560 × 1084. The published numerical benchmark covers the earlier scene set.

The 32 standard comparison videos in `results/videos/dand/` on the compute server cover scenes 01–16 at 1 and 4 spp. Each 2560 × 1084 frame holds ten native 512 × 512 panels and two 30-pixel label bars. The generator encodes both sample counts at CRF 13 from linear HDR inputs and a fixed exposure per scene. It reuses compatible HDR baseline predictions when available. [Video generation instructions](../README.md)

| Row | Column 1 | Column 2 | Column 3 | Column 4 | Column 5 |
|---|---|---|---|---|---|
| Top | Noisy input | A-SVGF | OIDN-High | NRD RELAX | NPPD-Small |
| Bottom | OptiX-Temporal | DLSS RR | DaND | DaND-fast | 1,024-spp reference |

Neural panel headers show rounded counts of learned weights and biases and their parameter formats. OIDN-High uses the 3.8M-parameter large HDR network for clean albedo and normal guides. NPPD-Small uses 15.6M FP32 parameters. DaND uses the 4.3M FP16 release from `temporal_denoiser/runs/precision01/fp16.pt`. DaND-fast uses the selected 3.9M FP16 fast02 checkpoint. A-SVGF and RELAX are handcoded. [Parameter count script](../scripts/count_video_parameters.py) · [Intel’s network selection](https://github.com/RenderKit/oidn/blob/v2.5.1/core/unet_filter.cpp)

**DLSS RR is estimated at about 3.1M parameters for this RTX 3090 configuration.** The CUDA profiler recorded 17 host-to-device uploads totaling 6,281,408 bytes when NGX created the native-resolution feature, before it received any frame data. The same 17 sizes appeared at 256 × 256 and 512 × 512. The larger payloads contain predominantly small, signed values consistent with FP16 coefficients. At two bytes per scalar the payload holds about 3.14M FP16 equivalents. Padding, constants, shared weights and coefficients stored elsewhere can change the number of unique learned parameters. This estimate applies to the driver’s default RR preset in `libnvidia-ngx-builtin-dlssd.so.310.9.0`. Reproduce the transfer measurement with `PYTHONPATH=. .venv/bin/python scripts/count_video_parameters.py --dlss-rr`. [Archive inputs and RR limitations](02_sota_survey.md#running-ray-reconstruction-on-the-archived-sequences)

**OptiX-Temporal is estimated at approximately 6.0 million parameters on this RTX 3090.** Driver 620.85.02 contains two temporal CNN entries with the configuration `rgb-albedo-normal3-flow`. Each has 37 convolution records. Summing output channels × input channels × kernel height × kernel width plus one bias per output channel gives 5,985,040 and 5,953,936. For each packed tensor the size also matches a 16-byte shape header followed by two bytes per scalar. Enabling both guides increases the public temporal-AOV state allocation by 55,296 bytes over RGB/flow alone, matching the first candidate's increase in coefficient storage. NVIDIA's API reports workspace sizes and does not identify this internal entry. The video gives the rounded estimate, scoped to this driver. Reproduce with `PYTHONPATH=. .venv/bin/python scripts/count_video_parameters.py --optix-bundle /usr/share/nvidia/nvoptix.bin`. [NVIDIA memory API](https://raytracing-docs.nvidia.com/optix7/api/struct_optix_denoiser_sizes.html)

The NPPD panel uses the authors' pretrained weights. At 4 spp the benchmark passes four separate radiance samples and repeats each pixel's albedo, normal and depth across them, since the archive stores one geometry guide per pixel. The published encoder takes per-sample radiance and geometry before averaging the features. At 1 spp the distinction between one radiance sample and its mean disappears. The numerical table reports both NPPD variants at both budgets. Across the original 14 scenes at 4 spp, Small has a slightly better mean HDR-FLIP than Large (0.0908 versus 0.0930). [NPPD paper, §5.1](https://balint.io/nppd/nppd_paper.pdf#page=5) · [Benchmark wrapper](../src/baselines/nppd_wrapper.py)

The authors released Small checkpoints trained at 2 and 4 spp and Large checkpoints trained at 8 and 32 spp. The lightwell measurements below use the same four saved rays for each method and one fixed exposure. The Large result measures generalization to half its training sample count. [Authors’ training configurations](https://github.com/balintio/nppd/tree/main/conf)

| Lightwell, 4 spp | HDR-FLIP ↓ | Reference-relative flicker ↓ |
|---|---:|---:|
| NPPD-Small | 0.1924 | 0.05574 |
| NPPD-Large | 0.1857 | 0.05632 |
| OptiX-Temporal | 0.3026 | 0.05549 |
| DaND (FP32 fine-tune) | 0.2266 | 0.05502 |

As a 4-spp inference check, we ran the authors’ recurrent step and Noisebase guide transformations across all 120 lightwell frames using the archived guides. Compared with the cached float16 predictions, mean absolute RGB differences divided by mean output radiance were 0.0196% for Small and 0.0186% for Large.

At 1 spp the loader selects the first independent ray at every pixel. The NPPD sample encoder receives one feature vector per pixel and frame, and the recurrent state carries over between frames. The closest published checkpoint, `small_2_spp`, was trained at two samples. The geometry is an approximation even at one sample: radiance uses a jittered subpixel ray whereas albedo, normal, depth and motion describe the pixel-center hit. [Published configurations](https://github.com/balintio/nppd/tree/main/conf) · [NPPD inference](https://github.com/balintio/nppd/blob/main/src/model.py)

We ran both Small checkpoints on the identical 120-frame, 1-spp input from each of the 16 test scenes in the earlier suite. The loader output matched the first archived radiance sample pixel-for-pixel on every frame. For every scene, the 2-spp weights gave lower mean absolute log-RGB error and lower reference-relative flicker than the 4-spp weights. With equal weight per scene, the errors were 0.02263 and 0.04107 for the 2-spp weights, versus 0.03036 and 0.05333 for the 4-spp weights. The per-scene values are in `results/cache/nppd_small_grids/one_spp_checkpoint_sweep.csv` on the compute server.

To isolate the guide effect, we traced a fresh single ray per pixel for the first 48 locked-camera Chromatic Lightwell frames and ran `small_2_spp` twice on identical radiance. The jittered ray hit a different shape than the center ray for 0.245% of pixel-frame observations. On those observations, using each ray’s own guides reduced mean absolute log-RGB error from 0.04799 to 0.04098. Across the whole image the change was 0.02352 to 0.02345, and temporal flicker error was 0.05416 with center guides and 0.05425 with ray-aligned guides. The guide comparison applies to this scene during its camera hold. For a repeatable comparison, share one in-memory radiance buffer between guide variants. Five independent scene builds reproduced identical primary positions at frame 55, but Mitsuba’s emitter order varied between builds and changed the sampled radiance at a fixed seed.

The spatial à-trous baseline was evaluated alongside A-SVGF. The spatial filter adapts edge-avoiding à-trous filtering to the archived color, albedo, normal and depth passes. It demodulates by guarded albedo, estimates illumination variance in a 5 × 5 neighborhood and filters at pixel spacings of 1, 2, 4 and 8. Normal and depth differences limit mixing across surfaces. It starts fresh each frame. The project's A-SVGF adaptation compares 9 × 9 smoothed current and reprojected luminance to estimate a temporal gradient. The published method estimates its gradient by resampling shading in the renderer. [Edge-Avoiding À-Trous Wavelet Transform](https://diglib.eg.org/server/api/core/bitstreams/577ad3dc-c7f5-467b-8dce-30e7b5a1f645/content) · [Adaptive Temporal Filtering](https://momentsingraphics.de/Media/HPG2018/Schied2018-AdaptiveTemporalFiltering.pdf)

We chose one spatial configuration for both sample budgets by mean HDR-FLIP. From each of the 11 training-scene families, we used the lower-numbered held-out seed for selection and the other for confirmation. Both sets use frames 2 and 6 (zero-based) of fixed 128 × 128 crops, with equal weight per scene and SPP. The sweep compared 12 wavelet settings and two bandwidths for log-HDR non-local means. Four passes with luminance bandwidth 24 scored lowest on selection (0.21182). The table shows confirmation scores. The 14 test scenes were reserved for the videos. [Reproduce the sweep](../scripts/compare_spatial_filters.py) · [Non-local means](https://www.ipol.im/pub/art/2011/bcm_nlm/)

| Confirmation HDR-FLIP (lower is better) | 1 spp | 4 spp | Mean |
|---|---:|---:|---:|
| Noisy input | 0.54667 | 0.35537 | 0.45102 |
| Non-local means, selected bandwidth | 0.44372 | 0.27921 | 0.36147 |
| Spatial à-trous, selected setting | 0.25027 | 0.21845 | 0.23436 |

#### NRD RELAX on the test archives

The Vulkan runner calls NVIDIA NRD 4.18.0 `RELAX_DIFFUSE` through the SDK’s NRI integration. The archives supply one combined HDR signal. The adapter divides it by a per-channel albedo factor (`0.02 + 0.98 × albedo`) on surfaces with a diffuse guide and restores that factor after filtering. Zero-guide surfaces use a unit factor and a separate material ID. Misses retain the input color. Specular reflections and transmission travel through the same filter as diffuse illumination. A renderer with separate lobe radiances and secondary hit distances can use a different NRD configuration. [NVIDIA NRD integration guide](https://github.com/NVIDIA-RTX/NRD/tree/v4.18.0) · [Archive adapter](../src/baselines/nrd_relax.py)

The runner disables the diffuse hit-distance prepass and uses the archived world normals, linear view depth, roughness, camera matrices and backward pixel motion. It scales motion by the reciprocal width and height, clears history at each sequence start, and uses 12 frames of main history and two frames of fast history at 24 fps.

Build once on Linux with a Vulkan loader and driver, C++17, CMake 3.30 or later, and Ninja. The build downloads the pinned SDK into `third_party/NRD/`. On the compute server, the local tool environment is `third_party/nrd-tools/bin` and the private Vulkan loader lives in `third_party/NRD/loader/usr/lib`.

```bash
PATH="$PWD/third_party/nrd-tools/bin:$PATH" bash scripts/build_nrd_relax.sh
PYTHONPATH=. .venv/bin/python scripts/verify_baselines.py --nrd-only
PYTHONPATH=. .venv/bin/python scripts/generate_visuals.py --videos-only --overwrite
```

For numerical evaluation on the current reference revision, run `PYTHONPATH=. .venv/bin/python scripts/run_benchmarks.py --methods NRD-RELAX-Archive --no-cache --out-dir results/cache/relax_metrics`. The historical benchmark tables use their original references.

#### Independent sampling and STBN in the comparison videos

**Dataset decision.** Use independently seeded low-spp paths for the main training and test datasets. Keep STBN as a supplementary evaluation on Kinetic Mirror Gallery and Chromatic Lightwell (current scenes 13 and 14). The training camera uses Mitsuba’s multijitter sampler. On each separate 1-spp render its grid contains one cell and its jitter is uniform. On the RTX 3090, its 1D and 2D draws matched the independent sampler across 3,981,312 scalar components at three seeds. Training also retains its separately rendered stratified `color_4spp_qmc` input and the high-spp multijitter references. [Training generator](../src/rendering/train_generator.py) · [Mitsuba multijitter implementation](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/samplers/multijitter.cpp#L112-L149)

The standard 1-spp video takes the first of four stored one-path renders per pixel. The 4-spp video averages all four in linear HDR. Mitsuba’s independent PCG32 sampler supplies the uniform variates with a new seed per frame and path. Mitsuba still importance-samples light and material directions in both runs. Its volumetric integrator also samples scattering in the medium. STBN changes how the random draws vary across pixels and frames. Multijitter spreads draws across samples within a pixel in a single pass. For example, a native 4-spp multijitter pass puts one camera sample in each quadrant of a pixel, while four independent passes can revisit the same quadrant. The 1,024-spp references use a separate multijitter stream. [Test generator](../scripts/generate_test_suite.py) · [Renderer](../src/rendering/renderer.py) · [Test loader](../src/data/dataset.py) · [Mitsuba sampler documentation](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_samplers.html#independent-sampler-independent)

In Chromatic Lightwell the original pass seed is `16042 + 1000 × frame + path`, with zero-based frame and path indices. On the CUDA backend the pixel index is `512 × y + x`. Mitsuba applies four rounds of TEA to the pass seed and pixel index to produce the initial PCG state and stream. Two successive uniform draws jitter the perspective camera ray inside the pixel. The film uses a box filter. The volumetric path tracer (maximum depth 14) consumes subsequent draws for light sampling, BSDF and phase-function sampling, medium interactions and path termination. Once the emitter order from the original render was recovered, a fresh PCG replay reproduced every stored FP16 RGB value for all four paths at all pixels of frames 0, 64 and 119. [Mitsuba 3.9.1 seeding](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/render/sampler.cpp#L117-L132) · [Independent sampler](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/samplers/independent.cpp#L80-L88) · [Film sampling](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/render/integrator.cpp#L411-L434) · [Volume integrator](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/integrators/volpath.cpp)

The separate videos under `results/videos/stbn/` replay Kinetic Mirror Gallery and Chromatic Lightwell (current slots 13 and 14, identified as 15 and 16 in the published measurements) with the same cameras, guide buffers, 1,024-spp references, exposures, resolutions and denoiser settings. A Mitsuba sampler uses NVIDIA’s 128 × 128 × 64 scalar and two-component spatiotemporal blue-noise masks for the random numbers requested by the path integrators, including subpixel positions and scattering. Each path and sample dimension gets a fixed tile offset for 64 frames, then a different offset on wrap. A second translated lookup fills the low eight bits of each variate. At 4 spp, four paths with distinct offsets are averaged. This represents one STBN construction. [Pinned NVIDIA STBN masks](https://github.com/NVIDIA-RTX/STBN/tree/48b2839e4d8b7f0202ac72c6b0ae720d235a5b8b) · [Sampler](../src/rendering/stbn_sampler.cpp)

Both samplers also ran on the same live scene instance because rebuilding a Mitsuba scene can change its emitter order even with the same seed. The results distinguish the original archive, the newly rendered independent control and STBN. Use the latter two for the sampler comparison. Scores use linear HDR predictions before tonemapping and H.264 compression. HDR-FLIP uses eight frames, spaced 16 apart. Motion-compensated temporal error (`tWarp_gt`) uses all 119 frame pairs and excludes disocclusions. Log-L1 uses all 120 frames and reference-relative flicker uses 118 frame triplets. At 4 spp NPPD receives the four individual ray colors while the other denoisers receive their average. [Measurements for all eight denoisers and the noisy input](../results/stbn_scene15_16.csv)

We checked the CUDA sampler inside a render by reconstructing expected camera directions and subsequent sample dimensions directly from the published PNGs. All four paths on frames 0, 1, 63, 64 and 119 matched exactly, including samples inside a loop with different path lengths per pixel. Over one full 64-frame cycle, the horizontal camera offset put 0.26% of its spatial power below 12 cycles per 128 pixels under STBN versus 2.65% under PCG. The corresponding temporal power in frequency bins 1–4 was 2.01% versus 12.66%, counting both positive and negative frequencies and excluding DC. Fresh Chromatic Lightwell STBN renders of frames 0, 64 and 119 matched the noisy panels in the 1- and 4-spp videos within 2.53–2.70 mean absolute luma levels on a 0–255 scale. To replay those frames exactly before encoding, the emitter order in this STBN run was shaft, window_1, stripbox, window_0, wall_washer. The original archive used shaft, window_1, stripbox, wall_washer, window_0. [Camera and path verification](../scripts/verify_stbn_sampler.py)

| Scene and budget | DaND HDR-FLIP change | DaND-fast | DLSS RR | NRD RELAX |
|---|---:|---:|---:|---:|
| 15 · 1 spp | −1.22% | −1.62% | −0.78% | −1.04% |
| 15 · 4 spp | −0.73% | −0.38% | −0.47% | −0.04% |
| 16 · 1 spp | −0.38% | −0.66% | −1.89% | +0.16% |
| 16 · 4 spp | +0.01% | −0.31% | −0.49% | +0.62% |

Negative values indicate lower spatial error under STBN relative to the matched independent control. At 1 spp, the full eight-denoiser HDR-FLIP ranking was identical across the archive, independent replay and STBN in both scenes. DLSS RR had the lowest motion-compensated temporal error in all four cases with either sampler. DaND’s 1-spp temporal error fell by 3.80% in the mirror gallery and 0.29% in the lightwell. These comparisons cover two scenes and one STBN realization.

In the Chromatic Lightwell videos, the absolute frame-aligned change from independent to STBN averaged 60.4 coded luma levels in the 1-spp noisy tile over all 120 frames. It averaged 1.8 for DaND, 2.6 for DaND-fast, 2.3 for DLSS RR and 2.7 for RELAX. The reference tile, made from the same HDR source, differed by 1.3 levels after separate H.264 encodes. These displayed-pixel differences include compression. The HDR-FLIP and temporal scores above use the uncompressed predictions.

The standard suite measures how each configured denoiser handles the same low-spp paths using the information available in an offline archive. NVIDIA documents white noise as NRD’s baseline and describes cases where blue noise reduces boiling. NVIDIA’s RTXDI integration also describes DLSS RR as expecting temporally uncorrelated noise. The production comparison is limited chiefly by the guides. Here RELAX uses its diffuse filter on combined radiance, including mirror and transmission paths. DLSS RR runs at native resolution with zero global camera jitter, approximate specular albedo and first-hit motion. Reflected-object motion and secondary hit distances would require renderer-side integration. Per-pixel stochastic subpixel positions are distinct from the frame-wide projection jitter supplied to a reconstruction API. [NRD sampling guidance](https://github.com/NVIDIA-RTX/NRD/blob/v4.18.0/README.md#interaction-with-low-discrepancy-samplers-blue-noise) · [NVIDIA RTXDI integration notes](https://github.com/NVIDIA-RTX/RTXDI/blob/main/Doc/RestirPT.md) · [DLSS RR archive integration](02_sota_survey.md#running-ray-reconstruction-on-the-archived-sequences)

The compute server retains two losslessly compressed ray archives in `data/evaluation_stbn/`, named `13_kinetic_mirror_gallery.npz` and `14_chromatic_lightwell.npz`. Each contains `samples_4spp` (STBN) and `matched_independent_4spp` (control). Both arrays are linear HDR FP16 with shape `[120, 4, 512, 512, 3]`. Select path 0 for 1 spp or average all four in FP32 for 4 spp. Load the matching camera, guides, exposure and reference from `data/test/<scene>.npz`. Each retained evaluation archive also records its original capture name, emitter order and the SHA-256 of the STBN asset bundle. The main dataset loaders use their existing directories.

| Retained evaluation archive | SHA-256 |
|---|---|
| `13_kinetic_mirror_gallery.npz` | `7ebbb8e133c8232313e89f8f03458a965be72849b9db9e2c628d02e18b23eccb` |
| `14_chromatic_lightwell.npz` | `4ce8d80052b9d999001f8792cd95304f55c208dc0ce1993084e3327590435a6e` |

To score the retained samples, run `scripts/compare_stbn_tests.py` with the scene and sample budget as shown below. To recreate missing samples, place `Assets/STBN.zip` from the pinned revision in `third_party/stbn/`. The renderer verifies the digest, builds its sampler with a C++17 compiler and nanobind headers, and fixes the emitter order to the one used in the videos. It writes one archive at a time and reuses an existing archive.

```bash
set -e
mkdir -p third_party/stbn
curl -fL https://raw.githubusercontent.com/NVIDIA-RTX/STBN/48b2839e4d8b7f0202ac72c6b0ae720d235a5b8b/Assets/STBN.zip -o third_party/stbn/STBN.zip
uv pip install --target third_party/stbn/build-deps nanobind==3.1.0
export PYTHONPATH=.
for scene in 13_kinetic_mirror_gallery 14_chromatic_lightwell; do
    .venv/bin/python scripts/render_stbn_tests.py --scenes "$scene"
    .venv/bin/python scripts/compare_stbn_tests.py --scene "$scene" --spp 1
    .venv/bin/python scripts/compare_stbn_tests.py --scene "$scene" --spp 4
done
.venv/bin/python scripts/verify_stbn_sampler.py
```

Each comparison writes its scores to `results/cache/stbn/<scene>_<spp>spp.csv` and its video to `results/videos/stbn/`. The evaluation rays live outside the disposable results cache.

#### Reflection guides and checkpoint transfer

The audit found affected pixels in scenes 04–11, 13 and 15. All eight denoisers in the presentation grid use the corrected guide in both SPP videos for those ten scenes. Scenes 01–03, 12 and 14 already matched the material convention.

The original Mitsuba guide can contain a false highlight on a uniformly metallic surface. Its reflectance estimate can evaluate the full BSDF toward the local normal. The renderer now checks the actual first-hit scattering flags and writes zero diffuse albedo on surfaces with no diffuse-reflection lobe. This handles both the metal spheres in scene 04 and the aluminum mirrors in scene 15 without classifying objects by roughness. The sculpture in scene 15 has real physical rings. An additional thin arc on the mirror was present in denoised output, strongest for the hand-coded filters.

Run `PYTHONPATH=. .venv/bin/python scripts/refresh_test_albedo.py` from the server checkout to migrate archived test scenes. The script replays primary intersections, matches archived surface IDs using depth and normals and preserves the original guide as `legacy_albedo` wherever a correction is needed. It verifies the size and CRC of all original members before replacing the archive. Comparison and benchmark code rejects prediction caches made with a different guide version. The historical benchmark tables and figures belong to the original guides and references. [Mitsuba BSDF API](https://mitsuba.readthedocs.io/en/v3.7.0/src/api_reference.html#mitsuba.BSDF.eval_diffuse_reflectance)

For a fixed-ray diagnostic, we masked the four metal spheres in scene 04 or the three mirror faces in Kinetic Mirror Gallery (original scene 15, current scene 13). We processed frames 0–11, 48–59 and 96–107 as three independent clips, then scored the final six frames of each. The table gives mean absolute log-RGB error on those materials, before and after the guide correction, at 4 spp. Each input and reference uses the same fixed scene exposure before `log1p`.

| Method | Scene 04 original → corrected | Scene 15 original → corrected |
|---|---:|---:|
| Spatial à-trous | 0.04776 → 0.03751 | 0.04224 → 0.03679 |
| A-SVGF | 0.03960 → 0.02681 | 0.03825 → 0.02943 |
| NPPD-Large | 0.01981 → 0.02184 | 0.02672 → 0.02879 |
| OptiX-Temporal | 0.01724 → 0.01718 | 0.02048 → 0.02010 |
| Fine-tuned checkpoint | 0.01700 → 0.01681 | 0.01929 → 0.01942 |

With the complete corrected guide, the trained model's mean error jump across the old red-channel 0.02 contour on those materials fell from 0.01600 to 0.01533 on scene 04 and from 0.01440 to 0.01419 on scene 15 at 4 spp. This localized measure can improve even when the average over the whole mirror worsens slightly.

An independent read-only check used both validation seeds from each of four training families (glossy parallax, frosted translucency, textured PBR and caustics). Each run used frames 8–23 at full resolution, scoring frames 16–23. The 1-spp input used the first archived sample and 4 spp used native QMC. Replacing only the guide in memory changed mean whole-frame log-RGB error from 0.01131 to 0.01143 at 1 spp and 0.00868 to 0.00872 at 4 spp, weighting scenes equally. Six of eight clips had affected pixels. This check supports retaining the released weights and documents a small transfer cost. It does not evaluate Blender Cycles footage.

#### Reading single frames in the comparisons

Scene 04 exposes a material-handling artifact in both hand-coded filters. On the smoothest rough-conductor sphere (roughness 0.02), the recorded first-hit albedo varies radially. The filters switch albedo division on or off near 0.02, then multiply by the local scale after filtering. This produces a sharp circular boundary. In a diagnostic using the same four rays per pixel, setting albedo to one on the metal spheres bypassed that operation. On frame 0, the mean absolute jump in log-RGB error across the threshold fell from 0.403 to 0.018 for spatial à-trous and from 0.283 to 0.022 for A-SVGF. Frame 24 showed the same effect after temporal warm-up. These measurements use horizontal and vertical same-instance neighbors on opposite sides of the red-guide threshold, with error measured against the 1024-spp QMC reference after `log1p(comparison_exposure × RGB)`. The spatial blur remaining after bypassing the guide is visible on the reflected checkerboard. [Guide extraction](../src/rendering/renderer.py) · [Spatial à-trous](../src/baselines/spatial_atrous.py) · [A-SVGF](../src/baselines/svgf.py)

On scene 08, frame 60 (zero-based), 238,692 of 262,144 pixels had exactly zero RGB in the first archived radiance sample. Of those black pixels, 96.3% had a nonzero sample within a centered 9 × 9 neighborhood. The deterministic first-hit passes also retain room geometry and material textures. Spatial à-trous and OIDN-High each produced bit-identical frame-60 outputs when run on frame 60 alone and when run on frames 59–60. This check used the current-frame guides and excluded the reference from inference.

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
