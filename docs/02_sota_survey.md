# Stage 2: State-of-the-Art Survey — Temporal Ray-Tracing Denoisers

This document surveys the current state of the art (SOTA) in Monte Carlo (MC) ray-tracing denoising—covering both **production/industry engines** and **academic research (2017–2026)**—and justifies the selection of our **8 runnable baselines** (including **NVIDIA OptiX AI Temporal Denoiser** on RTX 3090 CUDA alongside open-source CPU/GPU baselines) used to benchmark against our future Stage 4 architecture.

---

## 1. Taxonomy of Monte Carlo Denoisers

MC denoisers fall into four broad families:
1. **Analytical Spatio-Temporal Filters:** Hand-crafted motion-vector reprojection + variance-guided edge-stopping spatial filtering (SVGF, A-SVGF, BMFR, NVIDIA NRD). Fast and deterministic, but limited by heuristic history rejection.
2. **Spatial Neural Denoisers:** U-Net / kernel-predicting CNNs trained on single frames with G-buffers (Intel OIDN 2.x, KPCN). Strong spatial reconstruction, but suffer severe temporal boiling/flicker on video sequences.
3. **Recurrent / Spatio-Temporal Neural Denoisers:** Recurrent CNNs, kernel-predicting pyramids, affinity networks, and attention/SSM architectures with motion-warped hidden states (RAE, NTASD, Interactive Affinity, NPPD, DenoisingMamba, RaNA, OIDN 3.0, OptiX Temporal, DLSS 3.5 RR).
4. **Generative / Diffusion MC Denoisers:** Conditional diffusion priors for extreme 1-spp or heavy-tailed noise (Vavilala et al., 2024). High perceptual plausibility, but slow and prone to temporal hallucination unless temporally conditioned.

---

## 2. Production & Industry SOTA

### 2.1 Intel Open Image Denoise (OIDN 2.5.1 & OIDN 3.0)
- **OIDN 2.x (v2.5.1, CUDA + CPU/Metal):** An encoder–decoder U-Net operating on linear HDR beauty + prefiltered `albedo` + `normal` buffers (`RT` and `RTLightmap` filters).
  - *C-API Optimization (`src/baselines/oidn_wrapper.py`):* Wrapping `libOpenImageDenoise.so.2.5.1` natively via `ctypes` with a persistent `OIDNDevice(DEFAULT)` and reused `OIDNBuffer`s cuts per-frame latency from **283.8 ms/f (CLI)** down to **`7.4–11.1 ms/f`** (**38× speedup**) with exact **`0.000000e+00`** bit parity!
  - *Strengths:* Exceptional spatial detail preservation on diffuse/textured scenes, robust firefly suppression, zero training needed.
  - *Weaknesses:* **Purely spatial (per-frame)**—produces visible low-frequency temporal shimmering/boiling across frames, especially at 1–4 spp indirect GI, shadows, and sub-pixel hair strands.
- **OIDN 3** was demonstrated with temporal denoising and supersampling in Blender Cycles at BCON26. As of December 10, 2026, Intel's official download and release pages list 2.5.1 as the latest release. A native-resolution, equal-SPP run of OIDN 3's temporal mode would be the most direct new comparison for the Cycles use case. [Intel downloads](https://www.openimagedenoise.org/downloads.html) · [Release history](https://github.com/RenderKit/oidn/releases) · [BCON26 presentation](https://www.youtube.com/watch?v=50x2bgBdz-E)

### 2.2 NVIDIA OptiX AI Temporal Denoiser (`OptiX-Temporal`, Now Benchmarked!)
- **Mechanism:** Built into the NVIDIA driver (`libnvoptix.so.1` + `NVIDIA/optix-dev` v9.1 headers, dynamically wrapped in [`src/baselines/optix_bridge.cpp`](../src/baselines/optix_bridge.cpp) & [`src/baselines/optix_wrapper.py`](../src/baselines/optix_wrapper.py)). Uses **`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV`** (`0x2326`) with persistent `previousOutput` + opaque learned `InternalGuideLayer` feedback (`guideAlbedo=1`, `guideNormal=1`, camera-space 3D shading normals, and 2D optical flow).
- **Verified Conventions (`02_fast_camera_disocclusion` & `05_moving_objects_contact` ablation):** `OptiX` defines `flow` **forward** (`prev -> curr`, i.e., `-1.0 * motion_vectors` relative to our backward MV!). Using the wrong flow sign degrades `02` HDR-FLIP from **`0.0618`** (`9.253` JOD) to `0.0889` (`8.544` JOD).
- **Strengths:** Blazing fast on RTX 3090 (**`9.8 ms/f` @ 4 spp**, **`12.7 ms/f` @ 1 spp** — >100 fps!), top-tier temporal stability (**`7.973` JOD** @ 4 spp, best overall **`7.467` JOD** @ 1 spp, best `tFlicker = 0.0402` @ 4 spp), and cuts `10`/`13` hair HDR-FLIP nearly in half vs. OIDN (`0.123` vs `0.230`).
- **Weaknesses:** **Proprietary closed weights and strictly NVIDIA-RTX/CUDA-only**; slightly over-smears strand sharpness on hair and loses spatial sharpness on heavy 1-spp GI (`01`) and volumetric god-rays (`12`, `0.165` vs `NPPD-Large 0.126`).

### 2.3 NVIDIA Real-Time Denoisers (NRD: REBLUR, RELAX, SIGMA)
- **Mechanism:** Open-source (`NVIDIA-RTX/NRD`) C++/HLSL real-time spatio-temporal filters rather than neural networks:
  - **REBLUR:** Separate diffuse & specular recurrent spatial-temporal accumulation using **hit-distance-aware specular virtual reprojection** (fixes mirror/glossy parallax!) and roughness-adaptive kernel footprints.
  - **RELAX:** Specialized for diffuse+specular GI with anti-firefly and history-acceleration heuristics.
  - **SIGMA:** Dedicated shadow penumbra denoiser.
- **Strengths:** Industry gold standard for real-time path tracing (<2 ms at 1080p on RTX GPUs), explicit specular virtual motion handling.
- **Weaknesses:** Requires DirectX12/Vulkan/CUDA compute shaders & engine-specific packed G-buffers (hitT, viewZ, roughness); hand-tuned heuristics still leave blotchiness at 1 spp GI.

### 2.4 NVIDIA DLSS 3.5 Ray Reconstruction & AMD FidelityFX Denoiser
- **DLSS 3.5 Ray Reconstruction:** Replaces hand-tuned spatial/temporal denoisers + upscalers with a unified proprietary neural network trained on massive RTX path-traced datasets. Best-in-class real-time reflection/GI sharpness, but completely closed-source and hardware-locked.
- **AMD FidelityFX Denoiser:** Open-source HLSL/Compute spatial-temporal reflection and shadow denoisers targeting cross-vendor real-time GPUs (again shader-pipeline-bound, not standalone Python/HDR offline sequence filters).

#### Running Ray Reconstruction on the archived sequences

Select `DLSS-RR-Archive` to run NVIDIA's NGX CUDA Ray Reconstruction feature at the archive's native resolution (DLAA mode). The benchmark passes linear HDR color, world-space shading normals, linear camera Z, diffuse albedo, roughness, unjittered camera matrices, and backward pixel motion. NGX estimates exposure from the input. Each sequence starts with fresh temporal history. [NVIDIA CUDA integration](https://github.com/NVIDIA/optix-subd/blob/main/denoiserDlss.cu) · [NVIDIA guide buffer conventions](https://github.com/nvpro-samples/vk_denoise_dlssrr#dlss-rr-input-textures)

The 16 test archives use independently sampled radiance and pixel-center guides. The adapter reports zero global projection jitter. It estimates the missing specular albedo using a neutral dielectric Fresnel term (`F0 = 0.04`), the view angle and roughness. This approximation loses material-specific reflection color and intensity, particularly on metals. The archives also lack secondary specular hit distances and reflected-object motion. Report the method name with scores so these limitations are visible.

We tested the specular approximation on the first 32 frames of Kinetic Mirror Gallery at 1 spp, during the camera hold. We kept the archived rays, motion, roughness, depth, camera and NGX settings fixed. On the three aluminum mirrors only, we replaced the neutral proxy with directional reflectance computed by integrating the scene's Mitsuba rough-conductor BSDF at each mirror roughness and interpolating by view angle. The near-normal aluminum reflectance was about 0.92, compared with 0.04 for the proxy. Against the 1,024-spp reference, mean absolute log-RGB error on the mirror pixels was 0.16454 for noisy input, 0.01651 for archive RR and 0.01727 for RR with the aluminum guide. This tests one guide on one camera hold. Reflected motion and secondary hit distance were absent in both RR runs. The standard videos use the archive proxy throughout.

The RTX 3090 checkout uses driver `620.85.02`, its bundled `libnvidia-ngx-builtin-dlssd.so.310.9.0`, and the default NGX model preset. The optional module links against the CUDA driver and the Linux x86-64 NGX static stub. To reproduce the build, place the SDK's `include/` and `lib/Linux_x86_64/libnvsdk_ngx.a` under `third_party/dlss_rr_sdk/` or specify `--sdk`. Together they occupy less than 1 MiB. The project environment supplies the Python, pybind11 and CUDA headers on the server. [Pinned NVIDIA DLSS SDK revision](https://github.com/NVIDIA/DLSS/tree/9981c6350dc58c0ce21f024fd65e31e851c31689)

```bash
.venv/bin/python scripts/build_dlss_rr.py
PYTHONPATH=. .venv/bin/python scripts/run_benchmarks.py \
  --methods DLSS-RR-Archive Noisy --only 04_glossy_specular_reflections \
  --spps 1 4 --no-cache --out-dir results/dlss_rr_archive
```

This command reads the source archives and writes the evaluator's CSV and JSON to the selected output directory. Frame time includes guide preparation, NGX setup amortized over the sequence, host/device transfers and reconstruction. On the full 120-frame glossy-reflections sequence, HDR-FLIP fell from 0.4720 to 0.1374 at 1 spp and from 0.3061 to 0.1079 at 4 spp. [Recorded RR and noisy-input metrics](../results/dlss_rr_archive/baseline_benchmark.csv)

---

## 3. Academic SOTA Landscape (2017–2026)

### 3.1 Classical Spatio-Temporal Baselines
- **SVGF — Spatiotemporal Variance-Guided Filtering (Schied et al., HPG 2017):** Demodulates diffuse albedo, warps previous frame color & first/second luminance moments via motion vectors, rejects disocclusions using depth + normal + instance ID, accumulates via EMA ($\alpha = \max(\alpha_{\min}, 1/N)$), estimates spatial+temporal variance, and applies a 5-level edge-stopping à-trous wavelet filter.
  - *Strengths:* Very fast, mathematically transparent, sharp static geometry.
  - *Failure Modes:* Severe **temporal lag / shadow ghosting** when lights/shadows move on static surfaces ($\text{MV} = 0$); over-blurring at disocclusions ($N=1$); destroys un-demodulated specular highlights.
- **A-SVGF — Gradient Estimation for Real-Time Adaptive Temporal Filtering (Schied et al., HPG 2018):** Computes temporal shading gradients on sparse/reused samples to detect non-geometric illumination changes (moving lights/shadows) and adaptively raises $\alpha$ (flushing stale history).
  - *Strengths:* Dramatically cuts moving-light shadow ghosting compared to SVGF.
  - *Failure Modes:* Higher residual variance / flicker when gradients are noisy at 1 spp; imperfect gradient estimation when both camera and lights move.
- **BMFR — Blockwise Multi-Order Feature Regression (Koskela et al., CGF 2019):** Fits per-block linear models from G-buffer features to noisy radiance with temporal accumulation. Very fast, but shows blocking artifacts and struggles with non-linear specular/caustics.

### 3.2 Recurrent & Kernel-Predicting Neural Denoisers
- **RAE — Interactive Reconstruction using a Recurrent Denoising Autoencoder (Chaitanya et al., SIGGRAPH 2017):** First recurrent U-Net with multi-scale temporal feedback loops for 1-spp MC sequences. Demonstrated temporal stability without explicit MV, though blurry under fast motion without warping.
- **KPCN — Kernel-Predicting Convolutional Networks (Bako et al., SIGGRAPH 2017):** Predicts per-pixel spatial filtering weights applied to diffuse (albedo-demodulated) and specular streams separately rather than regressing RGB directly—guaranteeing energy conservation and avoiding color shifts.
- **NTASD — Neural Temporal Adaptive Sampling and Denoising (Hasselgren et al., EGSR 2020):** Jointly predicts adaptive sampling maps and spatio-temporal denoising kernels using motion-warped recurrent states.
- **Interactive Monte Carlo Denoising using Affinity of Neural Features (Işık et al., SIGGRAPH 2021):** Extracts deep per-pixel feature embeddings and derives spatially-varying filtering affinities inside a recurrent pipeline; strong structural preservation, though official Adobe weights were not released publicly.
- **AFGSA — Adversarial Feature-Guided Self-Attention (Yu et al., SIGGRAPH 2021)** & **JNDSS (Thomas et al., 2022):** Introduce non-local self-attention and joint neural denoising + supersampling.
- **Weight-Sharing KPCN (EGSR):** Reduces kernel-prediction parameter/memory overhead via weight sharing across channels/scales.

### 3.3 Recent Frontier (2023–2026)
- **NPPD — Neural Partitioning Pyramids for Denoising Monte Carlo Renderings (Bálint et al., SIGGRAPH 2023 / CGF & `noisebase`, 2023–2024):** State-of-the-art open-source academic temporal neural denoiser with **official pretrained weights and `Noisebase` dataset**. Encodes per-sample G-buffers + radiance into a compact 32-ch feature, predicts multi-scale **partitioning weights** (splitting noisy radiance into $K=5$ frequency/variance strata filtered by separate 5×5 splat pyramids and upscaled), plus learned temporal blend gates $t_\lambda$ and $t_\mu$ on motion-warped history!
  - *Strengths:* Pure PyTorch, handles multi-scale fireflies & low-SPP GI cleanly, explicit temporal residual loss (`two_step_loss`), pre-trained checkpoints available.
  - *Limitations:* Trained on Noisebase's specific `log(1 + 1/d)` depth, camera-space normal, and diffuse-only G-buffer parameterization; can struggle with out-of-distribution specular parallax, zero-MV lighting shifts, and heavy 1-spp temporal jitter (it was trained primarily at 2–32 spp).
- **DenoisingMamba (2024–2025):** Replaces quadratic self-attention with linear-complexity multi-directional State Space Models (Mamba) to capture long-range GI structure at lower memory cost. Requires CUDA Mamba kernels and operates spatially unless extended.
- **StatMC / StatER (Sakai et al., SIGGRAPH Asia 2024 & 2025):** Statistical approach to MC denoising extending `pbrt-v3` with sample-statistic tracking (`StatPathIntegrator`) and a CUDA denoising backend (awarded Graphics Replicability Stamp).
- **Diffusion MC Denoisers (Vavilala et al., 2024+):** Fine-tunes latent/pixel diffusion models conditioned on G-buffers for extreme 1-spp photorealism; still too slow for interactive sequences and hard to keep temporally lock-stepped.
- **RaNA — Ragged Neighborhood Attention (Zhang et al., SIGGRAPH 2026):** Extends neighborhood attention to semi-structured deep/multi-sample buffers for robust structural reconstruction across spatial-temporal neighborhoods.
- **ReSTIR + Multi-Layer Reservoir Splatting (SIGGRAPH 2025/2026):** Moves temporal reuse *upstream* into path sampling itself (projecting path reservoirs across layers), dramatically reducing raw variance fed into neural denoisers—orthogonal and complementary to Stage 4 denoising.

---

## 4. Comprehensive Comparison Matrix

| Method | Year / Venue | Paradigm | Temporal Mechanism | Required Inputs | Key Strengths | Main Failure Modes | Usable Locally (M4)? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SVGF** | 2017 (HPG) | Analytical Filter | MV warp + moments + EMA | Color, Alb, Nrm, Z, MV, ID | Fast, sharp static geo | **Severe shadow ghosting (MV=0)**, disocclusion blur | **Yes (PyTorch MPS)** |
| **A-SVGF** | 2018 (HPG) | Analytical Filter | MV warp + gradient-adaptive $\alpha$ | Color, Alb, Nrm, Z, MV, ID | Fixes moving-light ghosting | Residual flicker/noise at 1 spp | **Yes (PyTorch MPS)** |
| **OIDN 2.5.1** | 2024–2025 | Spatial U-Net | **None** (per-frame) | HDR Color, Alb, Nrm | Sharpest classic spatial filter (**7–9 ms** C-API) | **Temporal boiling & flicker**, noisy hair | **Yes (CUDA C-API + CLI)** |
| **OIDN 3.0** | 2026 (Preview) | Temporal KPCN | Temporal + 3× supersampling | HDR Color, Aux, MV | Native temporal stability | Not yet released in Homebrew CLI | Preview only |
| **OptiX Temporal** | 2020–2025 (`9.1`) | Recurrent CNN (`TEMPORAL_AOV`) | Recurrent `InternalGuideLayer` + forward flow | Color, Alb, Cam-Nrm, Flow | **9.8 ms/f**, #1 @ 1 spp JOD (**7.467**) | Proprietary, **RTX/CUDA-only**, fog/GI blur | **Yes (RTX 3090 C++ bridge)** |
| **NVIDIA NRD** | 2021–2026 | Analytical Filter | Virtual hitT + MV reprojection | Diffuse/Spec, HitT, Nrm, Rough, MV | Specular parallax handling, <2ms | **DX12/Vulkan/CUDA**, 1-spp GI blotches | No (Shader SDK) |
| **DLSS 3.5 RR** | 2023–2026 | Neural Upscaler/Denoise | Proprietary spatio-temporal | Multi-pass G-buffers + MV | SOTA real-time sharpness | Completely closed, RTX-only | No (RTX-only) |
| **NPPD** | 2023–2024 | Neural Kernel Pyramid | Learned $t_\lambda, t_\mu$ + MV warp | Per-sample Color, Alb, Nrm, Z, MV | SOTA open academic neural temporal | Specular parallax, out-of-dist 1 spp | **Yes (PyTorch + Weights)** |
| **DenoisingMamba** | 2024–2025 | State Space Model | Spatial SSM (cross-scan) | Color, G-buffers | Long-range linear complexity | Heavy training, CUDA Mamba kernels | CUDA kernels |
| **StatMC / StatER** | 2024–2025 | Statistical + CUDA | Sample-stats path integrator | PBRT-v3 StatPathIntegrator | Principled variance statistics | Requires custom PBRT integrator + CUDA | CUDA + PBRT |
| **RaNA / Diffusion** | 2024–2026 | Attention / Diffusion | Neighborhood attn / multi-step | Deep buffers / G-buffers | High perceptual fidelity | Slow / high compute / no public weights | No public weights |

---

## 5. Selected 8-Baseline Suite for Our Benchmark

We benchmark **8 runnable baselines** spanning classical filters, spatial neural, hybrid accumulation, open-source academic neural SOTA, and proprietary NVIDIA production AI:

1. **`OIDN-2.5-High`** (Native `libOpenImageDenoise.so` C-API on RTX 3090 CUDA / CLI fallback): Strongest open spatial neural offline anchor; exposes temporal boiling.
2. **`OIDN-2.5-Fast`** (Fast quality tier): ~5–7 ms/frame interactive spatial neural anchor.
3. **`SVGF`** (PyTorch CUDA/MPS, Schied et al. 2017): Classical analytical spatio-temporal anchor; exposes **moving-light shadow ghosting** and **SSS/disocclusion breakdown**.
4. **`A-SVGF`** (PyTorch CUDA/MPS, Schied et al. 2018): Adaptive gradient anchor; trades ghosting for residual variance & high-RelMSE outlier amplification.
5. **`T-OIDN`** (Motion-compensated variance-clamped temporal accumulation + OIDN 2.5.1 High): Practical hybrid anchor.
6. **`OptiX-Temporal`** (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV` via `optix_bridge.cpp`): Industry-standard NVIDIA RTX recurrent AI temporal denoiser (~10 ms/f).
7. **`NPPD-Small`** (`balintio/nppd` official 15M `ConvUNet`, `small_2_spp` / `small_4_spp`): Fast open-source academic SOTA neural temporal partitioning pyramid (~61 ms/f).
8. **`NPPD-Large`** (`balintio/nppd` official 30M `ConvUNeXt`, `large_8_spp`): Heaviest open-source academic SOTA baseline (~279 ms/f @ 4 spp).

The comparison videos label the spatial OIDN 2.5.1 High output `OIDN-High`. The numerical benchmark also includes `T-OIDN`, this project's motion-compensated accumulation of OIDN 2.5.1 output. Its existing results provide a control for evaluating how much the fine-tune's learned history fusion improves on heuristic accumulation in reflections and fog.

For a future renderer-integrated comparison, NVIDIA NRD's RELAX and REBLUR are strong hand-coded temporal alternatives. Their diffuse/specular evaluation requires separated lighting signals and path hit distances. The saved test archives contain combined radiance and primary-surface depth, so this comparison would require additional render passes. [NRD integration guide](https://github.com/NVIDIA-RTX/NRD)

### Input availability in production renderers

The portability claim concerns the data a compositor receives. The fine-tune consumes a resolved linear HDR beauty image, albedo, normal, depth, roughness and motion vectors. In Cycles, the artist must enable the relevant passes and provide a roughness AOV. Published NPPD processes individual camera samples with a nonlinear feature encoder before averaging the features. At multiple samples per pixel a resolved pixel alone cannot reproduce those features. A renderer integration could encode samples as they are generated. [Blender render passes](https://docs.blender.org/manual/en/latest/render/layers/passes.html) · [NPPD paper, §5.1](https://balint.io/nppd/nppd_paper.pdf#page=5)

| Renderer | Sample access |
|---|---|
| Arnold for Maya | The beauty filter combines subpixel samples into a final pixel. An Arnold filter plug-in can iterate individual camera samples and read auxiliary AOVs before the resolve. [Sample filtering](https://help.autodesk.com/cloudhelp/ENU/AR-Core/files/ac-render-settings/ac-sampling/arnold_user_guide_ac_render_settings_ac_sample_filtering_html.html) · [Filter API](https://help.autodesk.com/cloudhelp/ENU/Arnold-API-REF/group__ai__filters.html) |
| Pixar RenderMan | A sample filter can process shaded samples before pixel filtering. Display filters receive final pixel values. [Sample and display filters](https://renderman.atlassian.net/wiki/spaces/REN28/pages/1390238256/Sample%2Band%2BDisplay%2BFilters) |
| V-Ray for Maya | Standard render elements are image channels. The Sample Rate channel visualizes how many samples contributed to each pixel. [Render elements](https://documentation.chaos.com/space/VMAYA/111738952/Render%20Elements) |

For a Maya-focused presentation, Arnold's standalone Noice is another relevant offline comparator. It reads variance AOVs and can use neighboring frames, including a future frame. An evaluation should report the variance inputs and which frames each method saw. [Arnold Denoiser](https://help.autodesk.com/cloudhelp/ENU/AR-Core/files/ac-denoising/arnold_user_guide_ac_denoising_ac_arnold_denoiser_html.html)

### 5.1 Baseline Input-SPP & Reference-SPP Methodology Notes
- **Target Input Noise Regimes:** `SVGF` & `A-SVGF` are designed explicitly for **`1 spp`**; `NVIDIA OptiX-Temporal` is trained across low-to-multi-spp inputs including QMC/Halton patterns (`1–4+ spp`); `Intel OIDN 2.5` is trained across **`1–1024+ spp`**; and `NPPD` trains dedicated per-SPP checkpoints (`2 / 4 / 8 spp`), which explains why `NPPD-Large` (`large_8_spp`) goes **out-of-distribution at `1 spp`** while remaining competitive at `4 spp`.
- **Target Reference Generation:** Foundational neural denoisers (`KPCN` Bako et al. 2017; `Vogels et al.` 2018) train against a **constant `1024 spp` raw path-traced reference** so uncorrelated residual MC noise stays unbiased without baking spatial filter bias (whereas `Noisebase SampleSet v1` uses OIDN-denoised high-SPP medians). Accordingly, our Stage 4 training dataset adopts a **constant `1024 spp` `multijitter` QMC raw reference** plus both **`samples_8spp`** (independent `1–8 spp` draws) and **`color_4spp_qmc`** (`2×2` stratified `4-spp` QMC).
