# Stage 1: Project Definition — Temporally Stable Ray-Tracing Neural Denoiser

> **Scope Note (Slide Clarification):** The project overview slide ("6. Temporally stable neural denoiser") contains a copy-paste artifact where bullets from another topic (*"Multi-resolution hash-grid for neural materials"* / *"use multi-resolution hash grid for storing latent textures in neural materials"*) were merged into Project 6's slide. Per user instructions, this project focuses strictly on **temporally stable neural denoising for Monte Carlo ray-traced image sequences** (denoising path-tracing noise, not camera sensor noise).

---

## 1. Problem Statement

Monte Carlo (MC) path tracing solves the rendering equation by stochastically sampling light paths per pixel. At real-time or interactive sample budgets (**1 to 8 samples per pixel, spp**), the resulting linear High Dynamic Range (HDR) radiance estimates suffer from severe **Monte Carlo variance**:

1. **Non-Gaussian, Heavy-Tailed Noise & Fireflies:** Rare high-energy light paths (caustics, glossy-to-small-emitter bounces, BSDF importance-sampling mismatches) produce isolated extreme HDR spikes ("fireflies") orders of magnitude brighter than neighboring pixels.
2. **Spatially Varying, Signal-Dependent Variance:** Diffuse direct shadows, multi-bounce indirect global illumination (GI), glossy reflections, and refractive caustics exhibit vastly different noise statistics and spatial correlations within the same frame.
3. **Zero-Mean Unbiasedness vs. Perceptual Flicker:** Independent per-frame stochastic sampling yields uncorrelated noise realizations across frames $t-1, t, t+1$. Even when a single-frame spatial denoiser (e.g., Intel OIDN 2.x) produces visually clean individual frames, tiny low-frequency residual errors fluctuate unpredictably from frame to frame, causing distracting **temporal boiling, shimmering, and flickering** in animations.
4. **Why Natural Video / Sensor Denoisers Fail:** Camera sensor noise (additive Gaussian + Poisson shot noise in bounded sRGB/raw space) lacks HDR dynamic range, lacks fireflies, and crucially lacks **auxiliary G-buffers** (albedo, shading normals, depth, roughness, motion vectors) emitted for free by ray tracers.

---

## 2. Mathematical Formulation

Given a sequence of $T$ rendered frames at low sample count $S \in \{1, 2, 4, 8\}$ spp:

- **Noisy linear HDR radiance:** $C_t \in \mathbb{R}_{\ge 0}^{H \times W \times 3}$ (or per-sample stream $\{C_{t,s}\}_{s=1}^S$).
- **Auxiliary G-buffers (clean first-hit or sample-averaged):**
  $$G_t = \left(A_t, N_t, Z_t, \rho_t, \mathbf{v}_{t \to t-1}, \text{id}_t\right)$$
  where:
  - $A_t \in [0, 1]^{H \times W \times 3}$ is surface diffuse/base **albedo**,
  - $N_t \in \mathbb{R}^{H \times W \times 3}$ is unit **shading normal**,
  - $Z_t \in \mathbb{R}_{>0}^{H \times W}$ is linear camera-space **depth**,
  - $\rho_t \in [0, 1]^{H \times W}$ is surface **roughness** (and specular/dielectric mask),
  - $\mathbf{v}_{t \to t-1} \in \mathbb{R}^{H \times W \times 2}$ are backward **screen-space motion vectors** (mapping pixel $\mathbf{x}_t$ to its corresponding location $\mathbf{x}_{t-1} = \mathbf{x}_t + \mathbf{v}_{t \to t-1}(\mathbf{x}_t)$ in frame $t-1$),
  - $\text{id}_t \in \mathbb{Z}^{H \times W}$ is geometry/instance ID (for exact disocclusion detection).

Our causal (online) temporal denoiser $f_\theta$ maintains a hidden/recurrent temporal state $H_{t-1}$ and predicts a temporally coherent, physically plausible HDR frame $\hat{I}_t$:

$$\hat{I}_t, H_t = f_\theta\left(C_t, G_t, \mathcal{W}(H_{t-1}, \mathbf{v}_{t \to t-1}), \mathcal{W}(\hat{I}_{t-1}, \mathbf{v}_{t \to t-1})\right)$$

where $\mathcal{W}(\cdot, \mathbf{v}_{t \to t-1})$ denotes motion-compensated backward warping/reprojection from $t-1$ to $t$.

### Core Objective
Minimize a joint **spatial fidelity + perceptual temporal stability** objective relative to the converged high-SPP ground-truth sequence $\{R_t\}_{t=1}^T$:

$$\mathcal{L}(\{\hat{I}_t\}, \{R_t\}) = \underbrace{\mathcal{L}_{\text{spatial}}(\hat{I}_t, R_t)}_{\text{HDR accuracy, detail, energy}} + \lambda_{\text{temp}} \underbrace{\mathcal{L}_{\text{temporal}}(\hat{I}_t, \hat{I}_{t-1}, R_t, R_{t-1}, \mathbf{v}_{t \to t-1})}_{\text{suppress flicker without lag/ghosting}}$$

Crucially, temporal regularization must compare *differences* against the **ground-truth temporal change** $(R_t - \mathcal{W}(R_{t-1}))$ rather than naïvely penalizing $(\hat{I}_t - \mathcal{W}(\hat{I}_{t-1}))$ toward zero—otherwise moving lights, dynamic shadows, and view-dependent specular highlights become smeared across time (**temporal lag / ghosting**).

---

## 3. Fundamental Trade-offs & SOTA Failure Modes

Every temporal ray-tracing denoiser sits inside a three-way tension:

1. **Spatial Blur vs. Residual Noise:** Aggressive spatial filtering removes low-SPP noise but washes out thin geometry, indirect shadow contact, and specular highlights; conservative spatial filtering leaves blotchy residual variance.
2. **Temporal Stability vs. Temporal Lag / Ghosting:** Reusing many past frames (high exponential moving average $\alpha \to 0.05$) suppresses flicker on static scenes, but causes severe **ghosting/lag** whenever illumination changes without surface motion (e.g., moving area lights, moving occluders casting shadows onto static walls) or when surfaces disocclude.
3. **Surface Motion Vectors vs. Light-Transport Motion:** First-hit surface motion vectors $\mathbf{v}_{t \to t-1}$ only track *primary-hit geometry*. They are **wrong or zero** in three critical regimes:
   - **Dynamic lighting / moving shadows on static surfaces:** $\mathbf{v}_{t \to t-1} = \mathbf{0}$, yet shading changes rapidly.
   - **Glossy & mirror specular reflections:** Reflected virtual objects move at a parallax rate determined by hit distance and curvature, *not* the reflector's surface MV.
   - **Refractive caustics & glass:** Transmitted rays bend through moving/curved dielectrics, decoupling shading motion from primary surface motion.
4. **HDR Firefly Clamping vs. Energy Conservation:** Naïve neighborhood clamping or aggressive log-compression removes fireflies at the cost of systematic **darkening bias** in bright caustics and specular peaks.

---

## 4. How We Plan to Solve It & Beat SOTA (Stage 4 Preview)

Rather than attempting to beat closed-source production filters on every metric simultaneously, our goal is to design a **lean, reproducible neural temporal denoiser** that **decisively outperforms existing usable baselines in specific, measurable regimes**:

### Target Scenarios to Beat SOTA
1. **Dynamic Lighting & Moving Shadows (`03_moving_light_shadows`, `05_moving_objects_contact`):** Classical spatio-temporal filters (SVGF) suffer severe shadow ghosting because surface MV = 0, while A-SVGF sacrifices spatial cleanliness to reject history. A learned temporal fusion / kernel-prediction network conditioned on **demodulated irradiance differences + multi-scale feature residuals** can distinguish *true shading change* from *Monte Carlo noise* without manual gradient heuristics.
2. **Fast Disocclusions at Ultra-Low SPP (`02_fast_camera_disocclusion`):** Spatial-only neural denoisers (OIDN 2.5) flicker violently across disocclusion boundaries; SVGF degrades to noisy single-frame spatial blur when history resets ($N=1$). A multi-scale spatial+temporal architecture can smoothly blend reliable spatial priors on newly disoccluded regions while preserving sharp temporal history elsewhere.
3. **Glossy / Specular Parallax (`04_glossy_specular_reflections`):** Separate or roughness-aware **irradiance/specular handling** (or learned confidence gating conditioned on roughness $\rho_t$ and normal/view angle) avoids smearing sharp reflections along diffuse surface motion vectors.
4. **Temporal Stability at OIDN-Grade Spatial Sharpness:** Beat frame-by-frame **OIDN 2.5.1** on temporal metrics (`FovVideoVDP`, `tWarp_gt`, `tFlicker`) while matching or beating OIDN's spatial sharpness (`HDR-FLIP`, `RelMSE`), and simultaneously beating **SVGF / A-SVGF** and **NPPD** on overall spatial+temporal Pareto quality.

---

## 5. Quantitative Success Criteria

To claim genuine improvement over SOTA in Stage 5, our denoiser will be benchmarked on all **14 diverse 120-frame (5s @ 24 fps) test scenarios** (at 1 spp and 4 spp) across two orthogonal axes:

| Axis | Metric | Direction | Meaning |
| :--- | :--- | :--- | :--- |
| **Spatial Accuracy** | `HDR-FLIP` (mean) | $\downarrow$ lower is better | NVIDIA psychovisual HDR perceptual error |
| **Spatial Accuracy** | `LDR-FLIP` (ACES tonemapped) | $\downarrow$ lower is better | Perceptual error under display tonemapping |
| **Spatial Accuracy** | `RelMSE` / `SMAPE` / `Log-L1` | $\downarrow$ lower is better | Linear & log-domain HDR energy accuracy |
| **Spatial Accuracy** | `PSNR` / `SSIM` (tonemapped) | $\uparrow$ higher is better | Classical fidelity & structural similarity |
| **Temporal Quality** | `FovVideoVDP` (JOD) | $\uparrow$ higher is better (max 10) | Spatiotemporal perceptual quality & flicker (@ 24 fps) |
| **Temporal Lag & Flicker** | `tWarp_gt` (motion-warped err) | $\downarrow$ lower is better | Error of $(\hat{I}_t - \mathcal{W}(\hat{I}_{t-1}))$ vs. $(R_t - \mathcal{W}(R_{t-1}))$ |
| **Temporal Lag & Flicker** | `tGrad` / `tFlicker` | $\downarrow$ lower is better | 1st & 2nd order temporal derivative mismatch |
| **Efficiency** | Runtime (`ms/frame` @ 512²) | $\downarrow$ lower is better | Interactive / offline feasibility |

**Success Target for Stage 4–5:**
- Achieve the **lowest `HDR-FLIP` and highest `FovVideoVDP` JOD** overall across the **14-scenario, 120-frame benchmark**, OR sit strictly on the undominated Pareto frontier against all **8 baselines** (`OIDN-2.5-High`, `OIDN-2.5-Fast`, `SVGF`, `A-SVGF`, `T-OIDN`, `OptiX-Temporal`, `NPPD-Small`, `NPPD-Large`).
- Specifically reduce `tWarp_gt` and `tFlicker` by **$\ge 25\%$** vs. `OIDN-2.5-High` while keeping `HDR-FLIP` equal or lower, beat `OptiX-Temporal` on spatial fidelity (`HDR-FLIP` & fine hair/face/specular detail) while matching or exceeding its temporal stability, and reduce `HDR-FLIP` on moving-light / disocclusion / glossy / SSS scenarios vs. `SVGF` / `A-SVGF` / `NPPD`.

---

## 6. Five-Stage Project Roadmap, Mitsuba vs. Blender Choice & Compute Strategy

1. **Stage 1 — Project Definition (Done):** Formal problem specification, trade-offs, metrics, and hypothesis framing.
2. **Stage 2 — Current SOTA Survey (Done):** Exhaustive review of industry & academic denoisers + implementation/integration of **8 runnable baselines** (including NVIDIA `OptiX-Temporal`).
3. **Stage 3 — Datasets & Benchmark Suite (Done):** Mitsuba 3 (`cuda_ad_rgb` on RTX 3090 + `metal_ad_rgb` on Apple M4) generating **14 targeted 120-frame (5s @ 24 fps, unique non-looped motion) `@ 512×512` stress-test sequences** at calibrated `768–2048 spp` references + **11-archetype zero-overlap RTX 3090 training generator** (constant **`1024 spp`** `multijitter` QMC reference + `samples_8spp` + `color_4spp_qmc`) + PyTorch loader + full 252-row baseline benchmark + all 28 24-fps videos (`14 × {1spp, 4spp}`).
4. **Stage 4 — Proposed Architecture & Implementation (Next):** Design, ablate, and train our temporally stable neural denoiser (e.g., confidence-gated recurrent kernel-predicting / hybrid spatio-temporal network using roughness-aware history gating and GT-calibrated temporal loss).
   - **Cross-Platform Constraint (User Requirement):** The Stage 4 model MUST use **100% standard PyTorch operations** (no custom CUDA C++ extensions, no Triton-only ops, no vendor-locked SDKs like OptiX/DLSS) so we can train at full speed on the **NVIDIA RTX 3090 (CUDA)** while running inference seamlessly across **CUDA, Apple Silicon (MPS), AMD ROCm, CPU, and ONNX**.
5. **Stage 5 — Comprehensive Benchmarking (Final):** Head-to-head evaluation against all **8 baselines** across all **14 × 120-frame scenarios**, plus real **Blender Cycles** generalization validation.

### 6.1 Why Mitsuba 3 Instead of Blender for Training & Benchmark Data Generation
1. **Deterministic In-Memory Python/Dr.Jit Control:** Scenes, camera matrices, `bsplinecurve` hair control points (`13_moving_hair_strands`), and G-buffers are mutated directly in GPU memory at zero scene-reload or `.blend` serialization cost.
2. **Exact Analytical Rigid + Non-Rigid Motion Vectors:** `SequenceRenderer` computes sub-pixel (`0.000107 px`) analytical backward MVs for both rigid transforms (`RigidAnimator`) and non-rigid deforming geometry (`custom_prev_pos_fn`), avoiding screen-space heuristics or Cycles rasterized vector-pass quantization bugs.
3. **Flexible Unaveraged & Chunked Reference Sampling:** Extracting 4 independent 1-spp renders (`samples_4spp`, required by `NPPD`) alongside `256`-spp-chunked `float32` high-SPP references (`768–2048 spp`) without wavefront VRAM OOM is trivial in Mitsuba's Python loop.
4. **Lightweight Multi-Platform Execution:** Runs identically on Linux `cuda_ad_rgb` (RTX 3090) and macOS `metal_ad_rgb` (M4) without Blender binary/display dependencies, enabling 11-archetype zero-overlap randomization (`~260–330` sequences × `32` frames, sized to stay completely RAM-resident inside the server's `128 GB` DDR4 page cache) cleanly from Python.

### 6.2 Designing Stage 4 So It Transfers Smoothly to Blender Cycles
Because Mitsuba 3 and Blender Cycles are both physically based Monte Carlo `path`/`volpath` tracers sharing the exact same G-buffer quantities, a Stage 4 denoiser trained on Mitsuba 3 will generalize well to Blender Cycles if we build in five architectural & training safeguards:
1. **Primary Input Must Be Averaged Radiance (`Combined` Pass):** Do *not* make individual unaveraged 1-spp ray streams (`samples_4spp`, as `NPPD` requires) mandatory at inference—Blender Cycles outputs the averaged `Combined` render pass by default. During Stage 4 training we feed averaged `1–8 spp` subsets from `samples_8spp` AND true stratified `multijitter` `4-spp` renders (`color_4spp_qmc`), matching Cycles' PMJ02/Sobol QMC noise spectrum.
2. **Prevent Over-Blurring Clean `16–64+ spp` Renders:** Mix `~10–15%` higher-SPP convex blends (`(1 - λ) * color_8spp + λ * reference`) and occasional clean identity clips during Stage 4 training so offline Cycles renders retain crisp detail.
3. **Scale-Invariant HDR Normalization:** Normalize linear HDR radiance per frame by log-mean/mean luminance (like OIDN and OptiX) so arbitrary Blender Cycles exposure and physical sun/HDRI light scales never shift the network's dynamic range out-of-distribution (our `hdri_outdoor_clutter` training archetype already exposes 6 CC0 Poly Haven EXR HDRIs).
4. **Tiny Cycles Pass Adapter:** Map Cycles compositor/render layers (`Combined`, `Denoising Albedo`, `Denoising Normal`, `Depth`, `Vector`, `Roughness` AOV) cleanly to Stage 4 inputs (flipping `Vector.y` for Cycles' bottom-up OpenGL convention and normalizing shading normals).
5. **Pure-PyTorch / ONNX Runtime + Light Cycles Mixing:** Sticking strictly to standard PyTorch/ONNX ops lets the Stage 4 denoiser drop straight into a Blender Python Compositor add-on or external Cycles post-process across Windows/Linux/macOS, optionally mixing rendered Blender Cycles demo clips during Stage 4 fine-tuning.

### Compute Infrastructure
- **[RTX 3090 compute server](../README.md#benchmark-system)** runs one Xeon E5-2699 v3 (18 cores / 36 threads), 128 GiB DDR4 and a 24 GiB GPU with a 250 W power limit and FP32 accumulation unlock. It handles all scaled rendering (`cuda_ad_rgb`), native OIDN CUDA C-API (`7–9 ms/f`), NVIDIA `OptiX-Temporal` (`10–13 ms/f`), CUDA `FovVideoVDP`, and full Stage 4 multi-frame BPTT training (`TF32: 57.2 TFLOPS`, `FP16: 124.6 TFLOPS`).
- **Apple M4 (16 GB unified memory, `metal_ad_rgb` + PyTorch MPS):** Handles lightweight prototyping and cross-platform inference verification.
