# DaND

**DaND builds on Intel’s spatial denoiser, Open Image Denoise (OIDN), to keep path-traced HDR animation stable across frames.** We trained DaND on **1–12 samples per pixel (spp)**, fine-tuning OIDN’s pretrained weights alongside a new temporal network. With one averaged color image and five standard render passes, DaND delivers temporal stability competitive with state-of-the-art denoisers.

[![15-second comparison at one sample per pixel. NPPD-Small, OptiX Temporal, DaND and DLSS Ray Reconstruction on Mirror Gallery, Lightwell and Moving Hair.](docs/media/comparison.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)

**[▶ Full-resolution MP4 · 15 s · 24 fps](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)** &nbsp; · &nbsp; Mirror Gallery 0:00 &nbsp; · &nbsp; Lightwell 0:05 &nbsp; · &nbsp; Moving Hair 0:10

**DaND beat NPPD-Small on [quiet-region stability](rill/docs/playback.md) in 14 of 16 scenes** at both 1 and 4 spp. The academic baseline has [15.6 million parameters](docs/03_dataset_and_benchmark_design.md), compared with **4.30 million** for DaND. At 1080p and 4 spp on our [RTX 3090 test system](#benchmark-system), [DaND took 80.36 ms](temporal_denoiser/runs/fp16_speed01/README.md) in optimized FP16 PyTorch, compared with [148.87–152.74 ms for NPPD-Small](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) in mixed-precision PyTorch. [TensorRT FP16 brought DaND down to 46.31 ms](#dand-fast-and-measured-latency). These runs used different frame windows.

[Stability](#stability-and-changing-light) · [Motion](#dand-in-motion) · [Architecture and inputs](#dand-architecture) · [Training and loss](#how-dand-was-trained) · [Rill](#rill) · [Benchmark system](#benchmark-system) · [Run locally](#run-a-model)

## Stability and changing light

### Chromatic Lightwell

Watch the amber tint fade from the ball and frosted glass as the light turns cyan. **DLSS Ray Reconstruction (RR) is steadier overall. DaND follows this light change sooner at 1 spp.** Both comparisons show the same camera hold at half speed, with the 1,024-spp reference on the right.

**1 spp** &nbsp; · &nbsp; NPPD-Small, OptiX Temporal, DaND, DLSS RR, reference

![Lightwell at 1 spp. NPPD-Small, OptiX Temporal, DaND, DLSS RR and the reference, frames 0 through 58.](docs/media/relight.webp)

**4 spp** &nbsp; · &nbsp; Same frames, cameras and panel order

![Lightwell at 4 spp. NPPD-Small, OptiX Temporal, DaND, DLSS RR and the reference, frames 0 through 58.](docs/media/relight4.webp)

DaND’s error tracking the eight-frame color change was **25% lower than RR’s at 1 spp** and **19.6% lower at 4 spp**. At 4 spp they had the same estimated delay, but DaND tracked more of the color change. NPPD-Small responded fastest and showed more variation in quiet regions.

| Method | 1 spp change error ↓ | Delay | 4 spp change error ↓ | Delay |
|---|---:|---:|---:|---:|
| NPPD-Small | 5.41 | 1 frame | 4.10 | 1 frame |
| OptiX Temporal | 8.23 | 4 frames | 7.85 | 4 frames |
| **DaND** | **6.63** | **3 frames** | **5.45** | **3 frames** |
| DLSS RR | 8.83 | 5 frames | 6.78 | 3 frames |

<details>
<summary>Pause at frame 32 to compare the reflections and glass</summary>

**1 spp**

![At 1 spp the ball and frosted panel remain warmer in OptiX and RR than in the reference.](docs/media/light.png)

**4 spp**

![At 4 spp DaND is closer to the neutral reflection on the ball. NPPD-Small has already lost most of the warm tint.](docs/media/light4.png)

These are matching 352 × 324 crops from the original comparisons. The [lighting measurements](rill/docs/playback.md#chromatic-lightwell-during-the-camera-hold) cover one transition. Delay is measured in scene frames, independently of GPU latency.

</details>

### Volumetric fog and god rays

![Moving shafts of light in fog at 1 spp. The same view rendered with NPPD-Small, OptiX Temporal, DaND and DLSS RR.](docs/media/fog.webp)

*1 spp · full five-second shot.* Follow the light across the columns, then watch the darker fog beside the block. The light moves even where surface motion gives the network little guidance. DaND and RR were almost tied on [quiet-region change error](rill/results/playback_metrics.csv) here, at **2.916 and 2.913** respectively. NPPD-Small scored 3.084 and OptiX scored 3.095. Lower is better.

<details>
<summary><strong>All 16 scenes · stability scores and measurement method</strong></summary>

| Quiet-region change error ↓ | 1 spp | 4 spp |
|---|---:|---:|
| NPPD-Small | 2.394 | 1.779 |
| OptiX Temporal | 1.931 | 1.690 |
| **DaND** | **1.981** | **1.642** |
| DLSS RR | 1.584 | 1.490 |

DaND had lower error than NPPD-Small on 14 of 16 scenes at each sample count. OptiX led DaND slightly at 1 spp and DaND led slightly at 4 spp. RR had the lowest average error at both sample counts.

Each method receives one ray per pixel for the 1-spp comparison. NPPD-Small uses the authors' nearest available checkpoint, `small_2_spp`, trained at 2 spp. The 4-spp comparison uses `small_4_spp`. [NPPD configuration and guide checks](docs/03_dataset_and_benchmark_design.md)

These measurements use decoded, tone-mapped comparison videos. The table shows how much the four-frame RGB change differs from the reference in quiet 8 × 8 blocks, in 8-bit display units, with equal weight per scene. Compression and blur can affect the ranking. [Method and limits](rill/docs/playback.md) · [Per-scene scores](rill/results/playback_metrics.csv)

</details>

### From OIDN-High to DaND

![Volumetric Fog and God Rays at 1 spp. Noisy input, OIDN-High and DaND reconstruct the same five seconds.](docs/media/oidn.webp)

*The same fog shot as above, now with the noisy input and OIDN-High.* Watch the grain between the shafts of light and the shaded side of the block.

Intel Open Image Denoise (OIDN) filters each frame independently. DaND adapts its spatial U-Net, feeds it accumulated light and trains it jointly with a temporal network. In the fog shot, quiet-region error fell from **4.25 to 2.92**, a **31% reduction**. Across all 16 scenes at 1 spp, it fell from **3.78 to 1.98**, a **48% reduction**. The comparison includes both temporal processing and retraining.

## DaND in motion

### Midnight Medusae

![Midnight Medusae at 1 spp. NPPD-Small, OptiX Temporal, DaND and DLSS RR on the same frames.](docs/media/dand.webp)

*1 spp.* Follow the pink folds and the thin strands below the large bell. On this shot DaND showed **21% less variation in quiet regions** than either NPPD-Small or OptiX. RR was slightly steadier and kept the finest strands more distinct.

### Moving hair at 1 spp

[![Moving Hair frame 70. NPPD-Small, OptiX Temporal, DaND and DLSS RR show the same highlights around the parting.](docs/media/hair.png)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)

*Frame 70 · matched 352 × 324 crops. Moving Hair starts at 0:10 in the [comparison video](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4).*

DaND smooths the bright flecks near the parting, though it also softens some individual hairs. Across this shot, [quiet-region change error](rill/docs/playback.md) was **1.70** for DaND, **1.96** for NPPD-Small and **1.90** for OptiX. RR was the most stable at **1.36**. Lower is better.

## DaND architecture

DaND remembers **two images**. Accumulated radiance gives the network more ray samples to work with. The previous denoised image gives it a clean result to reuse. Two separate decisions control how much new light to admit and how much of the previous image to show.

![DaND reprojects its eleven-channel history. A temporal U-Net controls accumulation and filters. An OIDN spatial U-Net processes accumulated color. A learned head fuses the two estimates and gates reuse of the previous output.](docs/media/dand.svg)

1. **Find the same surface.** Backward motion vectors locate the previous pixel. DaND checks depth, surface normals and image bounds, then learns a correction of up to six pixels per axis. This helps when a reflection moves differently from the surface carrying it.
2. **Accumulate and filter.** A temporal U-Net reads 21 features, including exposure-normalized log radiance, material and geometry cues, and history. The encoder widens from 24 to 40, 64 and 96 channels. Its decoder controls accumulation and predicts local 3 × 3 filters at four scales.
3. **Reconstruct and blend.** A second U-Net adapted from OIDN receives accumulated HDR color, albedo and normals. A small fusion network combines this result with the filtered estimate and controls reuse of the previous clean RGB. The next frame gets both RGB images, a normal, log depth and age, for 11 channels in total.

**DaND fine-tunes the pretrained OIDN weights in both phases.** The spatial U-Net learns to clean up accumulated radiance while the temporal branch learns what to keep from earlier frames. To preserve OIDN’s spatial detail, we set its learning rate to **1/50 of the temporal rate** during [initial training](temporal_denoiser/scripts/train_stage4.py) and **1/25** during [paired fine-tuning](temporal_denoiser/scripts/train_full_temporal.py).

### What the renderer supplies

**DaND only needs the final averaged HDR image and five guides.** At 4 spp, NPPD's [sample encoder](src/baselines/nppd_wrapper.py) reads all four ray colors separately. DaND reads their average, the same Combined pass a renderer can already export. The input layout stays fixed from 1 to 12 spp. No sample count, individual ray paths, reference image or previous clean frame is required from the renderer.

The [sequence adapter](temporal_denoiser/inference.py) accepts NumPy arrays and packs each frame into **13 float32 channels** in the order below. `T` counts frames, `H` rows and `W` columns. The origin is at the top left. Array indices and channel ranges start at zero.

| Channels | Field | Array shape | Values and convention |
|---|---|---|---|
| 0–2 | `color` | `[T,H,W,3]` | Averaged scene-linear HDR RGB. Nonnegative, before exposure, tone mapping or display gamma |
| 3–5 | `albedo` | `[T,H,W,3]` | Linear diffuse RGB reflectance in [0, 1]. Zero is valid for mirrors, glass and misses |
| 6–8 | `normal` | `[T,H,W,3]` | World-space shading normal, signed unit XYZ. Zero on a miss |
| 9 | `depth` | `[T,H,W]` | Positive linear camera-space Z in scene units. The renderer uses 10,000 for a miss |
| 10 | `roughness` | `[T,H,W]` | First-hit material roughness in [0, 1], supplied as a scalar AOV |
| 11–12 | `motion_vectors` | `[T,H,W,2]` | Backward flow in pixels, ordered `dx, dy`. Positive X goes right, positive Y goes down |

For a live renderer, pass **`[B,13,H,W]`** to the model and carry its **`[B,11,H,W]`** state between calls. At pixel `(x,y)`, read history at `(x + 0.5 + dx, y + 0.5 + dy)`. The [Cycles adapter](temporal_denoiser/data/cycles.py) converts the camera-space normal, flips the vector Y component and handles bottom-up buffers. Reset history at a cut or resolution change.

<details>
<summary>How 13 renderer channels become 21 temporal features</summary>

DaND uses flow to sample the previous state. It computes a frame exposure from luminance, then uses that same scale for current and past radiance. The [temporal encoder](temporal_denoiser/model/temporal_filter.py) receives six channels of current log RGB with and without guarded albedo division, eight channels of albedo, normal, scaled log depth and roughness, six channels of warped log RGB from both histories, and one validity channel. The last channel combines image bounds, depth agreement, normal agreement and history age. Guarded division leaves channels with negligible diffuse reflectance alone.

</details>

### Where the parameters go

![DaND has 4,299,902 parameters. The OIDN spatial U-Net accounts for 3,848,387 and the temporal network and fusion account for 451,515.](docs/media/parameters.svg)

The **spatial U-Net holds 89.5%** of DaND's weights. Its five encoder stages grow from 64 to 256 channels. The decoder brings features back to full resolution through four skip connections. The temporal network, motion correction, filtering and fusion share the remaining **10.5%**.

Of the 11,379 parameters outside the encoders and decoders in the temporal branch, 2,494 predict filters and gates, 578 refine motion and 8,307 blend the predictions. These counts include biases.

[Temporal model](temporal_denoiser/model/temporal_filter.py) · [OIDN adaptation](temporal_denoiser/model/spatial_prior.py) · [Spatial branch licenses](temporal_denoiser/model/licenses/) · [Paired fine-tuning](temporal_denoiser/docs/05_paired_temporal_experiment.md)

### How DaND was trained

**Phase 1 · Learn to reconstruct a sequence.** The [base model](results/weights/temporal_base.ckpt) combined a temporal network with a pretrained OIDN spatial U-Net. Both branches learned from 16-frame crops against 1,024-spp references. The [sampler](temporal_denoiser/data/training_clips.py) drew **1, 2, 3, 4, 6, 8 and 12 spp**, favoring 1 and 4. The 12-spp input combined eight independent rays with a separately seeded four-sample render.

The [first loss](temporal_denoiser/model/training_loss.py) measured log-RGB and relative radiance errors, differences in spatial gradients, motion-compensated changes and short-term flicker. It compared changes against the reference so a real lighting change could survive. Validation selected update **2,750**.

**Phase 2 · Make the result agree across noise draws.** For the same camera path, geometry and reference, the trainer made two noisy versions of each low-sample clip. Each ran through the same network with its own history. If a lamp moved, both predictions had to follow it. If a bright speck appeared in only one input, the pair loss discouraged it from showing up in either reconstruction.

The [full-model fine-tune](temporal_denoiser/scripts/train_full_temporal.py) compared both **patch colors** and **how those colors changed over 1, 4 and 8 frames**. This let the network learn which changes persisted across independent samples. Only training needs paired renders. Inference still sees a single average per frame.

![Across 22 validation clips, paired training reduced disagreement on temporal changes by 19.64% at 1 spp and 17.80% at 4 spp. Single-frame log-RGB error increased by 0.74% and 0.35%.](docs/media/paired.svg)

At the selected [update 2,800 of 3,600](temporal_denoiser/runs/full_temporal01/validation.jsonl), disagreement on temporal changes fell **19.6% at 1 spp** and **17.8% at 4 spp** relative to the frozen base model. Single-frame log-RGB error rose by **0.74% and 0.35%** respectively. The measurements cover the full second stage, including its revised reference losses.

<details>
<summary>Loss terms, coefficients and training schedule</summary>

Both stages use one luminance scale derived from the first reference frame for the entire clip. The main error is the signed difference between predicted and reference log RGB after scaling. This preserves relative changes in brightness across frames.

| Loss term | Phase 1 | Phase 2 |
|---|---:|---:|
| Mean absolute log-RGB error | 1.00 | 1.00 |
| Relative radiance error | 0.50 | 0.50 |
| Horizontal and vertical gradient error | 0.14 | 0.18 |
| Motion-compensated change error | 0.35 | 0.30 |
| Screen-space second difference of the error | 0.10 | — |
| Mean patch color error | — | 0.35 |
| Patch change error at 1 / 4 / 8 frames | — | 0.75 / 0.50 / 0.35 |
| Disagreement between the two predicted patch colors | — | 0.55 |
| Disagreement between their temporal changes, averaged over the three intervals | — | 0.80 |

After two warm-up frames, the patch losses average signed error in 4 × 4 and 16 × 16 blocks. Pair terms compare the two predictions on the same patch at the same time and compare the differences between their respective changes. The 1–4 spp pairs use disjoint ray draws or a separately seeded 4-spp image. Single-view 8- and 12-spp examples skip the pair losses.

Both phases used AdamW. The same schedule multiplier applied to both branches within each phase.

| Training phase | Temporal and fusion learning rate | OIDN learning rate | OIDN share of temporal rate |
|---|---:|---:|---:|
| 1 · Sequence reconstruction | 0.00025 | 0.000005 | 2% |
| 2 · Paired fine-tuning | 0.00010 | 0.000004 | 4% |

These are the configured rates before warm-up and decay. All 38 weight and bias tensors in the OIDN branch changed between initialization and the selected base checkpoint, and again between the base and final checkpoints.

Validation used two noise draws on each of 22 fixed clips at 1 and 4 spp. The selection score fell from 1.0 to 0.964516.

[Phase 1 settings](temporal_denoiser/runs/long01/config.json) · [Phase 2 settings](temporal_denoiser/runs/full_temporal01/config.json) · [Training and validation protocol](temporal_denoiser/docs/05_paired_temporal_experiment.md#full-temporal-fine-tune)

</details>

### DaND-fast and measured latency

**DaND-fast cuts the median from 46.31 ms to 7.84 ms** at 1080p on the [250 W RTX 3090](#benchmark-system). The tradeoff is easiest to see on soft materials and thin moving edges.

[![DaND, DaND-fast and the 1,024-spp reference. Translucent objects at 1 spp, then thin bars against a checkerboard at 4 spp.](docs/media/fast.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/fast.mp4)

**[▶ Watch at 24 fps · 10 seconds](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/fast.mp4)** &nbsp; · &nbsp; DaND on the left, DaND-fast in the middle, reference on the right.

- **0:00 · Subsurface scattering · 1 spp.** Look for bright speckles on the colored spheres and the softer wing outline in DaND-fast. Its quiet-region change error was **28% higher** than DaND’s.
- **0:05 · Thin geometry · 4 spp.** Follow the vertical bars against the checkerboard. DaND-fast blurs their edges and the checks behind them. Its quiet-region change error was **24% higher**.

These shots highlight failure cases. Across the [16-scene suite](rill/results/playback_metrics.csv), DaND had lower quiet-region error in **12 of 16 scenes at 1 spp** and **13 at 4 spp**. Use DaND-fast when the frame budget is tight and these artifacts are tolerable.

**Where the speedup comes from.** DaND-fast keeps the 3.85-million-parameter spatial U-Net but runs it at **640 × 360** for a 1920 × 1080 frame. That is one ninth of the input pixels. It still stores two full-resolution RGB histories. A smaller [reconstruction network](temporal_denoiser/model/fast_temporal.py) uses a local 3 × 3 estimate, material contrast and a learned history gate to restore detail. Fine features that disappear during averaging can be difficult to recover.

**How it learned.** The [student](temporal_denoiser/runs/fast02/README.md#training-and-temporal-stability) trained on paired 1–4 spp clips with the phase-two loss above. On one draw, it also learned to match the frozen DaND model’s log RGB and spatial gradients. Validation selected update 792 of 1,056. The student’s error tracking eight-frame changes was **73.4% higher** than the teacher’s on validation, even though its two noise draws agreed slightly better.

| RTX 3090 at 1080p, 4 spp | Parameters | TensorRT FP16 median | p95 | Eager median |
|---|---:|---:|---:|---:|
| DaND | 4,299,902 | 46.31 ms | 49.36 ms | 109.79 ms |
| [DaND-fast](temporal_denoiser/runs/fast02/fp16.pt) | 3,857,777 | 7.84 ms | 8.19 ms | 17.11 ms |

The [interleaved timing run](temporal_denoiser/runs/fast02/README.md#native-1920--1080-latency) used 96 measured frames per model from one native clip at a 250 W limit. DaND's eager figure comes from the earlier run. In a separate [matched 1-spp comparison](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times), DaND-fast took 7.45–7.62 ms median and native DLSS RR took 9.32–9.74 ms on Mirror Gallery and Lightwell.

<details>
<summary>DaND-fast quality across the earlier six-scene benchmark</summary>

On the [historical six-scene evaluation](temporal_denoiser/runs/fast02/quality.csv), mean HDR-FLIP across 1 and 4 spp rose from 0.13665 to 0.14107 with the faster model. The average hides a reversal. At 1 spp the student scored 2.4% lower, while at 4 spp it scored 10.4% higher. Lower HDR-FLIP is better. These scores predate the test-scene corrections described below.

</details>

## Rill

**Glint took 3.93 ms per frame and DLSS Ray Reconstruction took 9.74 ms** at native 1080p and 1 spp on the RTX 3090. At 60 fps, denoising alone would use **24% of the 16.67 ms frame budget with Glint** and **58% with RR**. These figures use each model’s slower scene median.

[![Kinetic Mirror Gallery at one sample per pixel. DaND, Rill Glint and DLSS RR side by side.](docs/media/mirror.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4)

*Mirror Gallery · 1 spp.* Follow the gold ring where it crosses the turquoise ring, then look at the reflected arc. Glint recovers the reflection, but the moving outlines shimmer more than they do with RR.

**RR keeps more moving edges intact.** In the [512 × 512 ring test](rill/docs/edges.md), RR lost **3.4%** of sampled edges, compared with **14.4%** for Glint and **13.2%** for Lattice. For the surviving edges, frame-to-frame position error changed by 0.239 pixels with RR, 0.356 with Glint and 0.369 with Lattice. Lattice recovers more contrast than Glint at **5.07 ms**, with slightly more jitter.

![RTX 3090 native 1080p GPU time per frame and Rill feature resolutions. Glint takes 3.93 ms, Lattice 5.07 ms, Gauze 8.87 ms, Wick 8.88 ms, DLSS RR 9.74 ms, Atrium 12.03 ms and Fresco 25.88 ms.](docs/media/context.svg)

**Where the speed advantage narrows.** Wick takes just **0.86 ms less than RR** and still misses some fine strands. Atrium and Fresco both cost more than RR. Glint and Lattice offer the largest time savings among the six finalists, though neither reaches the original 3 ms target.

The chart compares [Rill in TensorRT FP16](rill/benchmark.py) with [native RR in NVIDIA NGX](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times). Both use 1920 × 1080 input and output on the [same 250 W RTX 3090](#benchmark-system). The benchmarks used different frame windows in Mirror Gallery and Lightwell. These are GPU inference times, excluding rendering and transfers.

**Watch the full 1-spp comparisons** &nbsp; [Mirror Gallery](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4) · [Lightwell](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4) · [Lantern Alley](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/alley.mp4) · [Midnight Medusae](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/medusae.mp4)

Each five-second video shows NRD ReLAX, RR, DaND and the 1,024-spp reference above Glint, Lattice, Wick and Fresco. The panels are 512 × 512 at 24 fps.

### Which Rill model to choose

![Four aligned 384 × 324 crops from a native 1080p render of Midnight Medusae. Glint, Lattice, Gauze and Wick reconstruct the thin filaments differently.](docs/media/filaments.png)

*Midnight Medusae · native 1080p · frame 79.* Compare the crossing strands on the left of each crop and the light around the pink folds.

- **[Glint](results/weights/rill/glint.pt) · 3.93 ms** is the starting point for interactive use. It learns from the slower Fresco during training. At inference it runs alone, with six channels of history. Fine strands can merge into the background.
- **[Lattice](results/weights/rill/lattice.pt) · 5.07 ms** is the stronger choice for moving contours and frosted glass. It learns a scalar identifier for each surface and stores five extra statistics. When a history lookup lands between two surfaces, the network can estimate the color belonging to the current one. On the moving rings, Lattice recovered 0.625 of the reference contrast versus 0.525 for Glint and 0.683 for RR.
- **[Gauze](results/weights/rill/gauze.pt) · 8.87 ms** favors quieter walls and gradual lighting changes. **[Wick](results/weights/rill/wick.pt) · 8.88 ms** uses the same network with six additional training sequences of glowing curves. Wick separates more filaments and neon strokes, at the cost of more visible grain nearby.

### How Rill spends its frame budget

![Rill processes current color and reprojected history in parallel local and context convolutions. Gated RGB updates become the next state before the final material adjustment.](docs/media/rill.svg)

The six [Surf-family CNNs](rill/surf.py) store RGB history at full resolution and use one exposure scale for current and previous RGB. A local 3 × 3 path works at every input pixel. A wider context network estimates lighting. The two paths together decide how much history to keep per color channel. Rill saves the updated RGB **before** adding a final material correction, so that correction never feeds back into the next frame.

Glint devotes **172,232 of its 176,899 parameters** to the context encoder and decoder. The lighting branch uses 2,640, the local path 1,160 and the material correction 867. Lattice adds just eight parameters for its [surface identifier](rill/correspondence.py), but carries 11 channels of history instead of six.

Glint and Lattice start the context encoder with stride three. Gauze and Wick keep its outer layers at full resolution and reduce their width from Atrium's 32 channels to 16. **Fresco** uses dilated convolutions at full resolution throughout. It has exactly as many parameters as Glint and takes **6.6 times as long**. Fresco serves as a teacher during training.

<details>
<summary><strong>Rill and DLSS RR · native 1080p timings and model sizes</strong></summary>

| Model and measurement | Parameters | History channels | GPU median | GPU p95 | Eager FP16 median |
|---|---:|---:|---:|---:|---:|
| [Glint](rill/results/glint/deployment.json) | 176,899 | 6 | 3.93 ms | 3.995 ms | 8.29 ms |
| [Lattice](rill/results/lattice/deployment.json) | 176,907 | 11 | 5.07 ms | 5.11 ms | 10.31 ms |
| [Gauze](rill/results/gauze/deployment.json) | 145,043 | 6 | 8.87 ms | 9.01 ms | 18.73 ms |
| [Wick](rill/results/wick/deployment.json) | 145,043 | 6 | 8.88 ms | 9.03 ms | 18.77 ms |
| [DLSS RR](temporal_denoiser/runs/fast02/native_baselines.csv) | — | — | **9.74 ms** | **9.79 ms** | — |
| [Atrium](rill/results/atrium/deployment.json) | 176,899 | 6 | 12.03 ms | 12.24 ms | 24.23 ms |
| [Fresco](rill/results/fresco/deployment.json) | 176,899 | 6 | 25.88 ms | 26.86 ms | 58.86 ms |

Timing columns use the higher of the two scene values for each statistic. The RTX 3090 ran at a 250 W limit with inputs already on the GPU. The GPU columns cover the model and its recurrent update. Rill uses TensorRT FP16 and RR uses native NGX in DLAA mode. Dashes indicate quantities without a comparable measurement.

| 1 spp GPU median | Mirror Gallery | Lightwell |
|---|---:|---:|
| [Glint](rill/results/glint/deployment.json) | 3.91 ms | 3.93 ms |
| [Lattice](rill/results/lattice/deployment.json) | 5.01 ms | 5.07 ms |
| [DLSS RR](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) | 9.32 ms | 9.74 ms |

The [Rill benchmark](rill/benchmark.py) measures 40 passes of 12 frames per scene after warm-up, giving 480 samples. The [RR benchmark](temporal_denoiser/runs/fast02/native_baselines.py) measures two 16-frame windows three times each. It omits the first four frames of each pass, leaving 72 samples per scene. The RR records use the original scene numbers 15 and 16 for Mirror Gallery and Lightwell. The current suite numbers them 13 and 14. These measurements apply to this GPU and configuration.

[Release weights and checksums](results/weights/rill/selection.json) · [Full timing and quality table](rill/results/by_budget.csv) · [Architecture experiments](rill/docs/capacity.md) · [All 75 candidates](rill/experiments.md)

</details>

<details>
<summary><strong>Moving edges, fine detail and the remaining gap to RR</strong></summary>

How much of a moving edge survives, and how much does its position vary? A model can score well on stability by erasing the difficult edges. The moving-ring diagnostic therefore reports missing steps alongside the position error of the steps that remain visible.

| Method | Central contrast ↑ | Lost edges ↓ | Wander in pixels ↓ | Native glass detail ↑ | Native strand and lace detail ↑ |
|---|---:|---:|---:|---:|---:|
| DLSS RR | 0.683 | 3.4% | 0.239 | 0.850 | 0.687 |
| NRD ReLAX | 0.899 | 11.5% | 0.298 | 0.854 | 0.727 |
| Glint | 0.525 | 14.4% | 0.356 | 0.609 | 0.299 |
| Lattice | 0.625 | 13.2% | 0.369 | 0.649 | 0.337 |
| Gauze | 0.495 | 17.2% | 0.337 | 0.454 | 0.440 |
| Wick | 0.481 | 14.2% | 0.348 | 0.401 | 0.501 |
| Atrium | 0.573 | 19.6% | 0.340 | 0.590 | 0.275 |
| Fresco | 0.551 | 19.0% | 0.327 | 0.655 | 0.284 |

The first three columns use the [512 × 512 long pan](rill/docs/edges.md). The last two measure fine-band transfer at the same native 1080p viewpoint after 12 input frames. Contrast near one means the reference contrast was recovered. Overshoot and noise can inflate it. See [the matched measurements](rill/shortlist.md#what-separates-the-picks) and [filaments separated from glowing lace](rill/docs/strands.md).

The [lighting study](rill/docs/lighting.md) also tested how long earlier evidence survives. After 12 common frames, older independent samples accounted for about 95% of the measured variation in RR, compared with about 1% in Gauze and Wick. That experiment measures sensitivity to earlier inputs. It cannot reveal the learned blend weights. Accepting more lighting delay helped quiet the walls but did little to close the gap in moving edges. [What did not work](rill/lessons.md) · [RR architecture and response probes](rill/docs/rr_study.md)

</details>

## Benchmark system

We measured DaND, DaND-fast, Rill and the native baselines on the same machine. **The RTX 3090 ran with a 250 W board power limit and the Tensor Core FP32 accumulation unlock enabled.** Both settings matter when comparing these timings with a stock card.

| Component | Configuration |
|---|---|
| CPU | One Intel Xeon E5-2699 v3, 18 cores / 36 threads, 2.30 GHz base, up to 3.60 GHz |
| GPU | [NVIDIA GeForce RTX 3090](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/), 24 GiB GDDR6X, **250 W** enforced power limit (350 W default) |
| Tensor Cores | [`gpu_unlock`](https://github.com/Zagitta/gpu-unlock) 2.0.0 active for mixed-precision operations with FP32 accumulation |
| RAM | 128 GiB, four 32 GiB Samsung DDR4-2400 DIMMs running at 2,133 MT/s |
| OS | Arch Linux x86-64, kernel `7.3.7-arch1-1`, NVIDIA driver `620.85.02` |
| Compute software | CUDA Toolkit 13.5.1, PyTorch `2.15.0+cu132` (CUDA 13.2), TensorRT `10.16.1.11` |

The unlock affects Tensor Core throughput when FP16, BF16 or TF32 products accumulate in FP32. Its effect on frame time depends on the kernels each backend uses. We have no stock-card timing for these runs. The models run without the modification.

[Hardware checks and timing protocols](docs/03_dataset_and_benchmark_design.md#benchmark-system) · [DaND and DaND-fast](temporal_denoiser/runs/fast02/README.md#native-1920--1080-latency) · [Native baselines](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) · [Rill](rill/shortlist.md#current-picks-by-time)

## Run a model

DaND and Rill use standard PyTorch operations. Both accept averaged linear HDR color and five renderer guides. Inference is causal and works without the vendor denoisers or access to individual ray samples.

### Verify the release on CPU

From a checkout with Python 3.13 and [uv](https://docs.astral.sh/uv/), run the following in the repository root. These checks use synthetic tensors and the published weights. No scene downloads are required.

```bash
uv sync --frozen
source .venv/bin/activate
python -m temporal_denoiser.scripts.verify_stage4 --device cpu --weights results/weights/temporal_finetuned.ckpt
python -m rill.corpus --weights
python -m rill.check results/weights/rill/glint.pt --device cpu
```

### Denoise a sequence

With a [test archive](#reproduce-the-results) available, this example returns two arrays of scene-linear HDR frames. For your own renderer, replace the loader with a dictionary of NumPy arrays following the table below.

```python
import torch

from src.data.dataset import load_sequence_npz
from temporal_denoiser.inference import Stage4Denoiser
from rill.inference import RillDenoiser

device = "cuda" if torch.cuda.is_available() else "cpu"
sequence = load_sequence_npz("data/test/16_midnight_medusae.npz", spp=1)

dand = Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", device=device)
glint = RillDenoiser("results/weights/rill/glint.pt", device=device, half=device == "cuda")

dand_rgb = dand.denoise_sequence(sequence)
glint_rgb = glint.denoise_sequence(sequence)
```

Each call starts with empty history. Both adapters use the [same input arrays](#what-the-renderer-supplies). For live rendering, [pass state forward one frame at a time](rill/README.md#run-a-model). Reset history at a camera cut or resolution change. See the [rendering conventions](docs/ARCHITECTURE_AND_HANDOFF.md) for Blender integration.

## Reproduce the results

1. **View the published clips.** [docs/media](docs/media/) includes two DaND comparison reels, four multi-model clips, eight animations and four matched screenshots. The full [DaND](rill/results/dand.js) and [Rill](rill/results/screening.js) collections contain 84 source videos on the compute server. See the [screening room](rill/release.md#view-the-results) for playback.
2. **Rebuild the scenes.** The [release guide](rill/release.md#reproduce-the-release) lists the external meshes, HDR environments, scene packages and commands for rendering. Raw archives and vendor SDKs are separate. The original training metadata omitted the reference sampler, so fresh renders can differ from the original captures.
3. **Replay training.** Follow the [DaND base run](temporal_denoiser/docs/04_model_and_training.md#running-the-experiment) and [paired fine-tune](temporal_denoiser/docs/05_paired_temporal_experiment.md), or use the [Rill training scripts](rill/retrain.sh) and [published initializers](results/weights/rill/initializers/selection.json). DaND's base and fine-tuned checkpoints were selected at updates 2,750 and 2,800 respectively.
4. **Compare the outputs.** The [video recipes](rill/release.md#reproduce-the-release) cover baseline inference, rendering and verification. The [playback study](rill/docs/playback.md) reproduces the stability and lighting measurements. [Results by budget](rill/shortlist.md) and [unsuccessful experiments](rill/lessons.md) explain the model choices.

### Datasets

[Mitsuba 3](src/rendering/renderer.py) generates the ray samples, guides and high-sample references. Training and test assets are disjoint. The test suite has informed architectural decisions through repeated inspection. Validation sequences select checkpoint updates. A fresh blind suite would be needed for an unbiased final ranking.

| Collection | Sequences | Frame size and length | Purpose |
|---|---:|---|---|
| [Main training archive](src/rendering/train_generator.py) | 286 original + [6 luminous](rill/datasets/luminous.py) | 384 × 384, 32 frames | 270 training and 22 validation sequences. Eight independent paths, a 4-spp QMC image and a 1,024-spp reference |
| [Faceted glass](rill/datasets/facets.py) and [rigid motion](rill/datasets/rigid_clips.py) | 20 each | 128 × 128, 32 frames | 16 training and 4 validation clips per supplement |
| [Full test suite](src/rendering/scenarios.py) | 16 | 512 × 512, 120 frames at 24 fps | Independent low-spp samples, 1,024-spp references and challenging motion, scattering, reflections, hair and [dynamic lighting](src/rendering/lighting_scenes.py) |

The [dataset inventory](rill/results/dataset_manifest.json) records seeds, splits, guide versions, archive signatures and source asset hashes. [Training repairs](rill/docs/repair.md) preserved the sampled color and reference. Seven [test scenes](rill/docs/archives.md) required new captures because geometry or lighting was wrong. The [corrected 1-spp table](rill/results/repaired/latest.csv) contains 16 scenes × 77 methods. The [earlier eight-baseline evaluation](docs/03_dataset_and_benchmark_design.md) covers 14 scenes and retains its original capture IDs.

| Where to look | Contents |
|---|---|
| [DaND](temporal_denoiser/) | Models, Cycles integration, training history and [fast student](temporal_denoiser/runs/fast02/) |
| [Rill](rill/) | Models, training recipes, studies, reports and screeners |
| [Renderer](src/rendering/) and [baselines](src/baselines/) | Scene factories, path sampling, guides and comparison adapters |
| [Results](results/README.md) | Published weights, historical benchmarks and video locations |
| [Research log](docs/04_rill_research_log.md) | Decisions, failed experiments and data corrections |
| [Setup and conventions](docs/ARCHITECTURE_AND_HANDOFF.md) | Renderer schema, coordinates and integration notes |
