# DaND and Rill

**Temporal denoising for path-traced animation from as little as one sample per pixel.** Each model reconstructs a full-resolution HDR image using the current render passes and a small set of images carried forward from the previous frame.

[![Kinetic Mirror Gallery at one sample per pixel. DaND, Rill Glint and DLSS Ray Reconstruction side by side.](docs/media/mirror.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4)

**Kinetic Mirror Gallery · 1 spp** &nbsp; Watch the gold ring cross the turquoise one, then follow their edges in the reflection. The preview shows every other frame at 12 fps, preserving motion speed.

[Mirror Gallery](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4) · [Chromatic Lightwell](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4) · [Lantern Alley](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/alley.mp4) · [Midnight Medusae](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/medusae.mp4)

Each MP4 shows the full five seconds at 24 fps. Compare NRD ReLAX, DLSS Ray Reconstruction (RR), DaND and the 1,024-spp reference above Glint, Lattice, Wick and Fresco. Each panel is 512 × 512.

**DaND** pairs a temporal network with a spatial U-Net adapted from Intel Open Image Denoise (OIDN). Its 4.30 million parameters fit in an 8.2 MiB FP16 checkpoint. At 1080p on an RTX 3090 it takes **46.31 ms** per frame. It keeps static surfaces quiet while following rapid changes in illumination. On Lightwell at 1 spp, its error tracking changes in light was **25% lower than RR’s**. RR was steadier in quiet regions.

**Rill** targets interactive rendering. **Glint** takes **3.93 ms** on the same GPU. It keeps RGB history at every pixel and runs most of the context network on smaller feature maps. The timings are FP16 TensorRT medians from different tests, detailed below.

[Run a model](#run-a-model) · [DaND](#dand) · [Rill](#rill) · [Image quality](#image-quality-in-motion) · [Datasets](#datasets) · [Reproduce the comparisons](rill/release.md)

## Choose a model

| If you need… | Start with | What you trade |
|---|---|---|
| Stable lighting and a quick response to changes | [DaND](temporal_denoiser/) | A full-resolution spatial network dominates cost |
| An accelerated version of that pipeline | [DaND-fast](temporal_denoiser/runs/fast02/) | Finer reflections and response to lighting changes can suffer |
| A fast 1-spp baseline with full-resolution history | [Glint](results/weights/rill/glint.pt) | Fine neon strokes and translucent strands can merge |
| More contrast at moving edges and frosted glass | [Lattice](results/weights/rill/lattice.pt) | More frame-to-frame variation than Glint |
| Quiet walls during rapid lighting changes | [Gauze](results/weights/rill/gauze.pt) | More lighting lag and softer glass |
| Thin luminous geometry | [Wick](results/weights/rill/wick.pt) | Better separation of small bright lines, more visible grain |

Start with **Glint** for interactive use. Its eager PyTorch FP16 median reached 8.29 ms on the slower of two clips. The six selected Rill models all exceed the original 3 ms target. The [full budget comparison](rill/shortlist.md) includes faster, softer experiments. Moving silhouettes and persistent fine detail remain behind DLSS Ray Reconstruction.

## Run a model

Both families use standard PyTorch operations. Inference requires only averaged linear HDR color and five renderer guides. It runs one frame at a time without future frames, individual ray samples or a vendor denoising runtime.

From the repository root with Python 3.13 and [uv](https://docs.astral.sh/uv/), verify the released weights before preparing a dataset. The checks use synthetic tensors and work without the renderer assets.

```bash
uv sync --frozen
source .venv/bin/activate
python -m rill.corpus --weights
python -m rill.check results/weights/rill/glint.pt --device cpu
python -m temporal_denoiser.scripts.verify_stage4 --device cpu --weights results/weights/temporal_finetuned.ckpt
```

For a clip already in memory, pass a dictionary of NumPy arrays to either adapter. A call to `denoise_sequence` starts with empty history. For a live renderer, keep the state on the same device as the inputs. Clear it at a camera cut or resolution change.

```python
import torch

from rill.model import load

net = load("results/weights/rill/glint.pt", device="cuda", half=True)
history = None
with torch.inference_mode():
    for rgb, albedo, normal, depth, roughness, flow in render_passes:
        if history is None:
            history = net.empty_state(rgb)
        denoised, history = net(rgb, albedo, normal, depth, roughness, flow, history)
```

The example expects FP32 renderer passes in **NCHW** order. Use FP32 weights on CPU by omitting `half=True`. The [Rill adapter](rill/inference.py) and [DaND adapter](temporal_denoiser/inference.py) take the same six sequence fields in **THWC** order, with scalar passes stored as **THW**.

| Pass | Channels | Convention |
|---|---:|---|
| `color` | 3 | Scene-linear HDR Combined, averaged at the requested sample count |
| `albedo` | 3 | Diffuse reflectance. Zero is valid for mirrors, glass and misses |
| `normal` | 3 | World-space shading normal |
| `depth` | 1 | Linear depth in renderer units |
| `roughness` | 1 | First-hit material roughness |
| `motion_vectors` | 2 | Backward displacement in pixels, ordered dx then dy. Add it to the current pixel center to find the previous location |

See the [Cycles adapter and pass conventions](docs/ARCHITECTURE_AND_HANDOFF.md) for coordinate systems, missing surfaces and conversion from Blender.

## DaND

DaND maintains two estimates of the same scene. One accumulates noisy radiance over time. The other stores the previous denoised output. Keeping both lets the model decide separately how much evidence to integrate and how much of a previously clean image to reuse.

![DaND reprojects accumulated radiance and clean RGB. A temporal U-Net controls accumulation and multiscale filters. A separate OIDN branch processes the accumulated color. A learned head fuses both estimates and reuses the previous output.](docs/media/dand.svg)

### How it reconstructs a frame

1. **Find the previous surface.** Reproject the 11-channel state containing accumulated RGB, denoised RGB, a normal, log depth and age. Bounds, depth and normal agreement limit history reuse. The temporal network can refine the projected position by up to six pixels per axis. This helps where first-hit flow misses apparent motion in a reflection.
2. **Estimate the lighting.** A 21-channel feature tensor combines exposure-normalized log radiance, a reflectance-compensated view, geometry and history. The encoder uses 24, 40, 64 and 96 channels. Its decoder predicts an accumulation gate, material compensation and local 3 × 3 filters. Reconstruction mixes the filtered estimates from one-eighth scale back to the full pixel grid.
3. **Fuse two spatial predictions.** A [PyTorch spatial U-Net](temporal_denoiser/model/spatial_prior.py) adapted from Intel Open Image Denoise processes accumulated HDR, albedo and normals. A fusion head compares that prediction with the multiscale estimate and reprojected output, then predicts spatial mixing, gain and temporal reuse. The next frame receives the updated state with age capped at 32.

[Temporal filter source](temporal_denoiser/model/temporal_filter.py) · [Spatial branch licenses](temporal_denoiser/model/licenses/) · [Training stages](temporal_denoiser/docs/04_model_and_training.md)

The first stage selected the [base checkpoint](results/weights/temporal_base.ckpt) at step 2,750. The [paired fine-tune](temporal_denoiser/docs/05_paired_temporal_experiment.md) trained all 4,299,902 parameters with two independent noisy realizations of the same motion. Reference-relative changes over multiple frames penalize flicker without asking the network to freeze genuine lighting changes. Update 2,800 of 3,600 produced the best validation score, 0.964516 relative to the frozen parent at 1.0. [Final checkpoint](results/weights/temporal_finetuned.ckpt) · [FP16 release](temporal_denoiser/runs/precision01/fp16.pt)

### Stability and changing light

[![DaND, DLSS RR and the 1,024-spp reference during Lightwell’s first color transition, played at half speed.](docs/media/relight.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4)

*Lightwell at half speed, frames 0–58. Each denoiser gets one sample per pixel.*

In [Chromatic Lightwell](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4), watch the colored light behind the frosted glass before the camera starts moving. At 1 spp, DaND followed the reference with an estimated **three-frame delay**, compared with **five frames for RR**. Its mean error in the eight-frame color change was 6.63 versus 8.83 for RR. At 4 spp both delays were three frames, with errors of 5.45 and 6.78 respectively.

Across 16 scenes, DaND had less residual variation in quiet regions than A-SVGF, OIDN-High, NPPD-Small and ReLAX at both sample counts. It was also steadier than OptiX-Temporal on Lightwell at both sample counts. The overall comparison with OptiX was close, with OptiX ahead at 1 spp and DaND ahead at 4 spp. RR had the lowest average variation.

| Quiet-region change error ↓ | 1 spp | 4 spp |
|---|---:|---:|
| A-SVGF | 3.393 | 2.214 |
| OIDN-High | 3.784 | 2.648 |
| NPPD-Small | 2.394 | 1.779 |
| NRD ReLAX | 2.094 | 1.871 |
| OptiX-Temporal | 1.931 | 1.690 |
| **DaND** | **1.981** | **1.642** |
| DLSS RR | 1.584 | 1.490 |

These measurements use decoded, tone-mapped comparison videos. The table shows how much the four-frame RGB change differs from the reference in quiet 8 × 8 blocks, in 8-bit display units, with equal weight per scene. Compression and blur can affect the ranking. [Method and limits](rill/docs/playback.md) · [Per-scene scores](rill/results/playback_metrics.csv)

### DaND-fast and measured latency

[DaND-fast](temporal_denoiser/model/fast_temporal.py) moves the expensive spatial prior to **640 × 360** for a 1920 × 1080 input. It retains full-resolution reprojection, detail reconstruction and the 11-channel state. This changes where the network spends its work while keeping nearly four million weights.

| RTX 3090 at 1080p, 4 spp | Parameters | TensorRT FP16 median | p95 | Eager median |
|---|---:|---:|---:|---:|
| DaND | 4,299,902 | 46.31 ms | 49.36 ms | 109.79 ms |
| [DaND-fast](temporal_denoiser/runs/fast02/fp16.pt) | 3,857,777 | 7.84 ms | 8.19 ms | 17.11 ms |

The [interleaved timing run](temporal_denoiser/runs/fast02/README.md#native-1920--1080-latency) used 96 measured frames per model from one native clip at a 250 W limit. DaND's eager figure comes from the earlier run. In a separate [matched 1-spp comparison](temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times), DaND-fast took 7.45–7.62 ms median and native DLSS RR took 9.32–9.74 ms on Mirror Gallery and Lightwell.

On the [historical six-scene evaluation](temporal_denoiser/runs/fast02/quality.csv), mean HDR-FLIP across 1 and 4 spp rose from 0.13665 to 0.14107 with the faster model. The average hides a reversal. At 1 spp the student scored 2.4% lower, while at 4 spp it scored 10.4% higher. Lower HDR-FLIP is better. These scores predate the test-scene corrections described below.

## Rill

The six finalists use the [Surf family of recurrent CNNs](rill/surf.py). The design keeps RGB history and the local image path at the input resolution. A separate context path can work on a smaller grid. This lets a thin wire or the edge of a moving ring retain its own history even when the network uses a much wider neighborhood to estimate lighting.

![Rill processes current color and reprojected history in parallel local and context convolutions. Gated RGB updates become the next state before the final material adjustment.](docs/media/rill.svg)

### How the finalists differ

![Feature map sizes and timings for all six Rill models. Glint and Lattice start at one third of each input dimension. Gauze, Wick and Atrium start at full size. Fresco stays at full size throughout.](docs/media/context.svg)

**Glint and Lattice** use a stride-three context entrance alongside the native path. Current and old RGB share one frame exposure. The network sees log color, diffuse reflectance, normals, depth, roughness, a history hint and depth mismatch. It predicts a candidate in HDR, a gate for the current sample, three color-specific history gates and a learned scalar for the next frame. The standard six-channel state holds RGB, log depth, coverage and that scalar. A final learned adjustment restores local material contrast after writing history.

Glint learns from the slower Fresco teacher during training. Inference uses only Glint. Lattice adds a [learned scalar surface key](rill/correspondence.py) and stores its first and second moments plus its product with RGB. The resulting 11-channel state lets the model estimate color conditional on the current surface when bilinear reprojection straddles a boundary. This improves central edge contrast at the cost of more shimmer.

**Gauze and Wick** descend from Linen, a narrower version of Atrium. Both use a delayed lighting target and stronger supervision for stability and contrast. Wick also draws examples from six new sequences of self-lit curves. Its better separation of neon tubes comes with higher noise on nearby walls. The two models have the same architecture and parameter count.

**Atrium and Fresco** test the cost of keeping more layers at native resolution. Atrium keeps the outer analysis and synthesis layers at full resolution while reducing the inner context. Fresco uses stride-one convolutions throughout, with dilation to widen the receptive field. Both exceed the 10 ms deployment limit. Fresco is useful as a motion reference and training teacher. Its parameter count is identical to Glint's.

### Native 1080p performance at 1 spp

| Model and measurement | Parameters | History channels | TensorRT FP16 median | p95 | Eager FP16 median |
|---|---:|---:|---:|---:|---:|
| [Glint](rill/results/glint/deployment.json) | 176,899 | 6 | 3.93 ms | 3.995 ms | 8.29 ms |
| [Lattice](rill/results/lattice/deployment.json) | 176,907 | 11 | 5.07 ms | 5.11 ms | 10.31 ms |
| [Gauze](rill/results/gauze/deployment.json) | 145,043 | 6 | 8.87 ms | 9.01 ms | 18.73 ms |
| [Wick](rill/results/wick/deployment.json) | 145,043 | 6 | 8.88 ms | 9.03 ms | 18.77 ms |
| [Atrium](rill/results/atrium/deployment.json) | 176,899 | 6 | 12.03 ms | 12.24 ms | 24.23 ms |
| [Fresco](rill/results/fresco/deployment.json) | 176,899 | 6 | 25.88 ms | 26.86 ms | 58.86 ms |

Each column reports the larger of the two per-scene values for Mirror Gallery and Lightwell. The [timing harness](rill/benchmark.py) measures 40 repetitions of 12 frames per scene after warm-up, with inputs resident on the RTX 3090. It includes the recurrent update. Rendering, application integration and host transfers are outside the measurement. The DaND and Rill tables use different timing windows. The published numbers do not establish INT8 performance or latency on other hardware.

[Release weights and checksums](results/weights/rill/selection.json) · [Full timing and quality table](rill/results/by_budget.csv) · [Architecture experiments](rill/docs/capacity.md) · [All 75 candidates](rill/experiments.md)

## Image quality in motion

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

## Datasets

[Mitsuba 3](src/rendering/renderer.py) generates the ray samples, guides and high-sample references. Training and test assets are disjoint. The test suite has informed architectural decisions through repeated inspection. Validation sequences select checkpoint updates. A fresh blind suite would be needed for an unbiased final ranking.

| Collection | Sequences | Frame size and length | Purpose |
|---|---:|---|---|
| [Main training archive](src/rendering/train_generator.py) | 286 original + [6 luminous](rill/datasets/luminous.py) | 384 × 384, 32 frames | 270 training and 22 validation sequences. Eight independent paths, a 4-spp QMC image and a 1,024-spp reference |
| [Faceted glass](rill/datasets/facets.py) and [rigid motion](rill/datasets/rigid_clips.py) | 20 each | 128 × 128, 32 frames | 16 training and 4 validation clips per supplement |
| [Full test suite](src/rendering/scenarios.py) | 16 | 512 × 512, 120 frames at 24 fps | Independent low-spp samples, 1,024-spp references and challenging motion, scattering, reflections, hair and [dynamic lighting](src/rendering/lighting_scenes.py) |

The [dataset inventory](rill/results/dataset_manifest.json) records seeds, splits, guide versions, archive signatures and source asset hashes. [Training repairs](rill/docs/repair.md) preserved the sampled color and reference. Seven [test scenes](rill/docs/archives.md) required new captures because geometry or lighting was wrong. The [corrected 1-spp table](rill/results/repaired/latest.csv) contains 16 scenes × 77 methods. The [earlier eight-baseline evaluation](docs/03_dataset_and_benchmark_design.md) covers 14 scenes and retains its original capture IDs.

## Comparisons and reproduction

Open the [release guide](rill/release.md) for setup, training replay, the movie launcher and the comparison layouts. The repository includes model weights, source, numerical results and scene definitions. Four comparison videos and two animated previews are in [docs/media](docs/media/). The full 84-video collection, render archives, source assets and vendor SDKs remain on the compute server. The [standard DaND comparisons](rill/results/dand.js) cover both 1 and 4 spp. The [Rill collection](rill/results/screening.js) contains 16 full 1-spp clips plus four native-detail comparisons.

| Where to look | Contents |
|---|---|
| [DaND](temporal_denoiser/) | Models, Cycles integration, training history and [fast student](temporal_denoiser/runs/fast02/) |
| [Rill](rill/) | Models, training recipes, studies, reports and screeners |
| [Renderer](src/rendering/) and [baselines](src/baselines/) | Scene factories, path sampling, guides and comparison adapters |
| [Results](results/README.md) | Published weights, historical benchmarks and video locations |
| [Research log](docs/04_rill_research_log.md) | Decisions, failed experiments and data corrections |
| [Setup and conventions](docs/ARCHITECTURE_AND_HANDOFF.md) | Renderer schema, coordinates and integration notes |
