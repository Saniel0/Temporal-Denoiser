# DaND

**Temporal denoising for path-traced animation at one sample per pixel.**

[![Midnight Medusae at one sample per pixel. The noisy input, OIDN-High and DaND reconstruct the same moving jellyfish.](docs/media/dand.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)

**[▶ Watch the 15-second comparison](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)** &nbsp; · &nbsp; [DaND architecture](#dand-architecture) &nbsp; · &nbsp; [Rill](#rill) &nbsp; · &nbsp; [Run locally](#run-a-model)

*Midnight Medusae · 1 spp.* Follow the fine pink strands below the large bell. DaND removes much of the dark speckling that survives OIDN-High. On this shot, [quiet regions](rill/docs/playback.md) showed **50% less unexplained variation than OIDN-High** and **21% less than OptiX Temporal**. DLSS Ray Reconstruction (RR) was slightly steadier.

DaND combines a spatial denoiser with a learned memory of previous frames. Its **4.30 million parameters** fit in an **8.2 MiB** FP16 checkpoint. At native 1080p and 4 spp on an RTX 3090, DaND took **46.31 ms** per frame and DaND-fast took **7.84 ms** with TensorRT FP16.

## DaND in motion

### Moving hair at 1 spp

[![Frame 70 of Moving Hair. OIDN-High and ReLAX leave grain across the hair. OptiX and DaND preserve a smoother band of light around the parting.](docs/media/hair.png)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4)

*Frame 70 · identical 352 × 324 crops. The hair sequence starts at 0:05 in the [comparison video](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/dand.mp4).*

Look at the highlights on either side of the parting. DaND suppresses the bright flecks visible in OptiX and ReLAX, though it also softens some individual hairs. Across the shot, its quiet-region error was **1.70** against **1.90** for OptiX and **3.31** for ReLAX. RR scored **1.36**. Lower is better.

### Stability and changing light

[![Chromatic Lightwell during the first lighting transition. DaND, DLSS RR and the 1,024-spp reference at half speed.](docs/media/relight.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4)

*Chromatic Lightwell · 1 spp · first 59 frames at half speed. [Play the full shot at 24 fps](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4).*

**RR is steadier overall. DaND follows this light change sooner.** Before the camera moves, the light shifts from amber toward cyan. Watch the warm reflection on the ball and the color behind the frosted glass. At frame 32 the reference has already lost most of its amber cast.

![Matched frame 32 crops of OptiX, DLSS RR, DaND and the reference. The ball and glass remain warmer in OptiX and RR.](docs/media/light.png)

At 1 spp the best match to the reference was **three frames behind for DaND** and **five for RR**. DaND's error in the eight-frame color change was **25% lower**. At 4 spp both delays were three frames, and DaND's change error was 19.6% lower. This test measures one transition in Lightwell.

Across all 16 scenes, DaND had lower average variation in quiet regions than A-SVGF, OIDN-High, NPPD-Small and ReLAX at both sample counts. The OptiX comparison was close. OptiX led at 1 spp and DaND led at 4 spp.

<details>
<summary><strong>See the 16-scene stability scores and measurement method</strong></summary>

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

</details>

## DaND architecture

DaND remembers **two images**. Accumulated radiance gives the network more ray samples to work with. The previous denoised image gives it a clean result to reuse. Two separate decisions control how much new light to admit and how much of the previous image to show.

![DaND reprojects its eleven-channel history. A temporal U-Net controls accumulation and filters. An OIDN spatial U-Net processes accumulated color. A learned head fuses the two estimates and gates reuse of the previous output.](docs/media/dand.svg)

1. **Find the same surface.** Backward motion vectors locate the previous pixel. DaND checks depth, surface normals and image bounds, then learns a correction of up to six pixels per axis. This helps when a reflection moves differently from the surface carrying it.
2. **Accumulate and filter.** A temporal U-Net reads 21 features, including exposure-normalized log radiance, material and geometry cues, and history. The encoder widens from 24 to 40, 64 and 96 channels. Its decoder controls accumulation and predicts local 3 × 3 filters at four scales.
3. **Reconstruct and blend.** A second U-Net adapted from Intel Open Image Denoise (OIDN) receives accumulated HDR color, albedo and normals. A small fusion network combines this result with the filtered estimate and controls reuse of the previous clean RGB. The next frame gets both RGB images, a normal, log depth and age, for 11 channels in total.

### Where the parameters go

![DaND has 4,299,902 parameters. The OIDN spatial U-Net accounts for 3,848,387 and the temporal network and fusion account for 451,515.](docs/media/parameters.svg)

The **spatial U-Net holds 89.5%** of DaND's weights. Its five encoder stages grow from 64 to 256 channels. The decoder brings features back to full resolution through four skip connections. The temporal network, motion correction, filtering and fusion share the remaining **10.5%**.

Of the 11,379 parameters outside the encoders and decoders in the temporal branch, 2,494 predict filters and gates, 578 refine motion and 8,307 blend the predictions. These counts include biases. The paired fine-tune trained both U-Nets together using two independently sampled versions of the same motion.

[Temporal model](temporal_denoiser/model/temporal_filter.py) · [OIDN adaptation](temporal_denoiser/model/spatial_prior.py) · [Spatial branch licenses](temporal_denoiser/model/licenses/) · [Paired fine-tuning](temporal_denoiser/docs/05_paired_temporal_experiment.md)

### DaND-fast and measured latency

**DaND-fast keeps the 3.85-million-parameter spatial architecture.** It runs that U-Net at 640 × 360 for a 1920 × 1080 frame, processing one ninth as many pixels. A smaller temporal path keeps reprojection, detail reconstruction and history at full resolution. This saves considerable time but can soften reflections.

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

**Glint runs in 3.93 ms at native 1080p** with 176,899 parameters on an RTX 3090 using TensorRT FP16. Rill keeps a full-resolution color history even in its fastest models. This helps the narrow edges of the rings survive as they cross in front of the mirror.

[![Kinetic Mirror Gallery at one sample per pixel. DaND, Rill Glint and DLSS RR side by side.](docs/media/mirror.webp)](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4)

*Mirror Gallery · 1 spp.* Watch the reflection behind the gold ring. Glint recovers the inner arc, though its edges shimmer more than DaND's or RR's. The fastest finalist still exceeds the original 3 ms target.

**Watch the full 1-spp comparisons** &nbsp; [Mirror Gallery](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/rings.mp4) · [Lightwell](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/lightwell.mp4) · [Lantern Alley](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/alley.mp4) · [Midnight Medusae](https://github.com/Saniel0/Temporal-Denoiser/raw/refs/heads/master/docs/media/medusae.mp4)

Each five-second video shows NRD ReLAX, RR, DaND and the 1,024-spp reference above Glint, Lattice, Wick and Fresco. The panels are 512 × 512 at 24 fps.

### Which Rill model to choose

![Four aligned 384 × 324 crops from a native 1080p render of Midnight Medusae. Glint, Lattice, Gauze and Wick reconstruct the thin filaments differently.](docs/media/filaments.png)

*Midnight Medusae · native 1080p · frame 79.* Compare the crossing strands on the left of each crop and the light around the pink folds.

- **[Glint](results/weights/rill/glint.pt) · 3.93 ms** is the starting point for interactive use. It learns from the slower Fresco during training. At inference it runs alone, with six channels of history. Fine strands can merge into the background.
- **[Lattice](results/weights/rill/lattice.pt) · 5.07 ms** is the stronger choice for moving contours and frosted glass. It learns a scalar identifier for each surface and stores five extra statistics. When a history lookup lands between two surfaces, the network can estimate the color belonging to the current one. On the moving rings, central contrast rose from 0.525 to 0.625 over Glint, with slightly more edge jitter.
- **[Gauze](results/weights/rill/gauze.pt) · 8.87 ms** favors quieter walls and gradual lighting changes. **[Wick](results/weights/rill/wick.pt) · 8.88 ms** uses the same network with six additional training sequences of glowing curves. Wick separates more filaments and neon strokes, at the cost of more visible grain nearby.

### How Rill spends its frame budget

![Rill processes current color and reprojected history in parallel local and context convolutions. Gated RGB updates become the next state before the final material adjustment.](docs/media/rill.svg)

The six [Surf-family CNNs](rill/surf.py) share an exposure scale between current and previous RGB. A local 3 × 3 path works at every input pixel. A wider context network estimates lighting. The two paths together decide how much history to keep per color channel. Rill saves the updated RGB **before** adding a final material correction, so that correction never feeds back into the next frame.

![Internal feature resolutions and measured latency. Glint and Lattice start context at one third of the width and height. Gauze, Wick and Atrium start at full size. Fresco stays at full size throughout.](docs/media/context.svg)

Glint devotes **172,232 of its 176,899 parameters** to the context encoder and decoder. The lighting branch uses 2,640, the local path 1,160 and the material correction 867. Lattice adds just eight parameters for its [surface identifier](rill/correspondence.py), but carries 11 channels of history instead of six.

Glint and Lattice start the context encoder with stride three. Gauze and Wick keep its outer layers at full resolution and reduce their width from Atrium's 32 channels to 16. **Fresco** uses dilated convolutions at full resolution throughout. It has exactly as many parameters as Glint and takes **6.6 times as long**. Both Fresco and Atrium exceed the 10 ms deployment budget.

<details>
<summary><strong>All six finalists · native 1080p timing and parameter counts</strong></summary>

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

Each call starts with empty history. For live rendering, [pass state forward one frame at a time](rill/README.md#run-a-model). Reset history at a camera cut or resolution change. The [DaND](temporal_denoiser/inference.py) and [Rill](rill/inference.py) adapters accept **THWC** arrays, with scalar passes in **THW** order.

| Pass | Channels | Convention |
|---|---:|---|
| `color` | 3 | Scene-linear HDR Combined, averaged at the requested sample count |
| `albedo` | 3 | Diffuse reflectance. Zero is valid for mirrors, glass and misses |
| `normal` | 3 | World-space shading normal |
| `depth` | 1 | Linear depth in renderer units |
| `roughness` | 1 | First-hit material roughness |
| `motion_vectors` | 2 | Backward displacement in pixels, ordered dx then dy. Add it to the current pixel center to find the previous location |

See the [Cycles adapter and pass conventions](docs/ARCHITECTURE_AND_HANDOFF.md) for coordinate systems, missing surfaces and conversion from Blender.

## Reproduce the results

1. **View the published clips.** [docs/media](docs/media/) includes the DaND comparison reel, four multi-model clips, three animations and three matched screenshots. The full [DaND](rill/results/dand.js) and [Rill](rill/results/screening.js) collections contain 84 source videos on the compute server. See the [screening room](rill/release.md#view-the-results) for playback.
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
