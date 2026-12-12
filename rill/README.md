# Rill

[Using the six finalists](../README.md#rill) · [Running a checkpoint](#run-a-model) · [Results and measurements](results/README.md)

| Directory | Contents |
|---|---|
| [datasets](datasets/) | Capture recipes, projection checks, training repairs and test migrations |
| [training](training/) | Procedural examples, loss terms, distillation and validation for [the trainer](train.py) |
| [studies](studies/) | Diagnostic experiments for edges, motion, lighting, speed and RR |
| [reports](reports/) | Build the tables, preview sheets and plots |
| [docs](docs/) | Detailed records of individual trials and controls |
| [results](results/) | Numerical evidence, model selection and video manifests |

The inference code, release commands and viewers stay at the package root. The package also accepts the earlier short module names used by saved commands.

**[Watch the full sequences and reproduce the release](release.md)** · [Experiment register](experiments.md) · [What failed and why](lessons.md) · [Dataset inventory](results/dataset_manifest.json)

**[Current recommendations by frame budget](shortlist.md)** · [All measured models](results/by_budget.csv) · [Motion inputs](docs/motion_inputs.md) · [Why strands break](docs/strands.md) · [Walls and signs](docs/walls.md) · [Training additions](docs/archives.md#luminous-curves)

[Full-resolution and larger model tests](docs/capacity.md) · [Training archive repair](docs/repair.md) · [Test recapture](docs/archives.md) · [Moving edge profiles](docs/edges.md) · [Lighting and memory viewer](lighting.html) · [Color stability experiments](docs/lighting.md) · [Tracing the installed RR models](docs/rr_study.md) · [Medium-scale contrast](docs/contrast.md)

Start with [Glint and Lattice in motion](compare.html#rims/glint/lattice). Glint runs at 3.91–3.93 ms on the RTX 3090 with a resident FP16 engine at native 1080p. Lattice recovers sharper edges at 5.01–5.07 ms with more shimmer. These are medians. For thin bright geometry, [compare Wick with Gauze](compare.html#wall_middle/wick/gauze). Wick improves separation and adds noise. Gauze is a useful reference for steady walls and slow lighting. Neither resolves glass as well as Glint. The [common 1080p render](results/native_larger/roster.json) compares 60 checkpoints with RR and ReLAX on scenes 13–16.

**[Veil](docs/optics.md)** remains a useful earlier baseline for 1-spp animation. It retains full-resolution history, separates the paving joints and follows the blue reflection in Lantern Alley. At 1080p on the RTX 3090 it takes 3.33–3.41 ms with FP16 TensorRT and 7.09–7.27 ms with eager FP16 PyTorch. These are medians with device-resident inputs. **Reveal** runs at 2.75 ms with the engine if the 3 ms limit is firm. **Silk** reduces random shimmer at the cost of softer rims and stronger reflection trails. Moving edges and translucent highlights remain behind DLSS RR.

[View the comparison locally](compare.html) · [Repaired suite, 77 methods](results/repaired/latest_means.csv) · [Historical captures](results/comparison.csv) · [DLSS RR, FSR and papers](docs/research.md) · [Data audit and training](docs/training.md) · [First 19 models](docs/overnight.md) · [Ten follow-ups](docs/optics.md#training-record) · [Rendered glass and flow repairs](docs/motion.md)

For **Lightwell**, compare [Veil and Lustre at 1080p](compare.html#study14/veil/lustre), then [step through the pan](compare.html#pan/lustre/dlss-rr). Lustre improved the glass outline and reduced mirror trails. It gave up some detail on Medusae. The [first glass study](docs/optics.md#frosted-glass-in-chromatic-lightwell) covers the earlier synthetic examples. The [follow-up](docs/motion.md) uses real path-traced solids. It also documents an animation bug found by checking the training images against the motion vectors.

**Benchmark provenance.** The historical 16-scene comparison CSV uses the original captures. [Seven older animation callbacks](docs/archives.md) required correction. The interactive viewer covers scenes 13–16, which were unaffected. The corrected archive generation and fresh comparisons are separate from all training, validation and historical measurements.

## Run a model

From the repository root, replace `glint` with any name in the [published selection](../results/weights/rill/selection.json). Veil and the latest models were checked on CPU and CUDA. Earlier variants passed an MPS smoke test. The model has no custom kernels, NGX, NRD, or TensorRT dependencies. The optional fixed-size engine on the compute server provides the measured deployment speed. Keep state between frames of one camera sequence and clear it on a cut or resolution change.

```python
import torch
from rill.model import load

net = load("results/weights/rill/glint.pt", device="cuda", half=True)
# Each render pass is an FP32 NCHW tensor already on the device.
history = None
with torch.inference_mode():
    for color, albedo, normal, depth, roughness, flow in render_passes:
        if history is None:
            history = net.empty_state(color)
        rgb, history = net(color, albedo, normal, depth, roughness, flow, history)
```

For CPU or MPS use FP32 weights by leaving out the half argument. For a NumPy sequence use the project adapter. Its timing includes transfers and is separate from the resident GPU measurements.

```python
from rill.inference import RillDenoiser
from src.data.dataset import load_sequence_npz

seq = load_sequence_npz("data/test/14_chromatic_lightwell.npz", spp=1)
rgb = RillDenoiser(
    "results/weights/rill/glint.pt", device="cuda", half=True
).denoise_sequence(seq)
```

For the 3090 build, activate the environment in [training.md](docs/training.md) and substitute the following object for net. The wrapper accepts NCHW tensors and binds the underlying interleaved FP32 passes. Rebuild the engine for a different GPU or TensorRT version.

```python
from temporal_denoiser.runs.hybrid2ms01.native_runtime import TensorRTDenoiser

net = TensorRTDenoiser("rill/work/glint.plan")
```

### Data contract

| Input | Meaning |
|---|---|
| color | Three nonnegative linear Combined HDR channels. Each pixel is an average. No ray stack or sample count is required. |
| albedo | Linear diffuse guide, three channels. Zero is valid for misses, glass and pure conductors. |
| normal | Three world-space shading-normal components. |
| depth | One linear camera-Z channel. The training renderer uses 10,000 for a miss. |
| roughness | One surface-roughness channel in [0,1]. |
| motion_vectors | Two backward screen-space channels in pixels, dx then dy. Positive dx samples farther right in the previous frame. |
| history | FP32, zero at reset. Veil, Lustre and the other Recall derivatives use batch × 6 × H × W except Rim, which adds a seventh channel. Other Surf models use five channels at full resolution. Earlier Rill models use batch × 16 × ceil(H/s) × ceil(W/s). The stride s is 2 for Dense and 3 for Reveal, Fine, Pixel and Trace. |

The output is nonnegative linear RGB and the next state. For Cycles use [cycles_frame](../temporal_denoiser/data/cycles.py) to handle vertical orientation, the vector convention and camera transform. Actual Blender compositor integration and timing remain untested.

## Veil and the Recall architecture

[Veil and Recall](surf.py) share a 176,032-parameter recurrent CNN. A stride-one path reads the current sample, previous RGB, material and geometry at each pixel. A second path uses downsampling by factors of 3, 6 and 12 for context. It also sees linear RGB averaged before log compression, which helps preserve the energy of sparse samples. Both paths contribute to the output at each native pixel. Their [training differences](docs/optics.md#what-changed-in-training) include moving edge supervision, sparse highlights and synthetic transmissive surfaces.

One bilinear warp transports the six full-size channels of RGB, log depth, coverage and a learned scalar. At 1080p a single FP32 history occupies 47.5 MiB. The scalar is added to the coverage input, while the actual coverage is used separately in the history update. The network predicts a replacement color, a direct sample weight and three history weights. This lets it synthesize a signal even at zero-valued samples. The scalar is learned through recurrence without explicit confidence labels. The [memory ablation](docs/overnight.md#final-comparison) shows a small benefit, with limited impact on sharpness.

## Reveal architecture

1. **Separate radiance from its features.** Average RGB in linear space before compressing it. Estimate a frame scale from stabilized geometric-mean luminance. Current and old RGB both use the same scale for log features. The linear state keeps its original units. Depth enters as log(1 + Z). Bounded signed motion and absolute guide changes give the network cues with a manageable range.
2. **Read native pixels before reducing resolution.** A learned 5 × 5 stride-three convolution sees native log RGB, normals, depth and roughness. Adjacent windows overlap. A 16/32/48-channel encoder and decoder combine this with pooled guides, reprojected evidence and four latent channels at three spatial scales. At 1080p the internal grids are 640 × 360, 320 × 180 and 160 × 90.
3. **Transport two kinds of history.** A single bilinear grid sample warps 16 channels at the first grid resolution. They are three linear accumulated RGB values, three normals, log depth, coverage, four learned latent features, three filtered lighting values and mean diffuse albedo. Coverage records valid sampling support including partial border samples. The model predicts separate gates for accumulated samples, filtered lighting and latent updates. A learned 1 × 1 projection adjusts both radiance gates from eight mismatch and motion features. No fixed similarity cutoff or external denoiser decides trust.
4. **Reconstruct at pixel resolution.** Learned softmax weights mix three spatial supports of accumulated RGB. The model predicts color gain and the amount of native diffuse modulation, with a guarded denominator. Interpolated coefficients, nine independent subpixel residuals and a learned direct-evidence weight generate the output. The state stores lighting before native material and detail synthesis. This limits repeated interpolation of the native edges. Small reflected objects can still move independently within a cell.

The architecture uses explicit projection geometry, normalization, pooling, interpolation and an affine output parameterization. Those are fixed inductive biases. All history decisions, support weights and reconstruction coefficients come from the network. The architecture is original, with the published denoising literature informing the use of motion-aligned feedback and multiple spatial scales. The original models use clean simulated targets. Glint also uses the output of our own frozen Fresco network on training crops. No proprietary model weights or vendor outputs enter training.

### Experiments with native detail

Fine widens the stride-three analysis and subpixel decoder. Pixel adds a second path with two stride-one convolutions and a pointwise projection. Dense combines this path with a 960 × 540 recurrent grid. Trace uses the 640 × 360 grid and conditions the stride-one path on the temporal estimate and native albedo. These early variants all reduce history resolution. [Training and transfer details](docs/training.md#additional-native-detail-comparison)

The [Surf family](docs/overnight.md) keeps full-resolution RGB history. Each pixel has independent update gates and a direct local path alongside a strided context encoder. Hybrid adds attention to this context. Compact removes the attention and narrows the native path. Swift tests a larger context stride. Split and Streak add a learned display correction that is kept out of the next frame's memory. See the [stroke test](docs/research.md#connected-strokes-and-memory) for the observation that motivated this change.

Use the checkpoint stem in lower case in the examples above, such as `rill/work/dense.pt` or `rill/work/dense.plan`. Start a new history when switching variants. The compute server stores PyTorch weights and verified fixed-resolution FP32 ONNX exports under `rill/work/`. TensorRT engines are optional. A blank engine timing in the results table means no accepted timing is available. Ripple and Bezel failed the two-clip recurrent parity check. The tracked sources include the training recipes and measurements. Keep a separate copy of the ignored weights if moving to another machine.

## Verification

```bash
python -m unittest rill.test_rill rill.test_release
python -m rill.reports.check_viewer
python -m rill.check results/weights/rill/glint.pt --device cuda
mkdir -p rill/work
python -m rill.check results/weights/rill/glint.pt --height 1080 --width 1920 --export rill/work/glint_1080p.onnx
```

The ONNX graph is FP32, batch one and fixed to the selected dimensions. Re-export it for other sizes. Its seven inputs are the rows above in order. The optional TensorRT build uses the same PyTorch model with FP16 convolutions and an interleaved image layout. The [six published checkpoints](../results/weights/rill/selection.json) ship with the repository. Working checkpoints, engines, exports and the full comparison collection stay on the compute server. See the [release guide](release.md) for reproduction and the GitHub clips.
