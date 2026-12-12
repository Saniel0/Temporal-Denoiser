# Temporal memory, resolved detail and noise

## What the public DLSS RR material establishes

NVIDIA describes the original Ray Reconstruction model as learning when to use spatial and temporal evidence for different ray-traced effects. Training uses offline-rendered examples. The reconstruction combines denoising with upscaling so that useful high-frequency evidence can reach the output. NVIDIA subsequently identified the original backbone as a CNN and explained that local neighborhoods limited its context. The sources give no reproducible layer graph, hidden-state layout, parameter count or native-1080p RTX 3090 timing for that CNN. The 2 ms limit here is a project target. [2023 technical description](https://developer.nvidia.com/blog/generate-groundbreaking-ray-traced-images-with-next-generation-nvidia-dlss) · [NVIDIA Research on the switch from CNNs to transformers](https://research.nvidia.com/labs/adlr/DLSS4/)

NVIDIA's current Streamline guide calls for surface motion and describes supplying reflected motion or specular hit distance for Ray Reconstruction. On a moving mirror image, the reflecting surface and the reflected object can have different screen-space motion. Our archives have first-hit backward flow, camera and geometry guides. They lack reflected-object motion and true secondary hit distance. The experiments below estimate history reliability from available radiance and geometry. Both architectures operate at native output size and require only the existing six averaged renderer passes. [Streamline integration guide](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md)

## Architecture and training

The incoming checkpoint is `noise_core_528.pt`. The control continues the same 41,414-parameter model on the new objective. The 43,242-parameter memory model adds three signed feature channels to its recurrent state. After backward reprojection, the CNN reads these channels, the previous RGB correction, a signed fast-versus-slow luminance difference and the current deviation estimate. Geometric agreement suppresses stale features. A learned gate also feeds a portion of the spatially cleaned radiance into the next slow history. The context and filter weights start from the parent. [Model implementation](temporal_memory.py)

Two larger models can express different illumination at each of the 16 positions inside a 4 × 4 tile. The 45,762-parameter compact model encodes the native RGB samples and predicts per-position gain over an interpolated base. The 45,890-parameter joint model encodes native luminance and normals and predicts per-position brightness before the native albedo correction. A preliminary 96-frame timing screen on native Lightwell at 4 spp measured 2.084 ms and 2.637 ms worst-case synchronized time for full-guide decoders at tile widths four and three, respectively. The matched training study includes both remaining radiance-aware decoders, the memory-only architecture and the control. [Timing screen](memory_architectures.json)

With latitude to exceed 2 ms for a visible improvement, the follow-up includes the full-guide 4 × 4 decoder and three models with a stride-one 3 × 3 convolution at every output pixel. The first uses current native luminance and normals for spatial reconstruction. The second additionally reprojects full-resolution luminance and depth with each pixel's own backward flow. The third reprojects full RGB and depth, reads native normals, roughness and depth, and learns to combine measured RGB with the filtered base. Full-resolution history is packed into channels by a lossless permutation and restored before bilinear motion sampling. All three keep a coarse branch for longer-range context. The prior DaND native student study also found large differences between boundary fidelity and mean HDR-FLIP. [Prior DaND measurements](../fast_native02/README.md) · [Native implementation](temporal_memory.py)

Each model receives the same 12,672 windows over 792 updates, using the existing 264 training sequences. Each update contains 16 independently augmented clips with two noisy views apiece. Spatial reorientation adjusts the guides and motion vectors consistently. The objectives include independent-seed disagreement, reference-relative grain and mottling, signed edge contrast, under-recovered contrast and motion-aligned error over short and long intervals. Roughly 35% of clips receive a soft local lighting change at a random time. Both noisy views and the reference receive the same change. The training targets are the archived 1,024-spp renders. [Objective and training](temporal_detail.py) · [Crop and sampling code](noise.py)

Validation uses 32-frame histories on 22 held-out sequences at both 1 and 4 spp, including disjoint ray sets at each sample count. Checkpoint selection combines noise (52%) and detail (48%). For each sample count, both components must improve over the incoming checkpoint. Guards allow up to 3.5% more error on genuinely changing patches and 4% more error on disocclusions. HDR-FLIP is recorded as a secondary test outcome. These weights and thresholds are experimental choices. The follow-up reports the full native timing distributions and admits modest overruns when matched visual comparisons favor the slower model. [Validation](memory_validation.json)

## What “native” means in these experiments

All candidates accept a full H × W frame and return H × W RGB in one call. A 192 × 192 panel in the 1080p sheets is a pixel-for-pixel crop from the full model output. At 1920 × 1080, the tiled models maintain 480 × 270 state and their wider-context convolution uses a 240 × 135 feature map. The mixed-resolution models add learned 1920 × 1080 feature maps and, in two variants, native history. The fully native model uses stride one throughout. Its 10 history planes and every spatial feature map retain H × W. Its exposure calculation reduces the frame to a scalar.

The fully native pilot learns from scratch. It reprojects RGB, geometry and two learned features at each pixel. Depth and normal agreement, history age and a local illumination-change estimate control reuse. Native box filters slide one pixel at a time. Two stride-one convolutions, including one dilated convolution, predict spatial blend weights, RGB correction and recurrent feedback. The model has 1,412 parameters. Learnable parameter count and spatial workload differ substantially when all features run at native resolution. [Fully native filter](full_native.py)

The 384 × 384 training renders support variable-size convolutional inference. The all-native pilot samples 96-, 112- and 128-pixel spatial windows and 12- or 16-frame histories from the two stored render windows for each of the 264 training scenes. Crops preserve the original pixel sampling, guides and flow units. The two noisy views, training orientation and exposure vary between updates. This pilot uses smaller crops and a separate training schedule from the matched four-model runs. Changes in apparent geometry size, motion in pixels, exposure statistics and available context make evaluation on real 1080p renders important. [Training code](full_native_train.py)

## Reading the comparisons

Flat-region mottle measures error between 4- and 16-pixel scales, weighted towards smooth reference patches. Independent-seed noise measures how much the output changes when the input uses a disjoint set of rays with identical scene and motion. The four rays per test pixel permit this check at 1 spp. Strong-edge error measures signed gradient error at strong reference edges. Contrast transfer is the projection onto the reference gradient, where 1 is full transfer. Two additional test measures project the output luminance onto the reference in the bands between an original image and its 3-pixel box average, and between its 3- and 7-pixel box averages. These measure image-band fidelity against a finite-sample reference. Quiet and changing patch drift measure differences from the reference change along 4-, 8- and 12-frame trajectories. A separate reveal metric covers newly exposed surfaces. The archived ReLAX control runs NVIDIA NRD's RELAX_DIFFUSE on the available Combined signal. DaND is the full-size validation-selected FP16 checkpoint. [Noise measures](noise.py) · [Edge measures](sharpness.py) · [Motion measures](boiling.py) · [NRD archive adapter](../../../src/baselines/nrd_relax.py)


## The tiled comparison

Held-out values below are means over 22 sequences. Each cell gives 1 / 4 spp. The matched control isolates the training objective, the memory model adds learned reprojected features, and the compact decoder also uses native RGB to predict within-cell detail.

| Checkpoint | Independent-seed noise ↓ | Flat mottle ↓ | Edge contrast transfer → 1 | Changing-patch error ↓ |
|---|---:|---:|---:|---:|
| Incoming hybrid | .0214 / .0130 | .0242 / .0197 | .463 / .484 | .0616 / .0476 |
| Matched control, 792 | .0214 / .0131 | .0239 / .0196 | .566 / .590 | .0570 / .0425 |
| Memory only, 792 | .0200 / .0128 | .0235 / .0194 | .562 / .591 | .0583 / .0418 |
| Compact decoder, 792 | .0188 / .0121 | .0236 / .0197 | .558 / .588 | .0611 / .0448 |
| Joint decoder, 396 | .0214 / .0138 | .0250 / .0204 | .543 / .570 | .0601 / .0430 |

The new loss alone raised edge contrast substantially. The compact decoder produced the lowest independent-seed noise of the four finalists shown. Its overall validation score was within 0.0002 of the memory-only model. On the first true 1080p reference comparisons, compact792 reduced 1-spp mottle from .0171 to .0150 in Gallery and from .0400 to .0306 in Lightwell. The 1080p preview originally labeled “Selected hybrid” and “Alternate hybrid” shows compact792 and joint396, respectively. All four initial models saw 12,672 windows apiece in 17.7 minutes after the RAM preload. [Validation](memory_validation.json) · [Initial 1080p scores](memory_1080p_tile.csv) · [Labeled 1080p crop](memory_1080p_tile_detail.png) · [Training measurements](memory_training_stats.json)

## The four-pixel pattern in joint396

The joint decoder reads native luminance and normals through a stride-four encoder. It computes its recurrent state on a quarter-width, quarter-height grid and predicts 16 distinct output gains per cell. In the 396-update checkpoint, the neutral-gain base uses one lighting estimate per cell. A boundary diagnostic measures absolute luminance-gradient error with more weight on regions where the reference is smooth. Across 22 validation clips, the ratio of error at four-pixel boundaries to the error within tiles was 2.06 at 1 spp and 1.92 at 4 spp. The incoming hybrid measured 1.02 at both budgets. At 792 updates the joint model still measured 2.00 and 1.88. [Grid diagnostic](grid_artifacts.py) · [Initial results](memory_grid_initial.csv)

With the joint396 weights and history held fixed, interpolating the base across cells reduced the boundary ratios to 1.26 and 1.26. On the same 16-frame validation clips, independent-seed noise also fell from 0.0224 to 0.0188 at 1 spp. Strong-edge contrast transfer fell from 0.546 to 0.485 and error under a diagonal one-pixel input shift rose from 0.0359 to 0.0371. This isolates an important source of the seams and shows the cost of simply smoothing them away. [Decoder ablation](joint_seams.py) · [Boundary and shift results](memory_joint_grid.csv) · [Noise and detail](memory_joint_seams.csv)

## Filter provenance and portability

The hybrid computes history reprojection, geometry agreement, history mixing and RGB reconstruction with project-owned PyTorch code. NVIDIA's shaders run exclusively in the comparison labeled ReLAX. The archive comparison uses the original NRD 4.18.0 diffuse denoiser, treating Combined as one signal. Its runner selects Vulkan and the supplied build script targets Linux. NVIDIA also documents D3D11 and D3D12 integrations. The RTX 3090 timings are specific to their measured execution backends. [PyTorch filter](temporal_memory.py) · [Archive adapter](../../../src/baselines/nrd_relax.py) · [Vulkan runner](../../../src/baselines/nrd_relax_native.cpp) · [Pinned NRD documentation](https://github.com/NVIDIA-RTX/NRD/tree/v4.18.0)

## Longer history and mixed-resolution results

All four extended mixed-resolution runs finished 792 updates. Of the three stride-one decoder variants, the one that reprojects native RGB and depth gave the best final flat-region mottle (.0242 / .0203) and edge contrast (.538 / .568). The compact decoder measured .0236 / .0197 and .558 / .588 on the same sequences. The four-pixel boundary diagnostic compares 22 sequences at each sample count. [Validation](memory_extended_validation.json) · [Boundary diagnostics](memory_grid_mixed.csv)

Increasing overall retention in the compact model reduced independent-seed disagreement while increasing error against the reference in smooth patches. A second experiment reprojected only smooth illumination into three extra history channels. At 50% blend, seed disagreement improved from .01884 / .01211 to .01771 / .01133. Reference-relative mottle changed from .02362 / .01968 to .02346 / .01978. Error on genuinely changing patches rose from .06110 / .04479 to .06644 / .05203. Stronger blends produced larger delays. The baseline retention setting remains the selection in both sweeps. [Whole-history sweep](reuse_phase4_compact_792_validation.json) · [Scale-selective history sweep](reuse_band_phase4_compact_792_validation.json)

## Direct RGB and ten-bin outputs

The RGB-head experiment freezes compact792 and trains two stride-one correction heads on identical clips. One head predicts one bounded log-gain per color. The other predicts ten probabilities per color, then maps their expected value to a continuous log-gain. The Gaussian targets overlap adjacent bins. This allows reconstruction of continuous HDR colors. The second head also receives a soft-label cross-entropy loss. The comparison tests output-distribution regression; the one-blob input encoding often cited in rendering serves a different purpose. [Heads](blob_head.py) · [Matched training](blob_train.py) · [Histogram regression](https://proceedings.mlr.press/v80/imani18a.html) · [One-blob input encoding](https://cgl.ethz.ch/publications/papers/paperMue18a.php)

Each RGB head saw 3,168 paired clips over 396 updates. The direct head has 1,043 trainable parameters and the distributional head has 1,286. In the 22-scene validation set the direct head recovered more edge contrast than the distributional head on 18 scenes at each sample count. Its seed disagreement was higher on 20 scenes at 1 spp and all 22 at 4 spp. The effects are small relative to the difference between the tiled models and the entirely stride-one architecture. [Per-sequence direct results](compact_point_regions.csv) · [Per-sequence ten-bin results](compact_blob10_regions.csv) · [Training times](blob_training_stats.json)

| Held-out architecture, 1 / 4 spp | Flat mottle ↓ | Independent-seed noise ↓ | Edge contrast → 1 |
|---|---:|---:|---:|
| Compact, 792 | .02362 / .01968 | .01884 / .01211 | .558 / .588 |
| Compact plus direct head, 396 | .02346 / .01948 | .01941 / .01271 | .571 / .608 |
| Compact plus ten-bin head, 396 | .02356 / .01960 | .01905 / .01230 | .562 / .592 |
| Fully native à trous, 1,584 | .02979 / .02398 | .0292 / .0163 | .657 / .680 |

The fully native extension replaces the pilot's two box averages with an undecimated binomial filter at dilations 1, 2, 4 and 8. Every feature and all ten recurrent channels still retain the input resolution. In the held-out 1-spp preview, the small red markings on the yellow appliance are more visible, and the same output shows larger dark blotches around its base and around the feet of the turquoise figure. [Native validation](full_native_validation.json) · [RGB-head validation](blob_validation.json)

The numeric records above use the original validation split. The refreshed [1-spp](memory_final_validation_1spp.png) and [4-spp](memory_final_validation_4spp.png) stills use only retained validation clips.

## RTX 3090 timing and checkpoint selection

The renderer supplies six interleaved FP32 passes already on the GPU. Each call produces native 1920 × 1080 RGB and the next recurrent state. The same 12 rendered poses from each of two scenes at 1 and 4 spp were repeated 80 times after warm-up, giving 3,840 timed passes per clock and checkpoint. The wall-clock run synchronizes after each call. Transfers from host RAM, path tracing and display are outside the measurement. Models are standard PyTorch graphs. The figures below use FP16 TensorRT engines. [Timing protocol](benchmark.py) · [Per-checkpoint distributions](memory_timing_candidates.json)

| Candidate | GPU p95 ms | Synchronized p50 ms | Synchronized p95 ms | Synchronized maximum ms | Synchronized passes ≥ 2 ms |
|---|---:|---:|---:|---:|---:|
| Compact, 792 | 1.770 | 1.854 | 1.879 | 2.337 | 1 / 3,840 |
| Full-guide tiles, 792 | 2.007 | 2.072 | 2.100 | 2.499 | 3,840 / 3,840 |
| Stride-one spatial decoder, 792 | 1.998 | 2.068 | 2.093 | 2.909 | 3,840 / 3,840 |
| Compact plus direct head, 396 | 2.914 | 2.992 | 3.030 | 3.376 | 3,840 / 3,840 |
| Compact plus ten-bin head, 396 | 5.006 | 4.898 | 4.964 | 5.314 | 3,840 / 3,840 |
| Fully native à trous, 1,584 | 8.298 | 7.919 | 8.099 | 8.507 | 3,840 / 3,840 |

Compact792 stayed below 2 ms in every idle-GPU event measurement, with a maximum of 1.818 ms. For the near-budget selection we allowed synchronized p95 up to 2.5 ms, then ranked by reference-relative flat-region mottle (50%), independent-seed disagreement (15%), strong-edge error (17.5%) and reference edge contrast (17.5%), averaged across the two input budgets. Compact792 led this group. The direct-head and fully native checkpoints also enter the test-scene comparison to expose the cost of more detail. These are experimental selection weights. [Frozen selection](selected_memory.json) · [Compact timing by scene and sample budget](memory_phase4_compact_792_comparison_renderer_latency.csv)
