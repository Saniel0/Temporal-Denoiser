# What Rill learns and where it fails

## What improved across the experiments

Rill processes native 1-spp frames within the compute target. The most useful change for temporal quality was letting the network remember denoised lighting separately from the raw accumulated radiance. Without a good indication of when the surface changed, that same feature produced obvious afterimages. A new material and geometry comparison and extra loss on newly exposed surfaces recovered much of the lost responsiveness.

The checkpoint names identify the experiments. Each column used the same 16 complete 512 × 512 test sequences. Values are equally weighted scene means. All scores except contrast and timing are better near zero. Contrast measures how much of the signed reference slope is recovered at strong edges. The closest value to one is best. Each experiment changes more than one variable, so these rows describe outcomes of the whole training recipes.

| 1 spp | Rill initial | Steady | Reveal | ReLAX | DLSS RR |
|---|---:|---:|---:|---:|---:|
| Strong edge contrast | .574 | .539 | .594 | .726 | .773 |
| Finest-band contrast | .241 | .249 | .252 | .458 | .335 |
| Flat grain | .03672 | .03671 | .03666 | .03713 | .03443 |
| Flat mottle | .02216 | .02302 | .02189 | .01876 | .01611 |
| Quiet patch pulse p95 | .03494 | .01730 | .01837 | .02070 | .01232 |
| Quiet drift over 4–12 frames | .01830 | .01610 | .01555 | .01539 | .01148 |
| Changing drift, 15 scenes | .07673 | .10420 | .08630 | .09323 | .07342 |
| Vacated-edge residue, 8 scenes | .09763 | .23493 | .09847 | .10900 | .03197 |
| tWarp_gt | .02336 | .02167 | .02181 | .02159 | .01929 |
| tFlicker | .04643 | .04395 | .04419 | .04536 | .03951 |

[Initial test](../results/test.csv) · [Steady test](../results/feedback/test.csv) · [Reveal test](../results/reveal/test.csv) · [Scene group means](../results/reveal/means.csv)

* **Initial.** The 12-channel state includes accumulated RGB, surface data and latent memory. The native encoder improved validation contrast relative to using color alone. Paired training and a 16-frame unroll improved results further. This version still responded to random patches of bright rays.
* **Steady.** Three more channels store filtered lighting. The new learned gate and patch loss reduced the pulse metric by half. A validation-selected gate bias further encouraged reuse. Small lighting changes were quieter, but previous surfaces remained visible. A small motion-compensated error by itself did not reveal the problem.
* **Reveal.** A sixteenth history channel stores mean diffuse reflectance. An eight-feature learned projection adjusts both reuse gates, and target-only supervision penalizes errors that look like the previous silhouette. The quiet-patch measurement beat ReLAX on 12 of 16 scenes. The apparent mean advantage in vacated-edge residue over ReLAX comes mainly from Mirror Gallery. Reveal had less residue in only two of the eight eligible scenes. Moving hair was particularly difficult, with .408 residue against .405 for ReLAX and .098 for RR. RR had lower quiet-patch variation and mottle on every scene.

### Does the network need history?

On 22 validation windows, we reran Reveal with identical input rays, changing only the history or motion. All models were evaluated with FP16 convolutions. Each window has two independent inputs from the stored ray stack. Per-window metrics use a shared reference scale. The phase ratio compares mean absolute gradient error at cell boundaries with the error inside cells. A value near 1 indicates little extra error on those boundaries, even if the image is generally soft.

| Validation run | Seed disagreement | Flat mottle | Edge contrast | Tracked change error | Phase ratio |
|---|---:|---:|---:|---:|---:|
| Prior compact792 | .01975 | .02409 | .562 | .03575 | 1.056 |
| Reveal with reset every frame | .02707 | .02359 | .638 | .04479 | .996 |
| Reveal with zero flow | .01661 | .02290 | .665 | .03195 | 1.000 |
| Reveal with backward motion | .01575 | .01951 | .674 | .02769 | 1.000 |

Compared with resetting every frame, carrying state reduced seed disagreement by 42% and tracked temporal error by 38%. Zeroing the motion vectors raised mottle by 17% compared with the correctly aligned version. [Per-window ablations](../results/reveal/validation.csv)

## Motion and lag diagnostics

[Evaluation code](../evaluate.py) · [Lighting test](../studies/step.py) · [Synthetic regression tests](../test_rill.py)

* **Quiet patch pulse p95** measures transient flashes. We compare changes in mean log brightness in 8 × 8 patches with the corresponding clean change after motion compensation. We retain in-bounds tracks with less than 5% disocclusion and absolute reference change below .015. Each scene contributes its own 95th percentile of absolute change error. Constant blur can score well here, so always read contrast alongside it.
* **Vacated-edge residue** measures how much of a previous edge remains after it moves. Look two frames back at the same screen location. Require a disocclusion in either of the last two transitions, prior 5 × 5 log-brightness range above .20, current range below .08 and change in the 3 × 3 mean above .18. Project the output error onto the signed old-minus-current reference difference. A score of .1 means the projected error retains one tenth of the old contrast. Negative values indicate opposite polarity. Skip scenes with fewer than 128 qualifying pixels over the clip. This mask misses many thin objects and secondary reflections and can include spatial blur. Tests with constructed 0%, 25% and 100% trailing images verify direction and scale.
* **Lighting response** uses the [two-sided Lightwell step](research.md#measurements-on-the-server). The table reports the fraction of the requested log-radiance change. A positive residual after switch-off indicates lag. Above 100% means overshoot. Measurements are specific to this one change and gain, and each method's control is its own unmodified reconstruction.

| Lightwell, 1 spp | First on | Fourth on | Fourth off | Sixteenth off |
|---|---:|---:|---:|---:|
| Initial | 90% | 95% | 5% | 0% |
| Steady | 69% | 84% | 36% | 5% |
| Reveal | 111% | 105% | 8% | 0% |
| ReLAX | 8% | 33% | 51% | 13% |
| DLSS RR | 25% | 54% | 40% | 10% |

Reveal overshoots a sudden light step, even while scoring well on quiet tracks. Training should distinguish an illumination change from replacement of a surface. [Initial response](../results/step.csv) · [Steady response](../results/feedback/step.csv) · [Reveal response](../results/reveal/step.csv)

## Native 1080p runtime

The RTX 3090 was capped at 250 W. The fixed-size engine uses TensorRT 10.16.1.11, with FP16 convolution weights, FP32 inputs, FP32 history and FP32 output. Each clip contains 12 native 1-spp frames. After three warm-up passes, 40 passes yield 480 timings per clip per clock. History resets between passes only. Measurements include input layout, normalization, warping, network, reconstruction and writing the next history. Excluded costs are rendering, transfer from the host, engine construction and presentation. Eager PyTorch and TensorRT were timed separately. The test-scene quality evaluation used eager FP16 and full 120-frame histories. The native benchmark verifies engine agreement on the shorter windows.

| Reveal, 76,002 parameters | Eager median / p95 | GPU events median / p95 | Synchronized call median / p95 | Synchronized max |
|---|---:|---:|---:|---:|
| Mirror Gallery | 4.593 / 4.620 ms | 2.747 / 2.780 ms | 2.761 / 2.788 ms | 3.200 ms |
| Chromatic Lightwell | 4.613 / 4.637 ms | 2.748 / 2.775 ms | 2.757 / 2.783 ms | 2.803 ms |

The largest GPU event was 2.800 ms. Some synchronized host calls can exceed 3 ms. The maximum frame-mean absolute difference in log RGB between the reloaded engine and CUDA eager was .000041. The initial model measured 2.55 ms median and Steady 2.62 ms. An early untrained timing screen at strides 2, 3 and 4 measured 3.48, 2.31 and 1.86 ms on Gallery. The larger stride reduces the samples available to the decoder and was avoided. [Initial latency](../results/latency.json) · [Steady latency](../results/feedback/latency.json) · [Reveal latency](../results/reveal/latency.json)

The selected Reveal weights passed recurrent black-input reset, 8× radiance scaling, signed motion, output shape, finiteness and sequence-reset checks at 57 × 91 on CPU, CUDA and Apple MPS. Five native 1080p frames on ONNX Runtime CPU differed from PyTorch FP32 by at most .0002671 in absolute RGB and .0000086 in state. Only the CUDA deployment has been timed. ROCm and Blender execution remain open.

## Visual review

The four videos for each variant compare ReLAX and DLSS RR on top with Rill and reference below. All panels use one shared scene exposure. The videos are 120 frames at 24 fps and 1024 × 1088 including the labels. Verification checks the frame count, duration, dimensions, rate and labels. They stay on the compute server under results/videos/rill for Initial and the steady and reveal subdirectories for the subsequent models.

At frame 79 the rings in Gallery remain recognizable, but the specular highlights spread and the thin supports soften. Lightwell retains the sphere silhouette while losing the bright curved glass rim. Lantern Alley loses much of the brick pattern and the fine lamp stripes. In Midnight Medusae the fine tentacles fade even though background flicker is close to RR. Reveal's edge contrast on scenes 14–16 averages .408, versus .572 for ReLAX and .651 for RR. Single-frame log error and temporal stability alone cannot capture that difference.

## Why a 1080p output can look low resolution

The downsampling hypothesis explains part of the issue. Reveal averages linear color, normals, depth and motion within 3 × 3 cells. Two surfaces can end up sharing one motion estimate and one history decision. The overlapping learned stem and subpixel output can preserve some detail, but a full-size tensor does not guarantee independent evidence at each pixel. The near-unity validation phase ratio also shows that a periodic seam test can miss general softness.

[Open the crop viewer locally](../compare.html) · [Detail measurements](../results/detail/resolution.csv) · [Reproduction commands](training.md#additional-native-detail-comparison)

### How to read the new tests

The [detail test](../studies/resolution.py) uses the 1,024-spp reference to pick locations before inspecting any model output. Each clip starts with fresh state. From the 120-frame rollout, frames 7, 15, …, 119 contribute profiles in both image directions. Brightness is the mean of log(1 + RGB / scale), with one common reference scale for the sequence. A matching polarity at the same location on an adjacent parallel scanline is required. Each statistic needs at least 64 qualifying profiles in a scene.

* **Step width** uses 12-pixel profiles. The outer four pixels at each end must be flat within 16% of the step, the step must exceed .25 log units and at least 60% of the transition must occur at the center. Orient the predicted profiles by reference polarity, average, normalize to the mean of the outer two samples at each end and measure the interpolated 10–90% rise distance on the increasing envelope. A perfect discrete step measures .8 px. Compare width with the reference for that scene. Extra sharpening and ringing can reduce the width.
* **Step transfer** divides the mean signed central change by the clean central change. This catches weak edges that still have narrow normalized profiles.
* **One-pixel line transfer** uses 7-pixel profiles with a bright ridge or dark valley. Its prominence above or below the mean at ±2 px must exceed .20 log units. The six other pixels must span less than 45% of that prominence. Sum predicted prominences with the reference sign and divide by the summed absolute clean prominence. One is faithful contrast. Zero can mean disappearance or cancellation. These masks can include coherent reference noise or unstable glints. Lightwell's line score is near zero even for both vendor controls. The 76 step samples in Medusae also make that width estimate fragile.

The measured signal is reference-aligned. Noise or a hallucinated pattern at a different location earns little consistent credit. These tests emphasize axis-aligned structures, omit many diagonal or low-contrast contours and cannot detect flicker on their own.

### Effect of the extra time

All following timings are measured 1080p medians on the same 3090 with the same FP16 TensorRT protocol as Reveal. The first number is Gallery and the second is Lightwell. Quality is measured with the PyTorch FP16 models on the complete 512 × 512 stress tests. Residue uses the eight eligible scenes. Each new checkpoint has its own test, validation, timing, training and light-step records.

| Variant | GPU ms | Strong contrast | Finest contrast | Flat mottle | Pulse p95 | Residue | tWarp_gt |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Reveal](../results/reveal/means.csv) | 2.75 / 2.75 | .594 | .252 | .02189 | .01837 | .0985 | .02181 |
| [Fine](../results/fine/means.csv) | 3.00 / 3.00 | .609 | .261 | .02192 | .01958 | .0857 | .02176 |
| [Pixel](../results/pixel/means.csv) | 3.63 / 3.64 | .607 | .260 | .02206 | .01980 | .1000 | .02202 |
| [Trace](../results/trace/means.csv) | 4.36 / 4.37 | .631 | .315 | .02214 | .01758 | .0977 | .02198 |
| [Dense](../results/dense/means.csv) | 5.11 / 5.13 | .639 | .261 | .02003 | .01820 | .0610 | .02107 |
| ReLAX | — | .726 | .458 | .01876 | .02070 | .1090 | .02159 |
| DLSS RR | — | .773 | .335 | .01611 | .01232 | .0320 | .01929 |

The wider strided skip in Fine and the stride-one path in Pixel delivered similar aggregate results. The native branch alone did little to restore brick joints and strands. For Pixel and Dense we kept the same stride-one branch and increased history locations from 230,400 to 518,400. Dense improved strong-edge contrast in scenes 14–16 from Reveal's .408 to .487, with ReLAX at .572 and RR at .651. The wet stones still merge. On the full suite Dense had smaller quiet-patch pulses than ReLAX on 13 of 16 scenes and less absolute old-edge residue on six of eight. RR retained the advantage in most measures. On the lighting step Dense reacted almost instantly, reaching 100% in the first frame and leaving 15% four frames after the light was removed. It does not match the lag behavior of RR.

[Fine timings](../results/fine/latency.json) · [Pixel timings](../results/pixel/latency.json) · [Dense timings](../results/dense/latency.json) · [Dense validation](../results/dense/validation.csv) · [Dense step](../results/dense/step.csv)

The Dense validation result also depends on the motion field. With correct motion, zero motion and a state reset every frame, the mean tracked change errors were .02559, .03117 and .04363. In the same order the flat mottle was .01834, .02272 and .02450. Correct motion helps even on short windows.

Server videos for the extra models are in results/videos/rill under fine, pixel, dense and trace. The individual panels in these videos are at the 512 × 512 archive resolution.

**Trace** increased finest-band contrast to .315, including .154 on scenes 14–16. It recovered strong contours more consistently than the unconditioned native branch. On Medusae its one-pixel line transfer is still only .195 against .687 for RR. The full-resolution checks show dark joints fading into the paving and bright threads breaking into dots. Inspect the 1080p paving crop (local `rill/results/detail/native15.png`) and 1080p strand crop (local `rill/results/detail/native16.png`). Each contains three Rill variants, both vendor outputs and the separate 128-spp control. [Trace validation](../results/trace/validation.csv) · [Trace timings](../results/trace/latency.json) · [Effects of shifting RR inputs](research.md#what-happens-when-evidence-disagrees)

The additional four checkpoints passed the CPU, MPS and CUDA smoke tests and fixed-size 1080p ONNX checks. TensorRT skipped some candidate implementations during optimization. All four serialized engines reloaded and matched the eager pass within .00005 maximum frame-mean absolute log difference on both clips. This does not establish parity on extended rollouts.
