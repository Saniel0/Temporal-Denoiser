# Which light changes should a denoiser preserve?

[Inspect the response curves](../lighting.html) · [Pavement in motion](../compare.html#glassalley/crest/veil) · [RR kernel traces and moving-edge response](rr_study.md) · [Contrast experiments](contrast.md)

## A controlled lighting change

In the [original pan](../results/medium/pavement.csv) the smallest error in the pavement's blue-to-red ratio occurs at a delay of six frames for RR and ReLAX, versus zero for Crest, Lustre and Veil. The camera and lights are moving simultaneously. A time shift includes changes in which pavement the crop contains. The six-frame fit cannot establish a history length.

I [rendered](../studies/frozen_light.py) just Lantern Alley's pose at frame 79 for this **evaluation only**. All 48 visible instance numbers match the original after a one-to-one relabeling. Comparing the integers directly gave only 50% agreement because the renderer can allocate compact IDs in a different order. The zero mask, camera transform, depth, roughness, normals and albedo agree. Both independent 96-frame sets use fresh 1-spp paths at every time step. Their mean energy relative to the new 1,024-spp reference was 1.00136 and .99793. The original 1,024-spp frame provides an independent second reference. The 299 MiB scratch capture was generated in shared memory and released after verification. The reproduction commands below rebuild it.

The [probe](../studies/light_response.py) measures changes at identical noise realizations, starting each run at empty state. A 160 × 160 square over the pavement changes for 24 frames after a 24-frame warm-up. It returns to its original state for 24 frames. During the last 24 frames it alternates between +1 and −1 stop every two frames. At 24 fps this gives six cycles per second. The geometry and material inputs never change in the fixed run.

* **Color** multiplies red by 2⁻⁰·⁵ and blue by 2⁰·⁵. This changes their ratio by one stop. Green is unchanged. This is not a constant-luminance stimulus.
* **Brightness** multiplies RGB by two. During the negative part of the alternating test the multipliers are inverted.
* For each condition average linear HDR in each of 48 tiles of 16 × 16 pixels before converting to log₂. Subtract the matched unmodified response. Average over tiles and then over the two runs. For brightness the signal is the mean of the three channels. Rapid amplitude is the standard deviation of four phase means over the final four cycles, which includes phase-shifted output. The gradual decay of previous light can also contribute.
* Under **constant lighting** measure RMS frame change and independent-stream disagreement divided by √2 in the mean of the exposure-normalized log channels on frames 24–95. These are different failure modes. A fixed noisy estimate can have excellent frame stability. The signed detail columns divide the cross-power of the output and mean reference by that of the independent references. Fine uses the image minus a five-pixel average. Medium uses three minus eleven. Higher transfer alone can hide a halo.

### Response on the stationary shot

| Method | First color | Color after 24 | Color left 24 after off | Rapid color | First brightness | Brightness after 24 | Rapid brightness |
|---|---:|---:|---:|---:|---:|---:|---:|
| RR default / F | .014 | .399 | .222 | .014 | .094 | .698 | .012 |
| RR D | .031 | .514 | .237 | .025 | .087 | .773 | .518 |
| RR E | .023 | .557 | .246 | .019 | .072 | .666 | .516 |
| ReLAX | .095 | .839 | .081 | .073 | .124 | .926 | .067 |
| Veil | .703 | .939 | .000 | .839 | .294 | .969 | .570 |
| Lustre | .870 | .945 | .000 | .971 | .293 | .944 | .532 |
| Crest | .818 | .948 | .000 | .938 | .272 | .972 | .507 |
| Chisel | .794 | .936 | .000 | .872 | .322 | .955 | .625 |
| Silk | .714 | .944 | .000 | .875 | .294 | .949 | .593 |
| Lag | .206 | .983 | .002 | .160 | .424 | .987 | .667 |

[Per-frame results](../results/lighting/curve.csv) · [Preset probes](../results/lighting/presets/curve.csv)

| Method | Frame change ↓ | Independent draws ↓ | Color difference ↓ | Medium | Fine |
|---|---:|---:|---:|---:|---:|
| RR default / F | .00312 | .0581 | .0894 | .592 | .279 |
| RR D | .00450 | .0549 | .0724 | .623 | .426 |
| RR E | .00392 | .0357 | .0594 | .499 | .348 |
| ReLAX | .05438 | .0964 | .1631 | .531 | .352 |
| Veil | .01943 | .0366 | .2113 | .537 | .120 |
| Lustre | .01757 | .0336 | .2368 | .510 | .094 |
| Crest | .01877 | .0355 | .2300 | .513 | .089 |
| Chisel | .02164 | .0392 | .2283 | .520 | .100 |
| Silk | .01689 | .0309 | .2144 | .443 | .073 |
| Lag | .01070 | .0209 | .1264 | .165 | −.016 |

[Unmodified steady sequence](../results/lighting/steady.csv) · [Steady sequence with preset hints](../results/lighting/presets/steady.csv)

RR's low frame change coexists with disagreement between random streams. Simply minimizing one term could train the model to freeze. The older Lag run produced a very steady but almost textureless result. RR F attenuated rapid brightness changes much more strongly than D or E. All three heavily suppressed the fast color stimulus. These are observations on a single pose and one amplitude, not universal filter coefficients. The [connected-stroke result](research.md#connected-strokes-and-memory) shows that the same installed model can display a moving line promptly and forget it quickly. A blanket delay would damage that behavior.

### What changes with motion?

For a second probe I translated all spatial inputs, including the noisy pixels and the applied light, one pixel to the right each frame. Backward flow was exactly (−1, 0). I followed the same pavement pixels throughout. Camera matrices were fixed. Translation wraps at the screen boundary, well away from this crop. This tests exact image registration and shifting pixel phase. It does not create physical parallax, fractional resampling, or new surfaces.

| Method | Color after 24 | Rapid color | Brightness after 24 | Rapid brightness | Frame change | Medium | Fine |
|---|---:|---:|---:|---:|---:|---:|---:|
| RR D | .537 | .028 | .786 | .566 | .0058 | .665 | .426 |
| RR E | .575 | .021 | .712 | .549 | .0048 | .520 | .378 |
| RR F | .586 | .022 | .655 | .009 | .0051 | .558 | .212 |
| Crest | .944 | .945 | .956 | .497 | .0205 | .579 | .107 |

[Translation curves](../results/lighting/tracking/curve.csv) · [Registered constant-light measures](../results/lighting/tracking/steady.csv)

F responds more to sustained color under this translation (.399 to .586). Rapid changes still barely get through. Its fine transfer drops by roughly a quarter. Crest keeps about as much medium contrast, but its frame changes are four times larger. Compare both time and detail. Changing motion also changes the screen location and input alignment. These data cannot isolate a particular hidden control in RR.

## Experiments from Lustre

The earlier temporal losses compare the mean of the three log channels at tracked pixels. A change that trades red for blue can cancel in that mean. The patch color objective encourages instantaneous agreement with the reference. This combination can reward rapid hue changes without charging the associated instability.

* **Weft** and **Ripple** isolate decoder overlap and history interpolation with the same supervision as Crest. The extra perimeter of Weft's 5 × 5 transposed convolution starts at zero. Ripple uses cubic reprojection and bounds the resulting radiance and coverage before reusing them.
* **Calm** changes the training distribution and loss while keeping the six-channel inference graph. The [lighting augmentation](../training/illumination.py) changes exposure and hue over broad patches with steps, pulses and oscillations. Only the known artificial gains lag in the target. Scene content stays at its current pose. The additional signals use independent causal updates of .19 for mean log gain and .077 for chroma. Existing broad changes use the earlier Lag recipe. The new loss compares changes in color error over motion-aligned 4 × 4 patches and downweights large true color changes. The coefficient is 3.5. This is a joint intervention.
* **Tide** uses the same supervision and data as Calm. Its [network](../surf.py) reprojects a recent RGB estimate and a second RGB memory along with log depth, coverage and a learned feature, nine full-resolution channels in all. The recent estimate enters the native encoder. The longer exposure enters a pooled comparison to new light. The decoder shares one gate across the three recent channels. Two freed outputs choose how much of the second history to keep and how much to show. The displayed mixture never overwrites either state. Neither path uses a prescribed time constant at inference.

[All four recipes](../refine.sh) use the original 264 training IDs, independent glass training supplement, motion correction overlay, seed 25143, four paired crops and 20-frame unrolls for 1,600 updates. Checkpoints are selected on the 22 separate validation IDs. The extra glass validation split and stress scenes are for reporting only. No test frame, preset output, measurement curve or test mesh enters the optimizer.

## Does the older history actually matter?

The [history experiment](../studies/light_response.py) measures dependence on **which noisy samples arrived early** while the scene and illumination stay fixed. It is complementary to the step response above. Use two 48-frame prefixes, A and B, and two independent 48-frame continuations. Run AA, AB, BA and BB from empty state with no reset at the join. Comparing AA and BA, or AB and BB, holds every new input fixed. Check that the future continuation has no effect before the join.

At each time, the three orthogonal factorial contrasts are (AA + AB − BA − BB)/2, (AA + BA − AB − BB)/2, and (AA + BB − AB − BA)/2. Average each squared contrast over the crop. Divide the first by the sum of all three. This is the **share of output variation in these four runs attributable to the prefix alone**. The first three data columns in each CSV are the RMS magnitudes before normalization. The table uses the mean log-channel image. The [interactive chart](../lighting.html) also shows tile brightness and color.

| Method | After 1 | After 4 | After 8 | After 16 | After 48 | Moving after 16 | Moving after 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RR default / F | 99.8% | 98.4% | 96.9% | 92.9% | 85.0% | 87.4% | 77.9% |
| RR D | 99.4% | 96.9% | 93.2% | 84.6% | 70.5% | 78.0% | 59.4% |
| RR E | 99.3% | 94.1% | 86.0% | 71.4% | 46.9% | 66.8% | 42.9% |
| ReLAX | 71.5% | 24.3% | 9.8% | 1.3% | .09% | 1.3% | .10% |
| Veil | 75.4% | 21.6% | 3.6% | .25% | <.01% | .19% | <.01% |
| Crest | 81.1% | 18.8% | 2.5% | .13% | <.01% | .08% | <.01% |
| Calm | 84.1% | 29.2% | 5.7% | .34% | <.01% | .18% | <.01% |
| Tide | 84.6% | 30.0% | 5.7% | .28% | <.01% | .14% | <.01% |

[Fixed pose](../results/lighting/memory_still/memory.csv) · [One-pixel translation](../results/lighting/memory_moving/memory.csv)

On the fixed pose RR's old-stream RMS falls from .0844 at the join to .0672 after 48 shared frames. Calm falls to .000074. These are measurable differences at constant light, so an illumination-specific delay alone cannot explain RR's behavior. A retained early error would also have a high share. The test does not identify a blend weight, frame count, buffer format, confidence algorithm or architecture. It includes the effect of initialization. There are only two draws per factor and one view, with substantial spatial correlation.

### Separating startup from later history

[Another run](../results/lighting/warm/memory.csv) uses the **same first 24 samples** in both prefixes. Only frames 24–47 differ before the switch. On fixed pavement, after 48 identical continuation frames, the old share drops from 85.0% to 28.4% for RR F, 70.5% to 36.4% for D, 46.9% to 19.9% for E, and 8.44% to .89% for Still. ReLAX is near .1% in both. The initial conditions explain a substantial part of the high cold-start number. This comparison also halves the number of differing samples, so it cannot isolate the first frame's weight.

With a shared start, RR F's old contrast RMS is .0260 at the switch and .0184 after another 48 frames. Still's corresponding values are .0181 and .00254. The fact that RR retains roughly 71% of that magnitude, even with no difference at startup, is stronger evidence of persistence after warm-up than the cold result alone. The visible lag and the noise history measure different things.

## What Calm fixed and what it missed

| Model | First color | Color after 24 | 6 Hz color | 6 Hz brightness | Frame change | Color difference | Medium | Fine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crest | .818 | .948 | .938 | .507 | .01877 | .2300 | .513 | .089 |
| Weft | .818 | .949 | .939 | .518 | .0188 | .2297 | .507 | .086 |
| Ripple | .790 | .951 | .913 | .510 | .0176 | .2248 | .464 | .070 |
| Calm | .180 | 1.001 | .138 | .118 | .01518 | .1304 | .527 | .102 |
| Tide | .184 | .992 | .134 | .117 | .01520 | .1398 | .537 | .108 |

[Calm](../results/lighting/calm/curve.csv) · [Tide](../results/lighting/tide/curve.csv) · [Weft](../results/lighting/weft/curve.csv) · [Ripple](../results/lighting/ripple/curve.csv) · [Translation](../results/lighting/tracking_new/steady.csv)

With Calm the constant-light frame change falls 19% and color disagreement falls 43% compared with Crest. Its color response nearly settles by 24 frames. During the [physical pan](../results/temporal/pavement.csv) the fitted delay rises from zero to three frames, and the frame-to-frame change in patch color drops from .200 to .093. This comes at a visible cost. The fraction of blue tiles at [frame 79](../results/temporal/pavement_frames.csv) falls from .458 to zero. The [bell bias](../results/temporal/regions.csv) on Medusae increases from .171 to .301. The [four-frame reflection residue](../results/calm/mirror.csv) rises from .201 to .232. The equivalent results are .285 for RR and .484 for ReLAX. [Moving edges](edges.md) need a separate intervention.

**Tide fails a long sequence.** Its four-frame mirror residue is only .173 and the 12-frame native Lightwell check looks reasonable. Yet the 120-frame [glass replay](../results/temporal/drift.csv) shows a mean signed log brightness error of +2.53 over the glass at frame 119. FP32 gives +2.53 too. Forcing both memories equal after every frame gives +2.56 and zeroing the learned scalar gives +2.01. Restarting every 24 frames gives −.028. This implicates recurrent amplification shared with the recent RGB estimate. It is not explained by FP16 or the second memory alone. Resets are a diagnostic only. This model should not be used. The short validation windows did not catch the failure.

## Training for long stability

Brook continues Calm with 32-frame training windows. Still uses identical inputs and initialization, retains native history and changes the training objective. The pixel loss drops from 1.25 to .35 and the patch color loss from 1.5 to .6. The synthetic brightness and chroma gains now update by .082 and .032. A new [motion-aligned loss](../training/illumination.py) directly penalizes RGB movement at intervals 1, 4 and 16 with weights 6, 3 and 1.5. Compose the backward coordinates first and resample each prediction only once. Exclude invalid tracks, downweight genuine reference change and leave the spatial and stale-reflection losses intact. The original 16-frame validation clips can only measure the first two intervals. Haven applies the same recipe to Tide. Checkpoints are selected using their own validation objectives. Absolute losses across recipes are not comparable.

### What the 32-frame training changed

| Method | Fixed change ↓ | Independent draws ↓ | Color after 24 | Brightness after 24 | History share at 16 | Ring one-pixel step ↑ | Lost steps ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calm | .01518 | .0327 | 1.001 | .975 | .34% | .476 | 12.2% |
| Brook | .0128 | .0292 | 1.030 | .963 | .48% | .481 | 13.0% |
| Still | .00378 | .0176 | .277 | .660 | 43.7% | .436 | 18.0% |
| RR F | .00312 | .0581 | .399 | .698 | 92.9% | .683 | 3.4% |
| ReLAX | .05438 | .0964 | .839 | .926 | 1.31% | .899 | 11.5% |

[Still lighting response](../results/lighting/still/curve.csv) · [Edge visibility](../results/surface/light_profiles.csv) · [Long glass rollout](../results/surface/light_drift.csv)

The loss changes clearly influence real memory. On the [historical 16 captures](../results/still/means.csv) Still's quiet patch pulse falls to .0131, near RR's .0123. With accurate one-pixel translation, [Still](../results/lighting/tracking_still/steady.csv) changes by .00603 versus RR F at .0051. Still's motion-aligned fine transfer is .129 versus .212 for F. In the actual [pavement pan](../results/still/pavement.csv) the best fit hits the scan boundary at 16 frames. The true delay is poorly identified because amplitude is also heavily suppressed. Four-frame mirror residue is .256 versus .216 for Brook. The stronger penalty removes too many moving edges and delays color excessively, despite improving stability substantially.

## Reproduce the response measurements

Use the [long-window setup](optics.md#reproduction-and-limits) and the [rendered supplement](motion.md#reproduction). Keep the scratch pose in its own directory. The regular comparison cache expects only numbered test archives at its root. The preset study uses the optional preset adapter described in the [research notes](research.md#measurements-on-the-server). Omit those hints if it is unavailable.

```bash
export DRJIT_CACHE_DIR=$(mktemp -d /tmp/drjit_pavement.XXXXXX)
export OPTIX_CACHE_PATH=$(mktemp -d /tmp/optix_pavement.XXXXXX)
mkdir -p "$EV/diagnostics"
frozen="$EV/diagnostics/frozen15.npz"
out="$RUN/response"
python -m rill.studies.frozen_light "$frozen"
python -m rill.studies.light_response "$frozen" "$out" rill/work/{veil,lustre,crest,chisel,silk,lag}.pt --controls
python -m rill.studies.light_response "$frozen" "$out/presets" --presets
python -m rill.studies.light_response "$frozen" "$out/tracking" rill/work/crest.pt --presets --track
bash rill/refine.sh weft ripple calm tide still brook haven
for mode in still moving; do
    flags=()
    if [[ "$mode" == moving ]]; then flags+=(--track); fi
    python -m rill.studies.light_response "$frozen" "$out/memory_$mode" rill/work/{veil,crest,lag,calm,tide}.pt --memory --controls --presets "${flags[@]}"
done
python -m rill.studies.light_response "$frozen" "$out/warm" rill/work/{crest,calm,still}.pt --memory --warm --controls --presets
python -m rill.studies.state_drift "$EV" "$out/drift.csv" rill/work/{crest,calm,ripple,tide}.pt
for name in weft ripple calm tide still brook haven; do
    cp "$RUN/$name/best.pt" "$out/$name.pt"
    python -m rill.studies.light_response "$frozen" "$out/$name" "$out/$name.pt"
done
```

For the HTML chart use the model name as the checkpoint stem, as in the copies under rill/work. The [chart exporter](../reports/light_chart.py) reads the published CSV files under rill/results/lighting and keeps the browser independent of a web server.

```bash
python -m rill.reports.light_chart
node rill/check_light.js
```

## Separating the training target from temporal stability

In the first corrected-data run (Cliff), the best delay on the pavement pan returns to three frames, but none of the 48 tiles has a blue hue at frame 79. The immediate question is whether a delayed training target helps moving-edge stability enough to justify the lost color. The previous Still experiment varied several losses and time constants together.

The new pair starts from the same Crest weights and uses the corrected base clips, the rigid-motion supplement, the glass clips, identical RNG seeds, a 24-frame unroll and the same motion-aligned stability objective on quiet tracks. Mesa uses a delayed target for the artificial global and local illumination changes. Amber follows these changes immediately. Neither changes the actual motion of the scene. The test in [test_rill.py](../test_rill.py) checks that the two pulse variants generate identical inputs and leave the same RNG state. A separate gain ramp in the crop augmentation uses the same random draws in both cases. Both runs still penalize temporal instability at intervals of 1, 4 and 16 frames.

Ochre adds the learned display adjustment from Etch to Amber. Topaz adds Flint's learned material scaling in recurrent history to Ochre. This compares a change in what gets stored against a display correction under the same immediate lighting targets. The training code uses ordinary tensor operations, with no vendor outputs, scene IDs or material segmentation masks at inference.

### What the target delay buys

[Steady and changing light](../lighting.html) · [Pavement curves](../results/response/pavement_frames.csv) · [Step profiles](../results/response/profiles.csv) · [Compare the material boundary](../compare.html#glassrings/ochre/amber)

Each of the six corrected-data runs selected update 1,200 out of 1,600 by minimum validation loss. The direct comparison of delay is Mesa against Amber. The display adjustment is Amber against Ochre. The scaling in recurrent history is Ochre against Topaz. Use `bash rill/refine.sh cliff mesa flint amber ochre topaz` with the corrected training bank and a new output directory.

| Model | First color step | After 24 | 6 Hz color | Steady frame RMS ↓ | Pan lag | Blue tiles at 79 |
|---|---:|---:|---:|---:|---:|---:|
| Mesa | .160 | 1.015 | .121 | .01161 | 3 | 0 |
| Flint | .159 | 1.012 | .121 | .01144 | 3 | 0 |
| Amber | .717 | .935 | .852 | .01617 | 0 | 20 |
| Ochre | .716 | .929 | .853 | .01583 | 0 | 20 |
| Topaz | .715 | .928 | .854 | .01567 | 0 | 20 |
| Veil | .703 | .939 | .840 | .01943 | 0 | 22 |
| ReLAX | .095 | .839 | .074 | .05438 | 6 | 0 |
| RR | .014 | .399 | .014 | .00312 | 6 | 0 |

The reference has 26 blue tiles out of 48. The count measures area, not tile-by-tile correctness. A zero best-fit delay allows a brightness or amplitude error. The [pan color error](../results/response/pavement.csv) falls from .593 in Mesa to .349 in Amber. Steady frame variation rises 39%. The delayed target strongly attenuates fast light changes but produces little persistent memory. After 12 shared frames only 2.4% of pixel variance in Mesa is attributable to the different starts. Amber retains 1.8%, Topaz 2.0% and RR 95.2%. At 48 shared frames all three Rill runs have less than .001% in this test. A long-lived dependence can also preserve a wrong answer. The prefix test measures sensitivity to initial conditions.

| Model | Ring one ↑ | Ring three ↑ | Lost ↓ | Wander px ↓ | Glass fine / medium ↑ | Bell bias | Thread fine ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mesa | .472 | .679 | 12.52% | .367 | .267 / .619 | +.218 | .495 |
| Amber | .459 | .662 | 13.32% | .359 | .263 / .626 | +.055 | .424 |
| Ochre | .535 | .672 | 13.86% | .363 | .334 / .675 | +.057 | .387 |
| Topaz | .543 | .674 | 13.74% | .362 | .333 / .675 | +.057 | .387 |
| ReLAX | .899 | .698 | 11.49% | .298 | .505 / .852 | +.041 | .755 |
| RR | .683 | .838 | 3.40% | .239 | .490 / .952 | +.087 | .625 |

[Moving Lightwell contour](../results/response/glass.csv) · [Bell, thread and background regions](../results/response/regions.csv) · [Trail measurement](../results/ochre/reflections.csv) · [View the strand detail](../compare.html#crop16/ochre/veil)

Ochre increases central ring contrast by 16.6% over Amber and fine glass transfer by 27%. The material operation does little for wandering, and the number of lost steps increases. Topaz's extra state transform adds very little. Amber's prompt response reduces the bright error in the Medusae bell by about 75% relative to Mesa. It also makes thin structures darker. Ochre's signed thread bias is −.089 and its fine transfer is .387, down from Veil's .613. Brightness alone can give a misleading impression of recovered detail. The [four-frame residual on vacated mirror pixels](../results/amber/reflections.csv) rises from .193 for Mesa to .243 for Amber, despite the quicker response to the pavement light. Tracking a reflected object and changing the light on a fixed surface remain different problems.

The experiments support training separate responses to appearance and motion. A universal delay teaches the network to suppress genuine blue highlights. An instantaneous target with track regularization still lacks the long memory seen in RR. Neither target solves silhouette jitter. The next design should preserve subpixel evidence from each side of a moving edge before mixing the samples. All of these conclusions are from a single training seed and the named diagnostic sequences.

## Slower relighting in the reduced native models

[Interactive traces](../lighting.html) · [Delayed target](../training/illumination.py) · [Gauze and Wick settings](../clarity.sh)

| Method | 6 Hz color amplitude | Brightness amplitude | Constant light RMS change | Old noise share after 12 identical frames |
|---|---:|---:|---:|---:|
| RR | .0138 | .0119 | .0031 | 95.25% |
| ReLAX | .0735 | .0675 | .0544 | 3.90% |
| Ochre | .8534 | .8675 | .0158 | 1.89% |
| Glint | .8586 | .8543 | .0167 | 1.32% |
| Lattice | .8590 | .8722 | .0164 | 1.68% |
| Fresco | .8321 | .6645 | .0311 | .15% |
| Atrium | .7241 | .3414 | .0241 | .32% |
| Linen | .6185 | .3388 | .0320 | .38% |
| Gauze | .1158 | .1104 | .0187 | 1.36% |
| Wick | .1155 | .1204 | .0204 | 1.02% |

These fixed-view probes distinguish attenuation of fast lighting, noise sensitivity and persistence of information about early samples. The joint changes in training after Linen make the light response slower. Constant-light variation drops by 42% with Gauze. However, the dependence on earlier draws after 12 identical frames remains small and is below .001% after 48 in both refinements. RR still has about 85% after 48 in this experiment. A slow response to light can be learned without reproducing this form of long-term memory. The percentage is a variance attribution and does not directly measure the RGB blend factor. Persistent old errors would also raise it.
