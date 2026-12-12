# Full-resolution experiments

**[First 19 models](#final-comparison)** · [Follow-up on motion, Veil and Silk](optics.md) · [Same-render viewer](../compare.html) · [Updated measurements](../results/comparison.csv) · [Run a model](../README.md#run-a-model)

The first Rill family showed a repeatable failure on translucent strands and wet paving. Giving its late decoder one current-frame feature per pixel did little to fix the broad loss of contrast. A full-size silhouette can surround a very soft interior. The [RR guide experiments](research.md#what-happens-when-evidence-disagrees) made a stronger case for maintaining separate temporal evidence at every pixel.

## Surf

[Network](../surf.py) · [Training](../train.py) · [First measurements](../results/surf/resolution.csv) · [Hybrid validation](../results/hybrid/validation.csv)

Surf is a separate neural architecture trained from scratch. It reuses the data, model-loading interface and comparison code. The six inputs have the same meaning as in the [Rill data contract](../README.md#data-contract). Each history tensor is FP32, batch × 5 × H × W. A single bilinear backward reprojection transports the last denoised HDR RGB, log depth and coverage at native resolution. At 1080p this costs about 39.6 MiB per history tensor. The main Rill model uses about 14.1 MiB.

A stride-one convolution reads 16 inputs per pixel, including current and old radiance at a common frame scale, diffuse albedo, normal, depth, roughness, coverage and depth disagreement. A context encoder operates at half, quarter and eighth scale. Its decoded features are rearranged into native coordinates and joined to the original full-resolution stream. The network predicts a common log exposure adjustment, RGB corrections, three color-history gates and a direct sample weight per pixel. The new proposal can synthesize radiance even where this frame's sample was black. Depth and coverage support correspondence. There is no separate handcrafted history rejection filter.

* **Surf** uses a full-resolution encoder and synthesis layer with 16 feature channels. The context path uses convolutions throughout. The short pilot substantially improved continuity of the Medusae strands but desaturated the colored lights. Its 6.26–6.32 ms median GPU time exceeds the original budget. Pilot timing used 240 calls per clip. [Latency](../results/surf/latency.json) · Paving (local `rill/results/surf/crop15.png`) · Strands (local `rill/results/surf/crop16.png`)
* **Hybrid** starts from Surf. It adds a 6 × 6 window attention operation at eighth scale with two 16-dimensional heads. The attention operates on features that jointly encode the current and reprojected frames. Each window covers a nominal 48 × 48 native region plus its convolutional receptive field. A separate path averages current and previous RGB in linear space before computing log features at quarter scale. That input can preserve evidence of rare bright samples that compression weakens. Both additions have zero-initialized output projections. The RGB loss weight also increases. This combination does not isolate the effect of attention. It is an independent design and makes no claim to reproduce NVIDIA's topology.
* **Compact** retains the full-resolution warp, RGB memory and local 3 × 3 prediction. Its context encoder reads native features directly with an overlapping 4 × 4 stride-two convolution. Four sets of eight output logits are predicted at each half-resolution site, rearranged and added to the native stream. The model omits attention and uses a narrower native path to reduce memory traffic.
* **Long and Fastlong** continue Hybrid and Compact respectively, using 24-frame unrolls from new windows and a fresh optimizer. Lower spatial and temporal losses can be misleading on their own. Compare step width, signed line transfer, pulse, trailing and the matched videos together.
* **Swift** changes Compact's context path to a 5 × 5 convolution with stride three and replaces the separate output rearrangement with a stride-three transposed convolution. Every renderer pixel still has an independent RGB history, 3 × 3 local prediction and update gates. The initial weights come from Compact by interpolating the patch filters and the four output phases. Check for phase artifacts and reduced line coverage before adopting this path.

### Data and supervision

The pilot corpus contains two 16-frame 128 × 128 windows per training ID. This is at most 11.1% of the available space-time locations before additional crop sampling. The [long window extractor](../datasets/long_windows.py) reads every training archive once and packs two disjoint 128 × 128 regions per scene across all 32 frames. Their nominal coverage is 22.2%. They can overlap the earlier windows. The extractor checks shape, finiteness, nonnegative energy and guide ranges. Each new bank samples the same 264 training IDs and excludes all validation and test IDs. It switches regions every 2,000 updates. The initial paired windows and the original 22 validation windows remain unchanged.

Compact and both longer runs add channel-dependent illumination augmentation and a loss on 16 × 16 patch color. The loss averages linear light first, takes the log, then separates brightness and chromatic errors. Conditions that vary with the reference are training-only. [Color evaluation](../studies/color.py) instead measures 32 × 32 patches over full clips. Chroma L1 measures the absolute log error after subtracting the RGB mean error. Saturation ratio compares the mean absolute deviation of log channels from gray against the reference value. One is ideal. The last 24 frames are measured separately to catch progressive desaturation.

### Reproduce

Use the environment and controls in [training.md](training.md). The following commands assume fresh output paths. The actual pilot and hybrid runs used separate benchmark, validation and crop commands before the remaining series started.

```bash
python -m rill.train --surf --steps 3000 --length 12 --batch 6 --lr .0015 --seed 4827 --interval 500 --out "$RUN/surf"
cp "$RUN/surf/best.pt" rill/work/surf.pt
python -m rill.train --resume rill/work/surf.pt --attention --energy --color-loss --steps 10000 --length 16 --batch 6 --lr .0009 --seed 9201 --interval 1000 --out "$RUN/hybrid"
cp "$RUN/hybrid/best.pt" rill/work/hybrid.pt
export BANK=$(mktemp -d /dev/shm/rill-train.XXXXXX)
python -m rill.datasets.long_windows "$BANK"
python -u -m rill.training.series "$RUN" "$EV" "$BANK" hybrid surf compact long fastlong swift swiftcontrol swiftlines split streak recall lag
```

[The bounded run list](../training/series.py) fixes the step counts, seeds, parents and evaluation stages. It runs one GPU job at a time and checks for at least 10 GiB of free disk before starting each stage. The release DaND models and benchmark videos are independent of this work.

## Run record and storage

The server log is results/cache/lumen/series.log. Each variant keeps training scores, validation, timing and per-scene results under rill/results in its corresponding subdirectory. A checkpoint in rill/work alone indicates that training finished. Check the stage log and individual reports for evaluation completion. TensorRT engine build and individual optional checks can fail independently of training. The four matched, full-length 512 × 512 comparison videos per variant are kept in results/videos/rill under its checkpoint name.

The six stages ran serially, followed by one verification render per scene. All seven logs reached the markers below and all workers exited. The isolated stroke and horizontal shift probes on the early models ran outside the timing measurements.

| Log | Jobs | Expected completion marker |
|---|---|---|
| series.log | Hybrid and Surf evaluations, Compact, Long, Fastlong | Series complete with 0 failed stages |
| swift.log | Swift, 8,000 updates | Series complete with 0 failed stages |
| paired.log | Long and Fastlong mirror checks, Swift profile, Swiftcontrol, Swiftlines, strokes_long.csv | Paired experiments finished |
| split.log | Split, Streak, strokes_split.csv and two sets of native 1080p crops | Split experiments and plates finished |
| recall.log | Recall, strokes_recall.csv, phase_final.csv and two 1080p crops | Recall and final probes finished |
| lag.log | Matched lighting experiment, strokes_lag.csv, support_final.csv and two 1080p crops | Lighting experiment and final checks finished |
| matched.log | Final verification after Lag. Generate matched/native15.png and matched/native16.png, then extend the reflection sheet with Recall and Lag | Shared reference plates finished |

Temporary data created for this series on the training host is listed below. These paths identify this run only. A reproduction needs fresh temporary directories and data from [the extraction commands](training.md).

| Temporary location | Contents |
|---|---|
| /dev/shm/rill.zNY6dA | 16 control files with the same names as data/test archives, plus an empty recheck directory, about 23.9 GiB |
| /dev/shm/rill-train.3ZlsuS | 264 generated .npy files named after the training IDs and ready.json, about 19.1 GiB |
| temporal_denoiser/cache/paired01_128x16 | 572 generated .npz windows under train and validation, suffixes _0 and _1 on the long01 split IDs, about 11.5 GiB |
| results/cache/lumen | Only the two generated 12-frame timing inputs 13_kinetic_mirror_gallery.npz and 14_chromatic_lightwell.npz, about 2.3 GiB |

On 12 December 2026, after the replay and image checks, I removed only these generated files. I checked the split IDs, names, exact counts, link targets and active readers first. This freed 13.8 GiB on disk and 43.0 GiB in shared memory. The host reported 35 GiB of free disk, 122 GiB of available RAM and an idle GPU afterward. All 286 training and 16 test archives remain. Weights, engines, exports, raw logs, all 76 Rill videos and the earlier project caches remain on the host.

## Results before long-window training

Both evaluations start with empty state on the same 16 clips and score all 120 frames at 1 spp. Spatial and temporal results come from the original 512 × 512 stress tests. Timing is for the two 1920 × 1080 windows. The [viewer](../compare.html) defaults to Recall compared with RR. The native crops below are rerenders of the same scenes at 1080p with 12 frames of history including the current input. Comparisons use the same exposure within each frame.

| Metric | Surf | Hybrid | ReLAX | RR |
|---|---:|---:|---:|---:|
| Strong edge transfer | .647 | .686 | .726 | .773 |
| Finest-band transfer | .271 | .306 | .458 | .335 |
| Grain | .03792 | .03685 | .03713 | .03443 |
| Mottle | .02236 | .02128 | .01876 | .01611 |
| Quiet patch pulse p95 | .01612 | .02171 | .02070 | .01232 |
| Vacated-edge residue on 8 scenes | .0562 | .0628 | .1090 | .0320 |
| tWarp_gt | .02112 | .02105 | .02159 | .01929 |
| Median 1080p GPU ms | 6.26–6.32 | 6.64–6.72 | — | — |

[Surf scores](../results/surf/means.csv) · [Hybrid scores](../results/hybrid/means.csv) · [Hybrid timing](../results/hybrid/latency.json) · [Surf layer profile](../results/surf/profile.csv)

The 10,000-step continuation reduced validation log-color L1 from .08281 to .06023 and tracked change error from .02455 to .02267. Both passed CPU, CUDA, MPS and fixed-size 1080p ONNX checks. Maximum absolute RGB differences on the five-frame FP32 CPU ONNX test were .0000783 for Surf and .0000492 for Hybrid. The FP16 TensorRT engine and FP16 eager models were checked separately for 12 frames, with up to .000137 difference in frame-mean absolute log RGB for Hybrid. The largest single entry in Surf's layer profile is depth-to-space conversion at about .63 ms. The two native 3 × 3 layers each take about .49 ms. The fractional breakdown is diagnostic and separate from the end-to-end values.

### Visible detail, color and stability

Native Medusae (local `rill/results/hybrid/native16.png`) · Native Lantern Alley (local `rill/results/hybrid/native15.png`) · [Thin-line measurements](../results/continuity/resolution.csv) · [Surf color](../results/surf/color.csv) · [Hybrid color](../results/hybrid/color.csv)

Hybrid restores much of the blue and pink on Medusae and more of the paving light. Patch chroma error decreased from .0990 to .0879 on Medusae and .1290 to .1059 on Alley. RR measured .0618 and .0878 respectively. Hybrid still has visible dots and color streaks in bright threads. One-pixel line transfer is .724 on Medusae and .472 on Alley. RR measures .687 and .744. A few over-bright samples can make this ratio too optimistic.

The additional pair coverage test compares adjacent same-polarity line profiles detected in the reference. At each site, divide predicted by clean signed prominence and clamp the ratio to [0,1]. Average the weaker site within each pair. A constructed line alternating between double brightness and zero has perfect mean transfer but zero coverage. The two models are nearly tied on Medusae at .583, but there is a large gap on Alley with .373 for Hybrid and .672 for RR. This only tests adjacent sites on aligned reference lines. It misses extra dots elsewhere and does not measure persistence across frames.

Hybrid beats ReLAX on the quiet-pulse measurement in 14 of 16 scenes, yet the mean is worse. Scene 07 is the main failure, with .1130 against .0259 for ReLAX and .0146 for RR. [Exposure measurements](../results/exposure.csv) showed a large input distribution shift. The geometric exposure estimate on a single ray is only .123 times the reference scale on scene 07. Zero and rare bright samples make averaging after log compression unreliable. Averaging over 8 × 8 cells before computing **only the frame scalar** raises the ratio to .771. Across 16 scenes the mean absolute deviation from native reference exposure drops from 1.138 to .086 stops. This is diagnostic evidence, not proof of the cause of the pulse. Compact tests the pooled meter while preserving native color in its spatial and recurrent paths.

### Ghosts inside stationary mirrors

The general disocclusion metric ignores most of a reflection moving over a stationary mirror. [Mirror diagnostics](../studies/mirror.py) use frames 0–39 of Gallery during a camera hold, with first-hit flow below .01 px and the 5 × 5 neighborhood inside a single panel. [Results for offsets 2, 4 and 8](../results/mirror.csv)

The four-frame measure found 643 vacated sites. It requires a former edge, a flat current patch, a significant change of brightness and a further two frames of stability. We project the error in smoothed log brightness onto the former contrast. The reverse-time control estimates contamination from spatial blur around incoming features. Lag projects the error onto the signed difference between the two neighboring times, scaled to be exact on a linear ramp. The three diagnostics use different masks and should be read separately.

| Method | Residue | Reverse-time control | Lag projection in frames |
|---|---:|---:|---:|
| Surf | .301 | .165 | 1.18 |
| Hybrid | .533 | .321 | 1.25 |
| Compact | .461 | .234 | 1.31 |
| ReLAX | .484 | .308 | 1.24 |
| DLSS RR | .285 | .054 | 1.84 |

Hybrid's high reverse-time response indicates spatial spread or bias as well as temporal carryover. RR has the largest lag estimate and still leaves comparatively little old-edge residue. The long-window recipes add two training-only terms. The first penalizes retained local contrast at four and eight frames on slowly moving first hits where the structure has disappeared. Subtracting neighborhood brightness reduces sensitivity to a broad change in illumination. The second matches the signed high-frequency pattern in 8 × 8 patches with an energy-normalized error. Neither adds inference operations.

```bash
python -m rill.studies.exposure "$EV" "$RUN/exposure.csv"
python -m rill.studies.mirror "$EV" "$RUN/mirror.csv" rill/work/{reveal,trace,dense,surf,hybrid}.pt
python -m rill.studies.resolution "$EV" "$RUN/continuity" rill/work/{trace,surf,hybrid}.pt --start 13
```

## Compact results

[16 scenes](../results/compact/means.csv) · [1080p timing](../results/compact/latency.json) · [Detailed line tests](../results/compact/resolution.csv) · [Color](../results/compact/color.csv) · [Mirror](../results/compact/mirror.csv) · [Reset and motion ablations](../results/compact/validation.csv)

Compact used 170,168 parameters and 10,000 updates. It took **4.70–4.73 ms** median, 4.78–4.88 ms p95 on the RTX 3090 with the optional FP16 TensorRT engine. These figures cover 480 calls per scene including preparation from device-resident FP32 passes, motion reprojection, output and the next state. FP16 eager PyTorch took 8.38–8.72 ms median. The maximum difference from FP32 PyTorch over the five-frame 1080p CPU ONNX check was .000156 or less. CPU, MPS and CUDA smoke tests passed. ROCm and Blender were not tested.

| 1-spp metric | Hybrid | Compact | ReLAX | RR |
|---|---:|---:|---:|---:|
| Strong edge transfer | .686 | .695 | .726 | .773 |
| Finest-band transfer | .306 | .290 | .458 | .335 |
| Grain | .03685 | .03674 | .03713 | .03443 |
| Mottle | .02128 | .02037 | .01876 | .01611 |
| Quiet patch pulse p95 | .02171 | .01914 | .02070 | .01232 |
| Vacated-edge residue on 8 scenes | .0628 | .0501 | .1090 | .0320 |
| tWarp_gt | .02105 | .02090 | .02159 | .01929 |
| Medusae line pair coverage | .583 | .523 | .332 | .583 |
| Alley line pair coverage | .373 | .340 | .559 | .672 |

The overall edge score masks a regression on fine lines. Compact loses some continuity on Medusae (local `rill/results/compact/crop16.png`) and the paving (local `rill/results/compact/crop15.png`). On Lightwell its mean isolated edge width was 3.59 px against 1.73 for RR. The pooled meter, new training procedure and smaller network together reduced scene 07 pulse from .1130 to .0446, still well above RR's .0146. Separate ablations would be required to attribute this improvement to exposure alone.

Compact's Medusae chroma error of .0596 was a substantial improvement over Hybrid's .0879. Saturation averaged .999 of reference, while the mean signed brightness error of −.088 still indicated underexposure. The [lighting step](../results/compact/step.csv) shows an excessive first-frame response of .919, compared with .247 for RR. Feeding a new frame too directly may explain some of the instability. The [validation measurements](../results/compact/validation.csv) confirm temporal state is doing useful work. Resetting it every frame increased tracked change error from .02385 to .04556. Suppressing motion alone increased it to .03284.

## What makes a thin line hard to recover

[Audit code](../studies/line_audit.py) · [Per-window counts](../results/line_audit.csv) · [Probe of the installed RR model](research.md#connected-strokes-and-memory)

The audit uses the same reference ridge and valley selector as the resolution test. It samples frames 7, 15, 23 and 31 of both 128 × 128 windows per training ID and every eighth frame starting at 7 on the test sequences. The scale comes from the first reference frame of each crop or test clip. The counts measure oriented sites, so a pixel can qualify in two directions. For a rough indicator of guide support, subtract the mean of the samples two pixels to either side. Require a peak above .05 in any diffuse channel or above .1 in normal vector length. For the 1-spp observation, count a close match if the signed peak in log intensity is between 50% and 150% of the reference peak. The test only uses the first sample in each training window.

| Sample | Oriented line sites | Sites per million pixels | Guide support | 1-spp close match |
|---|---:|---:|---:|---:|
| Training, 264 IDs | 49,574 | 1,433 | 90.3% | 28.9% |
| All 16 test clips | 54,699 | 869 | 77.0% | 27.8% |
| Lantern Alley | 27,012 | 6,870 | 90.3% | 42.3% |
| Midnight Medusae | 16,337 | 4,155 | 76.5% | 7.9% |

Ten training IDs account for 70.3% of all selected sites. Forty-seven IDs have none in the sampled windows. The corpus contains many fine features overall but they are highly concentrated. Even among line sites selected on the reference, the noisy peak is far more often useful in Alley than on Medusae. A guide at the same location can still be unrelated to the observed lighting. These rates are descriptive, with different resolutions, crop sizes and exposure estimates across splits.

### Follow-up tests

The independent readout and augmentation passed a four-update CUDA graph smoke test using three training IDs, both regions, 24 frames, batch one and all 22 validation windows. A first attempt with a 3.77 GiB process limit reached validation but ran out of allocator space. The same test passed with a 5.31 GiB limit. This limit applied only to the short concurrent check. Use the actual run logs for the full training memory footprint. A synthetic one-update checkpoint also passed CPU and MPS inference checks.

* **Swiftcontrol and Swiftlines** start from exactly the same Swift checkpoint. Each uses 4,000 steps, 24 frames, the same seed, bank rotation, crop schedule and optimizer. Use the fixed final step for both. The only intentional change is the [line loss](../train.py). It supervises signed curvature on ridges or valleys in the clean training target. It permits diagonal support, requires a similar sign in both neighboring rows and limits the influence of a rare event on a quiet crop. A missing line and an over-bright one both incur error. This term adds no inference work. Compare paired changes in coverage, false texture, color, trails and pulse. Scores that combine different terms are not comparable.
* **Split** starts from Swift with the same line supervision and a separate learned readout. A 16-channel stride-one stem shares the input load across eight memory logits and eight new native features. The latter combine with decoded context before a 3 × 3 convolution predicts RGB and common exposure residuals in normalized log space. This gives the readout a 5 × 5 native footprint alongside the wider contextual features. Memory stays at five channels per pixel. The new readout initially adds zero. Changing the display branch alone leaves the next state exactly unchanged. Training still updates the shared features through both outputs. A separate readout gives the model the option of showing a new highlight immediately and storing less of it.
* **Streak** continues Split for 6,000 steps. In 30% of training batches it adds a [random curved light](../training/caustics.py) with a varying angle, width, color, speed and lifetime over unmodified first-hit guides. The reference receives the expected radiance. Each noisy realization sees an independent Bernoulli event with inverse probability weighting or a deterministic highlight. This is a training approximation. The original renders stay unchanged. Compare transfer on unmodified validation clips, moving reflections and actual paving. Success on the artificial strokes alone would be insufficient.

The wider test renders use exactly the same inputs and reference for all three new plates of each scene. The upper rows, left to right, are Compact / Long / Fastlong in the long directory, Swift / Swiftcontrol / Swiftlines in swift and Hybrid / Split / Streak in split. Each lower row contains ReLAX, RR and reference. The three control rows were checked for byte equality on both scenes. 1080p Alley (local `rill/results/swift/native15.png`) · 1080p Medusae (local `rill/results/swift/native16.png`)

Separate rerenders with the same seeds can differ. The reference panels of the earlier detail and hybrid renders differed by an average of 2.30 display levels on the 0–255 scale for Alley. This check is on tone-mapped stills, so both sample variation and exposure can contribute. Use matching rows. The [final verification script](../final_plates.sh) renders each native scene once across all 15 models and three controls. The 512 × 512 stress tests always reuse the same archived evidence.

```bash
python -m rill.studies.line_audit "$BANK" "$EV" "$RUN/line_audit.csv"
python -m rill.studies.strokes "$RUN/strokes_long.csv" rill/work/{long,fastlong,swift,swiftcontrol,swiftlines}.pt
python -m rill.studies.strokes "$RUN/strokes_split.csv" rill/work/{split,streak}.pt
for scene in 15_lantern_alley 16_midnight_medusae; do
  python -m rill.studies.widescreen "$scene" rill/results/long rill/work/{compact,long,fastlong}.pt \
    --extra rill/results/swift rill/work/{swift,swiftcontrol,swiftlines}.pt \
    --extra rill/results/split rill/work/{hybrid,split,streak}.pt
done
```

## Longer training and Swift

[Long](../results/long/means.csv) · [Fastlong](../results/fastlong/means.csv) · [Swift](../results/swift/means.csv) · [Viewer](../compare.html)

Long completed 20,000 updates with the best validation checkpoint at 18,000. Fastlong and Swift selected their last steps at 16,000 and 8,000 updates respectively. Long inherits Hybrid's attention. Fastlong and Swift have no attention operation. Swift keeps native memory and prediction, with a 640 × 360 context grid for 1080p. Its 176,032 parameters slightly exceed Compact's 170,168 despite being faster. The spatial cost of applying the weights matters here.

| Metric | Long | Fastlong | Swift | ReLAX | RR |
|---|---:|---:|---:|---:|---:|
| RTX 3090 median GPU ms, 1080p | 6.72–6.79 | 4.69 | 3.29–3.33 | — | — |
| Strong edge transfer | .705 | .716 | .673 | .726 | .773 |
| Finest-band transfer | .346 | .335 | .302 | .458 | .335 |
| Grain | .03651 | .03621 | .03676 | .03713 | .03443 |
| Mottle | .02034 | .02012 | .02077 | .01876 | .01611 |
| Quiet patch pulse p95 | .02250 | .02124 | .02099 | .02070 | .01232 |
| Vacated-edge residue on 8 scenes | .0536 | .0512 | .0559 | .1090 | .0320 |
| Mirror residue after four frames | .453 | .492 | .498 | .484 | .285 |
| tWarp_gt | .02121 | .02100 | .02112 | .02159 | .01929 |
| Alley adjacent line coverage | .355 | .410 | .348 | .559 | .672 |
| Medusae adjacent line coverage | .626 | .524 | .622 | .332 | .583 |
| Medusae patch chroma error | .0794 | .0630 | .0527 | .0588 | .0618 |

Each timing uses 480 calls per scene after warm-up. [Swift](../results/swift/latency.json) reached 3.37–3.40 ms p95 with FP16 TensorRT. Its eager PyTorch medians were 7.07–7.20 ms. [Long](../results/long/latency.json) and [Fastlong](../results/fastlong/latency.json) retained the costs of their parent networks. All three passed CPU, Apple MPS and CUDA checks. The maximum absolute differences on the recurrent five-frame FP32 1080p CPU ONNX checks were .000045, .000199 and .000216 or less for Long, Fastlong and Swift respectively.

* **Swift** cuts around 30% off Compact's GPU time and halves Hybrid's time. Medusae (local `rill/results/swift/crop16.png`) has better patch color and line coverage than Compact. The strength of individual lines varies, with visible speckles and evenly spaced bright spots. The measured coverage advantage over RR does not capture those distractions. The paving (local `rill/results/swift/crop15.png`) is still conspicuously soft. [Lightwell](../results/swift/resolution.csv) has 3.25 px edge width against 1.73 for RR. The [lighting step](../results/swift/step.csv) draws an immediate .813 response versus RR's .247.
* **Fastlong** gives the strongest aggregate edge transfer of these three. Although its finest-band transfer nearly equals RR across scenes, it recovers much less of the paving (local `rill/results/fastlong/crop15.png`). Its quiet-patch error increased from Compact's .01914 to .02124. More training alone has not resolved the quality gap.
* **Long** shows the strongest Medusae threads (local `rill/results/long/crop16.png`) but also visible discontinuities, oversaturated highlights and the highest latency. On scene 07 the quiet pulse was .1093 versus .0146 for RR. This remains a major outlier.

The [Swift layer profile](../results/swift/profile.csv) puts the largest single cost in grid sampling and feature preparation at .51 ms. The native convolution with the context addition took .26 ms and the transposed convolution .21 ms. The native 3 × 3 prediction alone accounts for under a tenth of the summed layer medians. Removing native history or detail to meet the last fraction of a millisecond would risk losing a primary strength of this family.

The [Long mirror test](../results/long/mirror.csv) improved from Hybrid's .533 to .453. [Fastlong](../results/fastlong/mirror.csv) regressed from Compact's .461 to .492. [Swift](../results/swift/mirror.csv) reached .498. Reverse-time controls of .291, .319 and .290 remain much higher than RR's .054. Part of the observed residual is spatial spread. Matching RR's delay with one global temporal gate would leave this problem unresolved.

### Does moving the pixel grid explain the softness?

[Horizontal shift probe](../studies/phase.py) · [All offsets](../results/phase.csv)

On Alley and Medusae, translate the same noisy frames and all pixel guides together by a constant horizontal offset. Keep the camera metadata, first-hit vector components and noise unchanged. Undo the translation on the output. Use frames 68–79 with empty history at 68 and measure the last four. The outer 96 pixels are omitted to limit the effects of wrapping. Camera-derived quantities may still depend on absolute screen position in vendor integrations.

For each interior pixel subtract the mean of the immediate left and right neighbors in reference-normalized log intensity. Select absolute reference responses over .20. Signed transfer divides the sum of output responses times the reference sign by absolute reference response summed over those sites. To measure origin sensitivity, sum the absolute change in output response after realigning the images and divide by the same denominator. Lower sensitivity can result from blur, so compare it alongside transfer. These are short, horizontal detail probes with a different mask from the isolated line test.

| Scene and method | Transfer | Change at 1 px | 3 px | 8 px | 12 px | 24 px |
|---|---:|---:|---:|---:|---:|---:|
| Alley, Compact | .211 | .080 | .082 | .0002 | .021 | .0002 |
| Alley, Swift | .247 | .082 | .059 | .089 | .0008 | .0002 |
| Alley, RR | .371 | .094 | .098 | .033 | .045 | .033 |
| Medusae, Compact | .258 | .072 | .074 | .0003 | .024 | .0003 |
| Medusae, Swift | .342 | .073 | .037 | .075 | .0005 | .0003 |
| Medusae, RR | .373 | .093 | .095 | .041 | .052 | .041 |

The origin matters. Compact's differences almost vanish at multiples of eight. Swift shows minima at 12 and 24, corresponding to its deepest stride. The 8 × 8 exposure meter also realigns at 24. A one-pixel shift changes the results even when a model has a per-pixel history. RR also shows measurable phase sensitivity and still recovers substantially higher contrast on the paving. These results leave a large role for the learned selection of detail from present and historical evidence.

```bash
python -m rill.studies.phase "$RUN/phase.csv" rill/work/{hybrid,compact,long,fastlong,swift}.pt --controls
```

### Recall experiment

The mirror results motivate a test of what the network remembers beyond the previous displayed color. Recall uses a sixth full-resolution state channel. In Swift, the shared brightness and three RGB outputs are linear before summation. The [conversion](../train.py) adds the shared weights and bias into each RGB row of both the native stem and the transposed convolution. This frees a logit for a signed, tanh-bounded memory value. It is zero at conversion. The same warp transports this feature with the other five planes. The input to the network is the sum of coverage and the new feature. The radiance update still uses exact geometric coverage. The number of parameters and convolutions is unchanged. History adds about 7.9 MiB at 1080p.

The run starts at Swift with the same seed, data, training schedule, line loss and fixed 4,000-step endpoint as Swiftlines. Folding changes floating-point order and optimization of the RGB rows. A separate [validation ablation](../training/validation.py) zeros only the extra channel between frames of the trained model to isolate whether it uses the learned memory. There is no assumption that the feature learns confidence specifically. Compare pulse, mirror residue, line coverage and latency with Swiftlines before deciding if the extra channel is justified.

```bash
python -m rill.studies.strokes "$RUN/strokes_recall.csv" rill/work/recall.pt
python -m rill.studies.phase "$RUN/phase_final.csv" rill/work/{swiftcontrol,swiftlines,split,streak,recall}.pt
for scene in 15_lantern_alley 16_midnight_medusae; do
  python -m rill.studies.widescreen "$scene" rill/results/recall rill/work/{swiftlines,recall,streak}.pt
done
```

## What line supervision changed

[Control](../results/swiftcontrol/test.csv) · [Line loss](../results/swiftlines/test.csv) · [Separate display](../results/split/test.csv) · [Crops](../compare.html)

The two matched 4,000-step continuations gave a consistent tradeoff. Adding line supervision increased strong edge transfer and finest-band transfer in **all 16 scenes**. Quiet patch pulse and tracked temporal error also worsened in **all 16 scenes**. In the 22 validation windows, edge transfer improved in 20, while disagreement between independent noisy draws increased in 21. These are paired scene counts from one training seed.

| Metric | Swiftcontrol | Swiftlines | Split | ReLAX | RR |
|---|---:|---:|---:|---:|---:|
| RTX 3090 median GPU ms, 1080p | 3.31–3.36 | 3.31–3.36 | 4.09–4.11 | — | — |
| Strong edge transfer | .669 | .682 | .683 | .726 | .773 |
| Finest-band transfer | .294 | .306 | .307 | .458 | .335 |
| Quiet patch pulse p95 | .01871 | .01934 | .01903 | .02070 | .01232 |
| tWarp_gt | .02073 | .02090 | .02091 | .02159 | .01929 |
| Four-frame mirror residue | .518 | .512 | .515 | .484 | .285 |
| Vacated-edge residue on 8 scenes | .0612 | .0637 | .0606 | .1090 | .0320 |
| Alley adjacent line coverage | .348 | .400 | .410 | .559 | .672 |
| Medusae adjacent line coverage | .616 | .643 | .644 | .332 | .583 |
| Medusae patch chroma error | .0516 | .0535 | .0544 | .0588 | .0618 |

[Swiftlines](../results/swiftlines/resolution.csv) improved adjacent coverage by 15% relative to the control on Alley without measurable cost in the [timing](../results/swiftlines/latency.json). Many paving joints remain too soft, particularly in the foreground. Bright isolated spots still interrupt the Medusae strands. [Split](../results/split/latency.json) cost about .76 ms more. Its quiet patch pulse improved over Swiftlines in 15 of 16 scenes, but the mean difference was just .00031. Its mirror score did not improve. These differences do not justify the added cost on their own. All three passed CPU, Apple MPS, CUDA and 1080p CPU ONNX checks.

The [controlled stroke tests](../results/strokes_long.csv) show why a line score alone can mislead. The table gives projected response to the added contrast on the last active frame. The final column measures the signed contrast one frame after removal at the last position of the moving line.

| Model | Steady | Scattered | Moving | Flash | Moving after removal |
|---|---:|---:|---:|---:|---:|
| Long | .1199 | .0159 | .0445 | .0486 | .0317 |
| Fastlong | .0807 | .0176 | .0202 | .0222 | .0148 |
| Swift | .0485 | .0212 | .0132 | .0142 | .0091 |
| Swiftcontrol | .0406 | .0180 | .0086 | .0104 | .0061 |
| Swiftlines | .0494 | .0216 | .0101 | .0127 | .0071 |
| ReLAX | .0079 | .0026 | .0018 | .0010 | .0018 |
| RR | .4883 | .0048 | .3239 | .2293 | .0187 |

Swiftlines responds more to both the connected line and the scattered pattern. The ratio between them remains near 2.3. RR separates them by roughly a factor of 100. Swiftlines retains about 70% of its very weak moving response into the next frame, compared with about 6% for RR. The absolute residual alone would reward suppressing the entire feature.

### Reflection sequence and Streak

Matched frames (local `rill/results/trails.png`) · [Interactive comparison](../compare.html) · [Generation script](../reports/trail_sheet.py) · [Streak scores](../results/streak/means.csv) · [Streak timing](../results/streak/latency.json)

Select **Mirror Gallery · Reflection sequence** in the viewer. The slider follows the same 128 × 128 crop every two frames from 16 to 28. The pale ring emerges from behind the orange ring. RR separates the two relatively quickly. Most Rill variants blend their colors together for several frames and leave bright or dark speckles behind. ReLAX smears most of the reflection in the background. The stills show just this interval and the [mirror score](../results/streak/mirror.csv) covers all eligible sites during the hold.

The crop was chosen using only the reference and the panel mask. Over the four-frame residue sites, count events inside 64 × 64 windows on a 16-pixel grid over five successive current frames. The densest region was centered at (272, 224) during frames 20–24, with 130 of the 643 eligible events. The displayed crop doubles that window size for context and uses the same exposure as the full-sequence preview.

Streak completed 6,000 continuation steps. Step 5,000 had the best validation score. The four-frame mirror residue decreased from .515 for Split to .445. RR is at .285. Average strong edge transfer rose from .683 to .692. The cost was higher quiet-patch pulse in 14 of 16 scenes, from .01903 to .02178 overall. Medusae (local `rill/results/streak/crop16.png`) line transfer increased to .963 but bright spots are still conspicuous. Alley (local `rill/results/streak/crop15.png`) pair coverage decreased from .410 to .395. Because the run also adds training time, these results cannot attribute the changes solely to synthetic highlights.

On the [stroke test](../results/strokes_split.csv), Split gave .0524 steady line response, .0233 scattered and .0110 moving. Streak reached .0782 steady, .0229 scattered and .0184 moving. These are gains in selectivity. Yet Streak retained .0152 of the injected contrast one frame after removal of the moving line, about 83% of its prior response. RR retained about 6% and had shown the line much more strongly. A direct display path alone does not teach the desired difference in memory.

Streak took 4.13–4.15 ms median at 1080p. TensorRT logged rejected tactics during the Split and Streak builds. Both engines finished and ran 480 timed frames per clip. The larger of Streak's two maximum frame-mean absolute log RGB differences from eager FP16 was .000107 or less. This is a deployment agreement check on the short timing clips.

```bash
python -m rill.reports.trail_sheet "$EV" rill/results/trails.png rill/work/{surf,hybrid,compact,long,fastlong,swift,swiftcontrol,swiftlines,split,streak,recall,lag}.pt
```

### Can a slower lighting target recover stability?

The [Swiftlines lighting step](../results/swiftlines/step.csv) elicited .901 immediate response, close to the control's .912. RR gave .247. The final matched run, Lag, tests whether the training targets encourage an excessively quick reaction. It repeats Swiftlines at the same seed, data order, losses and 4,000 updates. On the 35% of training batches with a synthetic broad change, the noisy views still change instantly. The target's artificial log gain now ramps as 1 − exp(−n / 4.5), with n starting at one on the first affected frame. This applies only to the injected change. The underlying scene, geometry and actual reference motion keep their original timing. The label adjustment uses an assumed time constant. Validation, test data and the network are unchanged.

Check patch pulse, motion error, mirror residue and recovery of transient detail together. Matching one synthetic step directly would not establish better stability on actual content. The separate square and stroke probes use different signals and test the same network with unmodified render guides.

```bash
python -m rill.studies.strokes "$RUN/strokes_lag.csv" rill/work/lag.pt
python -m rill.studies.support "$RUN/support_final.csv" rill/work/{swiftcontrol,swiftlines,split,streak,recall,lag}.pt
for scene in 15_lantern_alley 16_midnight_medusae; do
  python -m rill.studies.widescreen "$scene" rill/results/lag rill/work/{swiftcontrol,swiftlines,lag}.pt
done
```

## Final comparison

[Compare the renders](../compare.html) · Alley at 1080p (local `rill/results/matched/native15.png`) · Medusae at 1080p (local `rill/results/matched/native16.png`) · Mirror sequence (local `rill/results/trails.png`) · [All measurements](../results/comparison.csv)

**Recall** is my pick for the next iteration when about 3.4 ms is acceptable. **Reveal** is the choice for a firm 3 ms limit. Recall keeps the original pixel grid for RGB, the learned memory and the local update, with a much cheaper strided context path. It improves edge transfer and reduces old-edge residue relative to Reveal, at the expense of slightly more flicker in quiet patches. Its gains over Swiftlines are small and based on one training seed. The 16 stress scenes informed development. They cannot establish generalization to fresh content.

The table gives equal weight to each 512 × 512 clip, with 120 frames at 1 spp. Edge is signed contrast transfer on strong reference edges. Pulse is the 95th percentile of quiet 8 × 8 patch change error per scene. Warp is motion-aligned temporal error. Old edge is the signed two-frame residue on the eight clips with enough vacated sites. Mirror is a separate four-frame test on 643 reflection events in Gallery. Lower is preferable in the error and residue columns here. Near-zero residue can also result from losing the feature entirely.

| Model | Edge ↑ | Pulse ↓ | Warp ↓ | Old edge ↓ | Mirror ↓ |
|---|---:|---:|---:|---:|---:|
| Reveal | .594 | .01837 | .02181 | .098 | .581 |
| Swiftlines | .682 | .01934 | .02091 | .064 | .511 |
| Recall | .685 | .01927 | .02091 | .058 | .494 |
| Lag | .682 | .01935 | .02086 | .070 | .478 |
| Streak | .692 | .02178 | .02124 | .057 | .445 |
| Fastlong | .716 | .02124 | .02100 | .051 | .492 |
| NRD ReLAX | .726 | .02071 | .02159 | .109 | .484 |
| DLSS RR | .773 | .012315 | .01929 | .032 | .285 |

Recall had less quiet-patch flicker than ReLAX in 12 scenes and more than RR in all 16. It transferred more edge contrast than ReLAX in six scenes and more than RR in two. ReLAX ran on Combined through the project's diffuse adapter. On moving hair, the [two-frame residue](../results/recall/test.csv) was .279 for Recall and .098 for RR on just 130 events. The [mirror test](../results/recall/mirror.csv) also shows substantial reverse-time contamination (.324 versus .054 for RR). Spatial spread contributes to this effect. In the viewer, step from frame 20 to 26 to see the pale and orange rings blend together.

On the [three most challenging lighting clips, 14–16](../results/recall/means.csv), Recall's pulse was .03631, close to ReLAX at .03614 and well above RR at .02163. Edge transfer was .529, up from Reveal's .408 but below ReLAX at .572 and RR at .651. The full-suite flicker advantage over ReLAX does not extend to this subset.

### What the last two experiments bought

* **Extra state.** Clearing just the new feature in [Recall validation](../results/recall/validation.csv) raised the log color error from .0570 to .0593, disagreement between independent ray draws from .01548 to .01583 and mottling from .01841 to .01883. Edge transfer barely changed (.78579 to .78520). Tracked change error improved slightly when cleared (.02446 to .02431). The extra state helps color and noise, with little evidence for better motion handling. Clearing the entire state increased tracked error to .04408.
* **Slower targets.** Lag reduced the [immediate lighting response](../results/lag/step.csv) from .901 for Swiftlines to .725. RR gave .247. Four frames after removal Lag retained .266, Swiftlines .196 and RR .403. Average quiet-patch flicker hardly changed. Lag lowered mirror residue but increased general old-edge residue and [Alley chroma error](../results/lag/color.csv) from .0513 to .0686. A uniform preference for more lag appears insufficient.
* **Color and continuity.** Recall's [patch chroma errors](../results/recall/color.csv) were .0517 on Alley and .0539 on Medusae. Medusae saturation was 1.052 times the reference. The native render shows pink tentacles where Surf looked nearly white. Thin strands still break into bright dots. On the 512 × 512 clips [adjacent line coverage](../results/recall/resolution.csv) was .630 on Medusae versus .583 for RR, yet RR draws cleaner continuous lines. On Alley the difference is obvious in both measures and pictures, with .403 coverage versus .672. A high line score alone can reward noisy contrast.
* **Downsampling.** Shifting inputs by a pixel changed Recall's [fine detail](../results/phase_final.csv) by .083 on Alley and .082 on Medusae. A native history alone did not remove the phase effect. The earlier [shift test](#does-moving-the-pixel-grid-explain-the-softness) also found it in RR. Stride matters, but it does not explain the entire soft appearance.

### The largest gap is selective response

On the [square probe](../results/support_final.csv), the first and eighth responses to a 64-pixel square were .483 and .775 for Recall, close to .508 and .757 for RR. Shrink the square to two pixels and Recall retained .045 on the eighth frame versus .005 for RR. Now use one-pixel-wide connected lines. The behavior reverses. Each stroke is 24 pixels tall. The scattered control preserves added energy, and the moving stroke advances one pixel per frame with unchanged guides. These are controlled interventions on the installed models, independent of the test-scene scores.

| Model | Steady | Scattered | Moving | First frame after removal of moving stroke |
|---|---:|---:|---:|---:|
| [Recall](../results/strokes_recall.csv) | .0605 | .0218 | .0127 | .0097 |
| [Lag](../results/strokes_lag.csv) | .0534 | .0222 | .0112 | .0080 |
| ReLAX | .0079 | .0026 | .0018 | .0018 |
| DLSS RR | .4883 | .0048 | .3239 | .0187 |

RR's moving-line response was about 25× Recall's. At the old location, RR retained about 6% of that response into the next frame and Recall retained 76%. Both the absolute strength and the retained fraction matter. A useful next experiment would train on matched connected and scattered signals with identical energy, moving independently of first-hit motion. Separate losses could supervise the visible line and the vacated location. The [training audit](#what-makes-a-thin-line-hard-to-recover) suggests rebalancing existing windows before spending disk on more renders. These behavioral tests cannot identify proprietary layers.

### Timing and verification

[Recall timing](../results/recall/latency.json) · [Lag timing](../results/lag/latency.json) · [Reveal timing](../results/reveal/latency.json) · [Timing code](../benchmark.py) · [Final render script](../final_plates.sh)

On the RTX 3090, the optional TensorRT engine uses FP16 convolutions and includes work from device-resident interleaved FP32 passes to RGB and next state, excluding renderer and host transfers. Each median and p95 below uses 480 calls per scene at 1920 × 1080 after warm-up. These timing clips are Gallery and Lightwell. The separate [earlier RR timings](../../temporal_denoiser/runs/fast02/native_comparison.md) used different windows.

| Model | Gallery p50 / p95 ms | Lightwell p50 / p95 ms | Eager FP16 medians ms |
|---|---:|---:|---:|
| Reveal | 2.747 / 2.780 | 2.748 / 2.775 | 4.59 / 4.61 |
| Recall | 3.330 / 3.435 | 3.378 / 3.415 | 7.09 / 7.24 |
| Lag | 3.296 / 3.416 | 3.347 / 3.378 | 7.07 / 7.21 |

The largest frame-mean absolute log RGB difference between Recall's reloaded engine and CUDA eager was .000103. The standard PyTorch weights passed CPU, Apple MPS and CUDA checks. The fixed-size 1080p FP32 ONNX graph ran for five recurrent frames on CPU with maximum absolute RGB differences of .000212 or less for Recall and .000210 or less for Lag. ROCm and Blender execution remain untested.

After all renders completed, a fresh CUDA replay from the saved Reveal, Recall and Lag checkpoints reproduced every recorded test metric exactly across 48 sequences. All 19 Rill reports have identical per-scene RR and ReLAX controls. The 1080p viewer uses a single render per scene for 15 models, both baselines and an independent 128-spp reference. Each crop is from frame 79 after a start at 68. The reference is visibly noisy. The mirror sheet holds seven frames for each of 15 rows. All 221 viewer selections were checked for valid crop coordinates.

Run `python -m rill.reports.comparison > rill/results/comparison.csv` from the project root to rebuild the table offline. Missing cells indicate an unmeasured quantity. The [script](../reports/comparison.py) checks the source controls and recomputes scene means before joining the motion, color and speed results.
