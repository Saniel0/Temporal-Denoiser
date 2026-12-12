# DaND stability and the cost of following a changing light

[Overview](../../README.md#dand) · [How to read the table](../../docs/metrics/README.md) · [Per-scene scores](../results/playback_metrics.csv) · [Measurement code](../reports/playback_metrics.py) · [Capture manifest](../results/dand.js)

## What the viewer shows

The questions are different. How much does a quiet region change while its reference stays still? How closely does a denoiser follow the light when the reference really changes? A slow response can improve the first number and hurt the second. We measured both on the same display output.

The inputs are the **32 standard ten-panel DaND videos** from the corrected suite. Each has 120 frames at 24 fps and a 1,024-spp reference. Each model sees the same low-sample input within a comparison. The script checks the movie's SHA-256 against the manifest before decoding. It removes the two 30-pixel label bars, averages each 512 × 512 panel into a 64 × 64 grid with FFmpeg's area filter, then reads RGB values on a 0–255 scale. There are nine input or method rows per scene and sample count, 288 rows in total. The README animations, screenshots and re-encoded comparison clips are excluded from measurement.

## Quiet regions across all 16 scenes

At each frame from 16 through 119 inclusive, compute the RGB difference from four frames earlier in each 8 × 8 block. Retain the block when the maximum absolute channel difference of the reference is at most 3 units. Subtract the reference difference from the model difference. Take the mean absolute value over selected blocks and channels for that scene. Average the 16 scene means equally, regardless of the number of selected blocks. Smaller values indicate less unexplained variation. The CSV also records the root mean square and the number of accepted block and frame pairs.

| Method | Mean at 1 spp | Mean at 4 spp | Scenes where DaND has lower error at 1 spp | At 4 spp |
|---|---:|---:|---:|---:|
| Unfiltered | 8.672 | 5.965 | 16 | 16 |
| A-SVGF | 3.393 | 2.214 | 16 | 15 |
| OIDN-High | 3.784 | 2.648 | 16 | 16 |
| NPPD-Small | 2.394 | 1.779 | 14 | 14 |
| OptiX-Temporal | 1.931 | 1.690 | 8 | 9 |
| DLSS RR | 1.584 | 1.490 | 1 | 2 |
| DaND | 1.981 | 1.642 | — | — |
| DaND-fast | 2.093 | 1.775 | 12 | 13 |

DaND has lower quiet-region error than NPPD-Small in 14 of 16 scenes at each sample count. For 1 spp, NPPD-Small runs the published `small_2_spp` weights on a single ray per pixel. For 4 spp it runs `small_4_spp`. See the [checkpoint and geometry guide tests](../../docs/03_dataset_and_benchmark_design.md). The small differences against OptiX go in opposite directions at 1 and 4 spp. On Lightwell specifically, DaND scores 2.655 and 2.350 against 3.246 and 3.015 for OptiX. RR scores 2.370 and 2.098 there.

### Midnight Medusae

The [four-way animation](../../docs/media/dand.webp) shows frames 36–107 of the 1-spp sequence. The reported percentages use the entire measured portion of the shot, frames 16–119. With 33,766 accepted block and frame pairs, DaND scored 3.964, NPPD-Small 5.012, OptiX 4.998 and RR 3.873. Relative to each comparator, DaND's error was 20.9% lower than NPPD-Small's, 20.7% lower than OptiX's and 2.4% higher than RR's.

### Volumetric Fog and God Rays

The [temporal comparison](../../docs/media/fog.webp) and [OIDN-High comparison](../../docs/media/oidn.mp4) use the same 1-spp input and exposure. The first shows alternate frames and the second shows all 120. The [still image](../../docs/media/oidn.png) shows frame 33 at the full panel resolution. Across 112,593 accepted block and frame pairs, the quiet-region errors were 3.084 for NPPD-Small, 3.095 for OptiX, 2.916 for DaND and 2.913 for RR. The 0.003 gap between DaND and RR is too small to draw a ranking from this encoded shot.

OIDN-High scored 4.250 on the same frames. The 31.4% drop to DaND combines changes to training, accumulation, spatial reconstruction and reuse of the previous denoised frame. Across the 16 scene means at 1 spp the corresponding reduction is 47.6%. These percentages describe variation in quiet blocks and do not measure edge fidelity.

## Chromatic Lightwell during the camera hold

The [scene recipe](../../src/rendering/scenarios.py) starts moving the camera at 0.49 of the 119-frame interval. Before that, a wall washer and spotlight move and fade from warm to cool. Use frames 10–58 after initial warm-up. Select a block if any reference channel spans at least 40 display units during this interval. That selects 4,079 of 4,096 locations at 1 spp and 4,081 at 4 spp. The small difference arises from separate reference video encodes. The mask is identical for every method within each movie.

* **Change error** uses the difference from eight frames earlier at frames 18–58. Take the mean absolute error against the corresponding reference changes. This penalizes wrong timing and magnitude.
* **Response gain** is the dot product of the model changes with the reference changes divided by the squared norm of the reference changes. A gain of one matches the reference along this direction. Noise and changes orthogonal to the reference can still be present.
* **Apparent delay** compares the 37 model frames from 22–58 with the same number of reference frames shifted back by each integer delay from zero to twelve. For each tested window subtract the temporal mean per block and color channel independently. Choose the delay minimizing mean absolute error. The CSV's `centered_mae` is the centered error at zero shift. This fit measures the sequence's response, independent of GPU execution time.

| Method | 1 spp change error ↓ | Gain | Delay in frames | 4 spp change error ↓ | Gain | Delay in frames |
|---|---:|---:|---:|---:|---:|---:|
| OptiX-Temporal | 8.233 | 0.721 | 4 | 7.848 | 0.736 | 4 |
| DLSS RR | 8.832 | 0.628 | 5 | 6.779 | 0.820 | 3 |
| **DaND** | **6.627** | **0.810** | **3** | **5.451** | **0.890** | **3** |
| DaND-fast | 5.518 | 0.908 | 2 | 5.424 | 0.901 | 3 |
| NPPD-Small | 5.413 | 0.964 | 1 | 4.104 | 0.977 | 1 |

DaND's change error is 25.0% lower than RR's at 1 spp and 19.6% lower at 4 spp. The two-frame difference at 1 spp corresponds to about 83 ms of scene time. At 4 spp the estimated delays agree. DaND-fast and NPPD-Small follow this transition even more closely, with more variation in quiet parts of the suite.

## Where DaND-fast loses detail

The [side-by-side video](../../docs/media/fast.mp4) selects two examples with higher quiet-region change error for the fast model. In scene 08 at 1 spp, DaND-fast scores 1.694 against 1.323 for DaND, an increase of 28.1%. In scene 05 at 4 spp it scores 1.743 against 1.401, up 24.4%. The matching reference panels help distinguish reflected highlights from isolated bright specks and show how the bars should separate from the checkerboard. These differences measure stability. The softness of the bars is a visual observation.

The broader 16-scene average goes from 1.981 to 2.093 at 1 spp and from 1.642 to 1.775 at 4 spp. The fast model can respond sooner in some shots, including the first 1-spp Lightwell transition above. Its [validation lag errors](../../temporal_denoiser/runs/fast02/README.md#training-and-temporal-stability) measure differences from reference changes, independently of any fitted delay.

## Limits and replay

These are screen-space measurements of tone-mapped H.264 playback. Quantization, chroma subsampling and block compression affect them. Averaging reduces grain sensitivity and can conceal errors in narrow edges. Motion through a region of constant color can pass the quiet mask. A blurred result or frozen prediction can score well there. Read these numbers with the [moving-edge study](edges.md), [lighting controls](lighting.md) and [original HDR benchmarks](../../docs/03_dataset_and_benchmark_design.md). The single Lightwell transition cannot establish response on other light paths, other presets or game engines. No statistical significance test was performed.

From the project root on the render server run `python -m rill.reports.playback_metrics`. The two passes on the released standard collection produced byte-identical CSVs. With fresh encodes, regenerate the manifest using the [release procedure](../release.md) first.
