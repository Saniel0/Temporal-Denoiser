# DaND stability and the cost of following a changing light

[Overview](../../README.md#stability-and-changing-light) · [Per-scene scores](../results/playback_metrics.csv) · [Measurement code](../reports/playback_metrics.py) · [Capture manifest](../results/dand.js)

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

### Matched Medusae comparisons

The [four-way animation](../../docs/media/dand.webp) and [OIDN-High comparison](../../docs/media/oidn.webp) show the same first-ray sequence and frame interval. The headline percentages use the entire measured portion of the shot, frames 16–119. With 33,766 accepted block and frame pairs, DaND scored 3.964, NPPD-Small 5.012, OptiX 4.998 and RR 3.873. Relative to each comparator, DaND's error was 20.9% lower than NPPD-Small's, 20.7% lower than OptiX's and 2.4% higher than RR's.

On the same shot OIDN-High scored 7.998. The 50.4% drop to DaND combines changes to training, accumulation, spatial reconstruction and reuse of the previous denoised frame. Across the 16 scene means at 1 spp the corresponding reduction is 47.6%. These percentages describe variation in quiet blocks and do not measure edge fidelity.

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

## Limits and replay

These are screen-space measurements of tone-mapped H.264 playback. Quantization, chroma subsampling and block compression affect them. Averaging reduces grain sensitivity and can conceal errors in narrow edges. Motion through a region of constant color can pass the quiet mask. A blurred result or frozen prediction can score well there. Read these numbers with the [moving-edge study](edges.md), [lighting controls](lighting.md) and [original HDR benchmarks](../../docs/03_dataset_and_benchmark_design.md). The single Lightwell transition cannot establish response on other light paths, other presets or game engines. No statistical significance test was performed.

From the project root on the render server run `python -m rill.reports.playback_metrics`. The two passes on the released standard collection produced byte-identical CSVs. With fresh encodes, regenerate the manifest using the [release procedure](../release.md) first.
