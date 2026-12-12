# Reading the DaND stability scores

[Back to the comparisons](../../README.md#stability-and-changing-light)

A denoiser should keep a wall steady when the light stays still and change its color when a lamp moves. Holding on to old frames can help with the first task and hurt the second. The table measures both.

| Column | What it tells you | Where we measure it |
|---|---|---|
| Quiet error ↓ | How much the image fluctuates when the reference barely changes | All 16 scenes, weighted equally |
| Lightwell error ↓ | How closely the image follows a real lighting change | Chromatic Lightwell during the opening camera hold |
| Delay | How many frames the lighting response appears to lag behind the reference | The same Lightwell transition |

**Lower error is better.** A shorter delay means a quicker response. Delay describes the image you see, independently of how long the GPU takes to produce it. Both errors use RGB display values from 0 to 255. They measure different changes, so compare numbers within a column.

## Quiet error

Imagine a small patch of wall. Over four frames, the red channel gets one unit brighter in the reference and six units brighter in the denoised image. That channel contributes **five units of error**. A constant color offset cancels out.

We divide each frame into 8 × 8 pixel blocks. A block counts as quiet if none of its average red, green or blue values changes by more than three units in the 1,024-spp reference. We average the absolute change errors over those blocks and channels, then give each scene equal weight. We start scoring at frame 16 to let the denoiser build up history.

The score measures flicker in quiet areas. Blur can also make the number smaller, even when it removes detail. The [moving-edge study](../../rill/docs/edges.md) tests that separately.

## Lightwell error and delay

The camera stays still while the light changes color. We score patches where at least one reference channel changes by 40 units or more during frames 10–58.

- **Lightwell error** compares the color change over eight frames with the change in the reference. A late response or a muted color shift raises the error.
- **Delay** finds the closest match between the denoised sequence and the reference shifted back by zero through twelve frames. We remove each patch’s average color first so a constant tint has less influence on the result.

At 1 spp, DaND’s estimated delay was **three frames** and DLSS Ray Reconstruction’s was **five**. At 24 fps the difference is about 83 milliseconds of scene time. At 4 spp both had a three-frame delay, yet DaND still had lower Lightwell error. Two methods can follow a light at the same speed and reproduce different amounts of the change.

## Scope of the comparison

At both 1 and 4 spp, DLSS RR had the lowest average quiet error. NPPD-Small responded fastest in Lightwell. DaND had lower quiet error than NPPD-Small in 14 of 16 scenes at each sample count. The Lightwell results describe one lighting transition.

We measured the original tone-mapped comparison videos at 24 fps, before resizing them for the README. Compression can affect small differences. The five previews per sample count are a selection from the full suite. NPPD-Small used its nearest published checkpoint, trained at 2 spp, for the single-sample input and its 4-spp checkpoint for the four-sample input.

[Detailed protocol and caveats](../../rill/docs/playback.md) · [Per-scene scores](../../rill/results/playback_metrics.csv) · [Measurement code](../../rill/reports/playback_metrics.py)
