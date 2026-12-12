# What the installed Ray Reconstruction models execute

[Launch records](../results/rr_stages/launches.json) · [Profiler](../studies/rr_launches.py) · [One-frame perturbations](../results/rr_stages/edges.csv) · [Earlier tests of presets and lighting](research.md) · [Medium-scale contrast](contrast.md)

## Version used in the comparison videos

The gallery labels the NVIDIA baseline **DLSS 4.5 Ray Reconstruction**. NVIDIA identifies [DLSS 4.5 RR](https://www.nvidia.com/en-us/geforce/news/gamescom-2026-dlss-4-5-ray-reconstruction-release-announcements-trailers/) as its second-generation transformer. The [NGX header used in this project](https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/include/nvsdk_ngx_defs_dlssd.h#L44) identifies preset F as the default RR2 model. The release name and the installed Linux library build number describe different things.

The [adapter](../../src/baselines/dlss_rr_native.cpp) requests native-resolution DLAA and leaves the preset at the NGX default. The [recorded probe](../results/rr_stages/launches.json) produced identical output SHA-256 hashes for the default and preset F at both 512 × 512 and 1920 × 1080. The installed `libnvidia-ngx-builtin-dlssd.so.310.9.0` on driver `620.85.02` matched the probe’s library hash when the videos were prepared. This identifies the path on the capture machine. A newer driver may select a different default.

## Direct measurements on the RTX 3090

I inspected the active Linux driver library, its exported NGX interfaces and its embedded CUDA kernel names. A list of names alone includes kernels that might never run. I then traced four actual frames for each DLAA hint with torch.profiler and CUPTI using the project's NGX adapter. The library was libnvidia-ngx-builtin-dlssd.so.310.9.0, SHA-256 c220c87263770cd732e4f391d70d37e9a7a3d51de4ed6ee940dafa79cfa5a559. The four 512 × 512 inputs are frames 0–3 of Lightwell. For the 1920 × 1080 scheduling check I tiled their input arrays. The latter is a shape probe. No quality or latency figure comes from the tiled images.

| Hint | 512 launches on frame 0 / later | 1080p launches on frame 0 / later | Host to device bytes | Observed family |
|---|---:|---:|---:|---|
| [D](../results/rr_stages/preset4_512x512.csv) | 16 / 16 | 17 / 17 | 5,084,032 | swin and hkpn with diamond_wallaby variants |
| [E](../results/rr_stages/preset5_512x512.csv) | 16 / 16 | 17 / 17 | 5,088,128 | swin and hkpn |
| [F](../results/rr_stages/preset6_512x512.csv) | 23 / 22 | 27 / 26 | 6,281,408 | rr2 |
| [Default](../results/rr_stages/preset0_512x512.csv) | 23 / 22 | 27 / 26 | 6,281,408 | rr2 |

Default and F produced identical output hashes at both sizes. D and E were distinct. The transfer totals exclude image copies into CUDA arrays. They stayed constant across the two image sizes. This is a measurement of traffic during feature creation and reconstruction. It does not identify a parameter count. No legacy CNN ran. The available [NGX header](https://github.com/NVIDIA/DLSS/blob/main/include/nvsdk_ngx_defs_dlssd.h) marks the early presets as removed.

**D and E.** Four exposure-related launches precede six encoder and five decoder launches labeled swin in the 512 trace. One hkpn output launch follows. D's first encoder, final decoder and output have a different suffix. An [independent implementation study of D and E on 310.7](https://git.mitgai.net/countervolts/d4r/blob/linux/engine/rr/README.md) describes a 4 × 4 cubic history lookup in D's output, along with a depth-based motion choice. The stage names and the 4,096-byte transfer difference are consistent with that older report. Our trace does not show the sampling taps or establish the same interpolation in F. See [D at 1080p](../results/rr_stages/preset4_1920x1080.csv) and [E at 1080p](../results/rr_stages/preset5_1920x1080.csv).

**Default and F.** After a reset there are two clear operations. On subsequent frames a separate pooled_history2 operation appears before exposure and the encoder. Its launch grid is 12 × 12 blocks at 512, and 45 × 26 at 1080p, both with 16 × 16 threads per block. The encoder has six progressively coarser launches. At 512 the first five grids are 65, 33, 17, 9 and 5 blocks on each side. The last is 3 × 2, then 2 × 3, alternating every frame. Five decoder scales each have two launches. At the finest scale the order is 65 × 64 followed by 64 × 65 on even frames, then reversed on odd frames. At [1080p](../results/rr_stages/preset0_1920x1080.csv) the pair is 241 × 136 and 240 × 137 and reverses the same way. [F](../results/rr_stages/preset6_1920x1080.csv) repeats the pattern. Postprocessing and downsampling have two launches each at 512 and four each at 1080p.

The reversal is direct evidence of alternating work assignment. The earlier [frozen-frame test](../results/optics/cadence.csv) looked for periodic output error, which is a different question. Alternating boundaries could reduce a repeated grid artifact, but the trace cannot show the image-space extent of an attention window. A grid counts work groups, not tokens. Isolated profiler rows repeat adjacent kernel names despite different launch dimensions and register counts, particularly at 1080p. Use the complete sequence and repeated runs. There is no reliable way here to read the trained gates, number of attention heads, state layout, or the exact display equation out of a launch name. A single kernel can also combine several network layers.

[NVIDIA's report](https://research.nvidia.com/labs/adlr/DLSS4/) describes reasoning over distant image and temporal samples. [Their denoising patent application](https://patents.google.com/patent/US20260203868A1/en) discusses recurrent features and changing the spatial grouping of attention. The traces support investigating multiscale history and overlap. They do not prove that the released models implement every detail in the patent.

## Does the edge follow the current guides or the history?

[Experiment](../studies/rr_edges.py) · [All 500 responses](../results/rr_stages/edges.csv)

On each of Mirror Gallery and Lightwell I ran frames 63–87 from empty history, then replayed the identical 1-spp data with a single change at frame 79. The guide experiment shifts all first-hit attributes one pixel right, leaving RGB and motion alone. The RGB experiment shifts just noisy color right. The motion experiment subtracts one from backward dx, so the history lookup samples one pixel farther left. Reset starts the sequence at frame 79. Runs with the same input gave zero measured response.

Measure in log intensity within two pixels of each material boundary where a one-pixel horizontal translation changes the reference by more than .04. Gain projects the unmodified output's one-pixel difference onto the matching reference difference. Other columns project the actual change caused by the perturbation onto that same reference difference. Units are fractions of reference contrast. The coefficients are sensitivities at one frame. They do not measure learned blend weights or sum to one.

| Object | Method | Gain | History shift | RGB shift | Guide shift |
|---|---|---:|---:|---:|---:|
| Glass | DLSS RR | .401 | .245 | .022 | .041 |
| Glass | ReLAX | .368 | −.009 | .016 | .266 |
| Glass | Lustre | .172 | .032 | .022 | .095 |
| Glass | Crest | .193 | .029 | .030 | .106 |
| Rings | DLSS RR | .509 | .175 | .155 | .087 |
| Rings | ReLAX | .444 | .033 | .061 | .378 |
| Rings | Lustre | .349 | .105 | .126 | .045 |
| Rings | Crest | .369 | .109 | .144 | .046 |

The RR glass edge moves much more with historical correspondence than Crest's. ReLAX moves more with current guides. On rings RR is sensitive to both current RGB and correspondence. At eight frames after a reset, the RMS difference from the uninterrupted run divided by reference edge RMS on glass is .218 for RR and .051 for Lustre and Crest. This agrees with a longer-lived state in RR. The comparison cannot tell us whether that state carries RGB, internal features or both. A wrongly shifted edge can itself indicate a failure to reject bad history. Multiple poses and new noise draws would be needed for general claims.

## After the server move

The timing trials finished before shutdown. The [rebuild](archives.md) resumed separately on Ethernet. The 264 temporary training windows and 16 original evaluation inputs were regenerated in shared memory using the [bank recipe](optics.md#reproduction-and-limits).

The [lighting study](lighting.md) follows up with the three installed RR presets, paired lighting steps, ablations of the interpolation and decoder, and learned short and long exposures.

## Separating render size from output size

The first traces above only varied the two resolutions together. To distinguish an input pyramid from a final output resize, the [second probe](../studies/rr_grid.py) changes the two dimensions independently in a temporary build of the host adapter. It uses DLAA for native, Quality for 1.5× and Performance for 2×. These are valid mode and shape pairs. Mode changes together with ratio, so this measures their combined effect. The installed library, driver and existing adapter remain unchanged. The four input frames are tiled as before. Use the results only to study dispatch geometry.

The [24 runs](../results/rr_grid/runs.json) comprise all six pairs below, each with default and hints D, E and F. The [automated check](../studies/rr_grid_check.py) compared all **96 frame traces** by frame number, launch order, grid, block dimensions, register count and shared memory. It avoids assuming every profiler label is accurate. The native and upscaling runs produce identical core signatures whenever the input size and hint match. For all six pairs the default and F hashes of the output match exactly.

| Render → target | First history grid | Six successive contracting grids | Finest expanding pair | Post / downsample grids, repeats each |
|---|---|---|---|---|
| 960×540 → 960×540 | 23×13 | 121×69, 61×35, 31×18, 16×9, 9×5, 4×3 | 120×69, 121×68 | 46×26 / 30×34, 2 |
| 960×540 → 1440×810 | 34×19 | same | same | 46×38 / 30×51, 3 |
| 960×540 → 1920×1080 | 45×26 | same | same | 46×51 / 30×68, 4 |
| 1280×720 → 1280×720 | 30×17 | 161×93, 81×47, 41×24, 21×12, 11×6, 5×4 | 160×93, 161×92 | 41×34 / 27×45, 3 |
| 1280×720 → 1920×1080 | 45×26 | same as 1280×720 native | same as 1280×720 native | 46×51 / 30×68, 4 |
| 1920×1080 → 1920×1080 | 45×26 | 241×137, 121×69, 61×35, 31×18, 16×9, 8×5 | 240×137, 241×136 | 46×51 / 30×68, 4 |

Values are **CUDA thread blocks** in frame 1 of default/F. See the [complete ordered grids](../results/rr_grid/grids.csv) for initialization and even/odd differences. At 1080p output the history and post grids are identical across three render sizes. The six contracting stages and five expanding stages change with render size. The pyramid is present even at native 1080p. D/E also have six contracting and five expanding stages. Their final HKPN transform launches 120×68, 160×90 and 240×135 blocks at 540p, 720p and 1080p inputs even with a common 1080p target. Their luma conversion tracks the target.

This is strong evidence for **multiscale processing with separate reconstruction work**. A uniformly full-resolution stack is a poor description of any of the observed paths. A 241×137 dispatch does not mean a 241×137 feature tensor. Fused work can preserve individual pixels and do multiple operations per block. The observations cannot settle the downsampling operator, an exact scale factor for any tensor, which values persist between frames, or where high-frequency detail first enters. The [public NGX definitions](https://github.com/NVIDIA/DLSS/blob/main/include/nvsdk_ngx_defs_dlssd.h) and installed hints did not give us a verified legacy CNN execution path. These measurements refer to [this specific build](../results/rr_grid/version.json).

For Rill, test a native reconstruction path and history that preserves both sides of an edge alongside large-context features. The [all-native control](capacity.md) tests whether keeping *all* layers at full resolution is worth the cost.

```bash
python -m rill.studies.rr_grid rill/results/rr_grid --presets 0 5 6 4
python -m rill.studies.rr_grid_check
```
