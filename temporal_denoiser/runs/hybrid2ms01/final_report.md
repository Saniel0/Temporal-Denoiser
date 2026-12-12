# Final report on the 2 ms temporal denoiser

The selected checkpoint is **`phase4_compact_792`**, a 45,762-parameter hybrid built for averaged path-traced HDR frames. It completed every measured native 1080p GPU pass in less than 2 ms on the RTX 3090. Its clearest quality advantage over ReLAX is its response to a change in illumination. Residual mottling and loss of fine reflection detail remain visible, especially at 1 spp.

## What ran

The model receives Combined HDR, albedo, normal, depth, roughness and backward motion. It processes an entire frame in one call. At 1920 × 1080 it maintains 16 history channels on a 480 × 270 grid. A second convolutional branch reads broader context at 240 × 135. The model learns how much reprojected history to retain, how to filter neighboring radiance, and how to reconstruct individual output pixels using native RGB evidence, albedo and a gain for each position in a 4 × 4 cell. Its geometric checks and filtering are project-owned PyTorch code. NVIDIA ReLAX runs separately as a benchmark. [Selected model](temporal_memory.py) · [Inference adapter](portable.py)

The existing dataset supplied 264 training and 22 validation sequences. Its 384 × 384 frames and 1,024-spp references support randomly timed and positioned native-pixel crops. Training used paired noisy realizations, guide-consistent flips and rotations where enabled, varying exposures and, in later experiments, localized lighting changes. The first long run used an auxiliary DaND target. The later reference-supervised refinements and the final inference graph run independently of DaND. Separating training, validation and test scenes by asset avoided teaching the model the test geometry. [Training history](README.md) · [Native detail training](temporal_detail.py)

## What the experiments established

| Experiment | Finding |
|---|---|
| Network size and input representation | The pilot favored 41,414 parameters operating on 3 × 3 cells. More compute on a 2 × 2 grid already exceeded the original timing screen. The long continuation improved the early model, while comparison with DaND and ReLAX exposed soft reflection boundaries and unstable flat areas. [Pilot](pilot_comparison.csv) |
| Glossy-region objectives | The glossy loss improved the original hybrid's HDR-FLIP on all 16 scenes at both budgets. At 1 spp it reduced glossy flicker by 10.3% in Gallery and 6.3% in Lightwell. A stronger edge-and-flash objective reduced quiet-patch flashes in validation, with a higher native inference cost for the associated reconstruction branch. [Reflection results](README.md#reflection-and-loss-experiments) |
| Sharpening and boiling | Filtering a separate RGB gain through time and favoring the dominant spatial tap improved edge contrast and reduced long-lag quiet-region drift on all 16 scenes. Rare quiet-patch flashes increased. Direct losses on independent-ray disagreement, grain and 4–16-pixel mottle then reduced mean 1-spp mottle by 8.2% and seed disagreement by 14.4% over that sharper parent. [Calibration](sharpness_validation.json) · [Noise results](noise_means.csv) |
| Learned memory and within-cell reconstruction | The new training objective alone raised held-out edge contrast from .463 / .484 to .566 / .590 at 1 / 4 spp. Compact792 improved independent-ray noise and gave each position inside a 4 × 4 cell its own gain. Joint396 produced a visible grid: at 1 spp its boundary gradient error was 2.06 times its interior error. Compact792 measured 1.13. Interpolating the joint base reduced seams but lost contrast. [Tiled experiments](temporal_memory.md#the-tiled-comparison) |
| Native features and full-resolution recurrence | Mixed-resolution models that added per-pixel convolutions or reprojected per-pixel history nearly removed the periodic boundary error. They did not outperform compact792 on both noise and detail. The 1,412-parameter fully native model retained every feature and history plane at the original resolution. At its final checkpoint, held-out edge contrast reached .657 / .680 versus .558 / .588 for compact, while mottle increased from .02362 / .01968 to .02979 / .02398. It cost 8.10 ms synchronized p95. [Native validation](full_native_validation.json) · [Grid measurements](memory_grid.csv) |
| More temporal reuse | Increasing history retention made outputs from independent rays agree more closely. It left larger errors when illumination changed. Even limiting the extra history to smoother illumination cut seed noise by about 6% while barely changing mottling and increasing changing-patch error. Neither sweep provided the requested cleanup at both sample counts. [Whole-history sweep](reuse_phase4_compact_792_validation.json) · [Frequency-limited sweep](reuse_band_phase4_compact_792_validation.json) |
| Ten outputs per color | Two matched heads used the same frozen compact backbone and 3,168 paired training clips apiece. Direct RGB regression recovered more edge contrast on 18 of 22 held-out scenes at each spp. The ten-bin head was less sensitive to the ray seed, though the unmodified compact model had still lower seed disagreement. The modest direct-head benefit cost 3.03 ms p95, and the 30-output head cost 4.96 ms. [Output encoding experiment](temporal_memory.md#direct-rgb-and-ten-bin-outputs) |
| Training throughput | BF16 batches of eight processed the prepared 128-pixel, 16-frame training clips at 41.5 clips/s versus 5.6 clips/s for the FP32 batch-one run. The whole-dataset RAM experiment occupied 109.34 GiB. Later noise training used batches of 24 and measured 51.2 model-clips/s across the two candidates, after the one-time preload. [Batch measurements](reflection_batches.json) · [Noise training measurements](noise_training_stats.json) |

These runs use the archive's single Combined radiance and first-hit surface motion. The renderer does not supply reflected-object motion or true specular path hit distance. In particular, motion of the visible mirror surface may differ from motion of the reflected object. ReLAX uses NVIDIA's diffuse filter on the same Combined signal. Public DLSS RR descriptions support learning when to rely on temporal and spatial information, but do not establish the old CNN's internal representation or its latency in this benchmark. [NRD archive integration](../../../docs/03_dataset_and_benchmark_design.md#nrd-relax-on-the-test-archives) · [Published DLSS findings](temporal_memory.md#what-the-public-dlss-rr-material-establishes)

## Real-time performance

Each timing distribution contains 3,840 batch-one passes over GPU-resident interleaved FP32 renderer inputs from Gallery and Lightwell. Four clips, each 12 poses long, cover both 1 and 4 spp. The full pass includes layout handling, reprojection, filtering, RGB reconstruction and the next history. Rendering, device transfers and engine construction are outside the measurement.

| Compact792 at 1920 × 1080 | Median ms | p95 ms | Maximum ms | Passes ≥ 2 ms |
|---|---:|---:|---:|---:|
| FP16 TensorRT GPU events | 1.673 | 1.770 | 1.818 | 0 / 3,840 |
| FP16 TensorRT, host call through GPU completion | 1.854 | 1.879 | 2.337 | 1 / 3,840 |
| Eager PyTorch GPU events | 3.826 | 4.100 | 4.223 | 3,840 / 3,840 |

An earlier compact run during CPU preloading recorded 55 synchronized calls ≥ 2 ms. The table uses the final, idle-GPU comparison across all six architectures. It establishes a sub-2-ms GPU pass on these clips and quantifies the observed host-side exceptions. The maximum frame-mean absolute difference between TensorRT and eager log RGB was .0000397. [Timing by scene](memory_phase4_compact_792_comparison_renderer_latency.csv) · [All six candidates](memory_timing_candidates.json)

## Response to changing illumination

On matched Gallery and Lightwell frames, a controlled lighting step brightened one side and dimmed the other for 12 frames. Identical rays and geometry were used in the control and perturbed sequences. Each number projects the output change onto the requested change, averaged across both scenes and masks. The target is 100% while the change is active and 0% after removal.

| 1 / 4 spp | First frame after switch-on | Fourth frame after switch-on | Fourth frame after switch-off, residual |
|---|---:|---:|---:|
| Compact792 | 69% / 92% | 83% / 95% | 18% / 9% |
| ReLAX | 12% / 13% | 39% / 41% | 47% / 49% |

This diagnostic confirms the faster response observed in playback. It measures a deliberate radiance change on real rendered frames. Scene motion and disocclusions are evaluated separately on the unmodified sequences. [Frame-by-frame response](memory_response.csv) · [Protocol](step_response.py)

## All 16 test scenes

Each cell gives the mean at 1 / 4 spp, giving each scene equal weight. The original 512 × 512 test sequences run for 120 consecutive frames. Edge contrast measures the fraction of reference edge contrast recovered. Flat-region mottle measures reference-relative error between the 4- and 16-pixel scales. Quiet and changing drift measure the error in reference-tracked temporal changes over 4–12 frames. One scene contained no qualifying changing patches, leaving 15 for that metric. HDR-FLIP samples every eighth frame and is secondary to flat-region cleanliness and resolution.

| Metric | Previous noise-trained hybrid | Selected compact792 | Direct-head hybrid | Fully native hybrid | ReLAX | Final DaND |
|---|---:|---:|---:|---:|---:|---:|
| Flat mottle ↓ | .02555 / .02036 | .02443 / .02046 | .02440 / .02042 | .03427 / .02511 | .01876 / .01710 | .01612 / .01357 |
| Strong-edge contrast → 1 | .478 / .516 | .548 / .603 | .552 / .615 | .662 / .700 | .726 / .743 | .731 / .792 |
| Finest-band contrast → 1 | .148 / .155 | .195 / .198 | .202 / .207 | .230 / .230 | .458 / .463 | .362 / .393 |
| Quiet drift ↓ | .02163 / .01539 | .01775 / .01404 | .01741 / .01386 | .02898 / .01965 | .01539 / .01378 | .01377 / .01028 |
| Changing drift ↓ | .08064 / .06163 | .08871 / .06388 | .08816 / .06327 | .08612 / .06606 | .09323 / .08559 | .06604 / .04244 |
| HDR-FLIP ↓ | .2118 / .1692 | .2120 / .1750 | .2155 / .1755 | .2560 / .1952 | .1914 / .1677 | .1605 / .1266 |

Compared with the previous noise-trained hybrid, compact792 reduced independent-seed disagreement by 26% at 1 spp, reduced quiet-patch drift by 17.9% / 8.7%, and increased edge contrast by 14.5% / 16.9%. Flat-region mottle improved by 4.4% at 1 spp and worsened by 0.5% at 4 spp. HDR-FLIP stayed nearly level at 1 spp and worsened by 3.4% at 4 spp. Some of the smoother motion came with more error on naturally changing patches than the previous hybrid. [All 192 scene, budget and model results](memory_test.csv) · [Matched means and win counts](memory_means.csv)

ReLAX retained lower mottle on 15/16 scenes at 1 spp and 13/16 at 4 spp. Its mean mottle advantage over compact corresponds to 30.2% / 19.6% more residual error in compact. At 1 spp the disjoint-ray disagreement was .01865 for compact, .02521 for the previous hybrid and .01249 for ReLAX. The test archives have only four rays per pixel, so the disjoint 4-spp check belongs to validation. Final DaND led the table on mottle, quiet drift, changing drift, strong-edge contrast and HDR-FLIP at both budgets. The measured strength of the compact hybrid is its speed and response to lighting changes. It falls short of ReLAX on the requested combination of cleanliness and resolved detail.

### Mirror Gallery and Chromatic Lightwell

| Scene and budget | Mottle, compact / ReLAX / DaND | Edge contrast, compact / ReLAX / DaND | HDR-FLIP, compact / ReLAX / DaND |
|---|---:|---:|---:|
| 13 · Gallery, 1 spp | .0241 / .0196 / .0139 | .656 / .740 / .879 | .2185 / .2119 / .1528 |
| 13 · Gallery, 4 spp | .0173 / .0174 / .0105 | .708 / .756 / .942 | .1695 / .1860 / .1140 |
| 14 · Lightwell, 1 spp | .0373 / .0295 / .0283 | .246 / .318 / .338 | .3972 / .3798 / .2906 |
| 14 · Lightwell, 4 spp | .0325 / .0287 / .0269 | .341 / .328 / .405 | .3179 / .3395 / .2276 |

At 4 spp, compact matched ReLAX closely on Gallery mottle, while ReLAX kept stronger reflection boundaries. In Lightwell, the smoother light field still shows blotches and a shift in color around the highlight. The full-native candidate retains sharper highlights at the cost of more visible grain. [Sequence detail crops](scenes_13_14_memory_detail.png) · [Sequence mottle crops](scenes_13_14_memory_noise.png)

Separate 1920 × 1080 renders compare pose 59 after 12 native-resolution inputs. For Gallery at 1 / 4 spp, mottle measured .0150 / .0110 for compact and .0103 / .0095 for ReLAX. For Lightwell it measured .0306 / .0278 and .0247 / .0242, respectively. The 192-pixel crops are displayed pixel for pixel. Two independently seeded 1,024-spp renders were averaged for the visual reference. Their finest-band agreement was .419 in Gallery and only .008 in Lightwell, so precise finest-band transfer estimates for that Lightwell pose are unreliable. The 16-scene statistics above cover the original sequence resolution. [Native measurements](memory_1080p.csv) · [1080p detail crops](memory_1080p_detail.png) · [1080p mottle crops](memory_1080p_mottle.png)

## Playback and deployment

On the compute server, the **32 final comparison videos** are under `~/Temporal-Denoiser/results/videos/hybrid2ms01/memory_comparison/`. Each has framed labels, 512 × 512 scene panels, 120 frames at 24 fps and a shared reference-derived exposure. Top left is genuine NVIDIA ReLAX, top right is compact792, bottom left is the released final FP16 DaND, and bottom right is the 1,024-spp reference. Each finished video was decoded to verify duration, dimensions and labels. The manifest contains one checksum per video. The four seven-panel videos in the sibling `memory_raw/` directory show the earlier hybrid, both alternates and both controls on scenes 13 and 14. [Playback manifest](memory_videos.csv) · [Render and verification code](comparison_videos.py)

The selected files below are on the server in `~/Temporal-Denoiser/temporal_denoiser/runs/hybrid2ms01/`. Reset the history at a cut. The fixed 1080p engine accepts six GPU-resident FP32 passes and produces scene-linear RGB and the next history of shape `[1, 16, 270, 480]`. The checkpoint also runs through standard PyTorch, with the CPU and dynamic ONNX Runtime results compared over four image shapes and five recurrent frames each. Maximum absolute differences were .00000286 in RGB and .00000358 in state. The study also exercised selected model architectures on Apple MPS with seeded weights. Cross-vendor latency and ROCm performance remain unmeasured. [Runtime](native_runtime.py) · [Portable check](portable.py) · [Selection and engine record](selected_memory.json)

| Artifact | Filename | SHA-256 |
|---|---|---|
| PyTorch weights | [memory_phase4_compact_792.pt](memory_phase4_compact_792.pt) | `3de8e069f002439d5f1e86f6f7115175e4b666653dd9688def33ae83cf2742e6` |
| RTX 3090 engine | `memory_phase4_compact_792_comparison_renderer_1080p.plan` | `205f5faa1ceff532e87d7b8254bbeefa08d5e28303fbe9f5498b6de6818a40fc` |
| Dynamic FP32 export | [memory_phase4_compact_792_dynamic.onnx](memory_phase4_compact_792_dynamic.onnx) | `deb732a7c7160cabe4773ac674e4903bc3fa3118e80644eba1037a5fdfb395fb` |

For a fresh training run on the compute server, rebuild the paired crop cache from the original render archives with `.venv/bin/python temporal_denoiser/scripts/prepare_paired_clips.py` from the repository root. The native timing clips and repeat references can be rendered again with [native_clip.py](native_clip.py) and [native_evidence.py](native_evidence.py). Playback and checkpoint inference work independently of these caches.
