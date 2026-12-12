# RELAX-inspired hybrid on the RTX 3090

**Final selection: `phase4_compact_792`.** The final report covers all 16 test scenes, the verified comparison videos, measured native 1080p timings and the architecture and loss experiments that led to this checkpoint. [Final report](final_report.md)

The original hybrid uses a 41,414-parameter network to choose history retention, spatial filter weights and radiance corrections on 3 × 3 pixel cells. It reconstructs a full-resolution linear HDR image from the filtered radiance and native albedo. RGB history remains in scene units. The six input passes are noisy averaged radiance, albedo, normal, depth, roughness and backward motion. [Model](model.py)

## Native detail and recurrent memory

The latest comparison tests learned temporal features, within-tile reconstruction, stride-one pixel filtering and full-resolution motion-reprojected histories. It measures noise, recovered reference contrast, tile boundaries and response to lighting changes, with separate 1080p timings and native-rendered reference crops. [Experiment and results](temporal_memory.md)

## Training against residual grain and mottling

The noise experiment continues from the sharper hybrid using the existing 264 training sequences and their 1,024-spp references. The `core` continuation keeps the 41,414-parameter inference graph. The `wide` continuation gives each tile a choice between its learned local estimate and a broader estimate of reprojected radiance. Its coarse estimate uses two box averages and bilinear reconstruction on the tile grid. It uses 10 history channels and 41,439 parameters. Both continuations receive the same crops, augmentations, targets and optimizer schedule. The sharper parent retains its 13-channel history. [Model](model.py) · [Noise experiment](noise.py)

Each optimizer update uses 24 independent clips with two noisy views per clip. The batch-size probe measured 103.5 clips/s at 16 × 128 × 128 and 54.5 clips/s at 24 × 160 × 160 for batch 24. Batch 12 reached 64.5 and 36.5 clips/s respectively on the same prepared data. Batch 24 reserved 17.16 GiB at peak during the probe. Each candidate sees 12,672 windows over 528 optimizer steps. [Batch probe](noise_batches.json) · [Resident corpus](noise_resident.json)

Half the batches use stored 16-frame crops with fresh ray selection and augmentation. The others take new 160 × 160 windows of 16 or 24 frames. Half the fresh windows are drawn uniformly. For the other half, two input rays identify which of three randomly located windows has the most disagreement in 8 × 8 patch radiance. Only training renders participate in this sampling. Both models learn from the reference, with an additional disagreement penalty between their two outputs. Training both models took 494.7 seconds after the 459.1-second RAM preload. Across both models the training rate was 51.2 clips/s at 60.3% average GPU activity, 224 W average GPU power and 21.68 GiB peak reserved VRAM. [Training measurements](noise_training_stats.json)

The objective separates native-pixel grain, mottling between the 4- and 16-pixel scales, and low-frequency brightness error. It weights flatter areas more heavily using the local variance of the pooled reference. The training loss also compares signed edge contrast with the reference and tracks errors over eight frames using composed backward motion and geometry confidence. Validation uses independent seeds, reference-based noise measures, true-change response, disocclusion error, strong-edge contrast and HDR-FLIP. The test archives have four rays per pixel. Test noise measures compare the result with the reference. At 1 spp the test also compares two independently initialized histories run on disjoint rays. Validation provides two independent inputs at both 1 and 4 spp. [Loss, weighting and checkpoint selection](noise.py) · [Long-lag validation](boiling.py)

| Validation mean, 1 / 4 spp | Sharper parent | Core, 528 updates | Wide, 528 updates |
|---|---:|---:|---:|
| Independent-seed noise ↓ | 0.02453 / 0.01484 | 0.02139 / 0.01299 | 0.01982 / 0.01223 |
| Flat-region mottle error ↓ | 0.02599 / 0.02056 | 0.02415 / 0.01968 | 0.02394 / 0.02004 |
| Quiet-region drift ↓ | 0.02046 / 0.01392 | 0.01884 / 0.01337 | 0.01793 / 0.01340 |
| Strong-edge error ↓ | 0.08855 / 0.08422 | 0.08714 / 0.08278 | 0.08767 / 0.08350 |
| HDR-FLIP ↓ | 0.21152 / 0.17643 | 0.20456 / 0.17523 | 0.20750 / 0.18162 |

The final core checkpoint reduced independent-seed noise by 12.8% and 12.4% on validation, improved edge contrast, and tracked changing light more accurately at both sample counts. The wide model reduced independent-seed noise further, by 19.2% and 17.6%, but raised 4-spp HDR-FLIP by 2.94% relative to the parent. The validation screen allowed up to 2.5% degradation at either budget. Both core checkpoints passed, with the final update ranked ahead of the halfway checkpoint. [All validation metrics and selection rules](noise_validation.json)

| Noise-trained core, native 1920 × 1080 | Passes | Median ms | p95 ms | Maximum ms | Passes ≥ 2 ms |
|---|---:|---:|---:|---:|---:|
| TensorRT GPU events | 3,840 | 1.680 | 1.731 | 1.809 | 0 |
| TensorRT synchronized host call | 3,840 | 1.867 | 1.927 | 1.974 | 0 |
| Eager PyTorch GPU events | 3,840 | 3.129 | 3.440 | 6.280 | 3,840 |

The fixed-resolution TensorRT engine includes input packing, the temporal and spatial filters, reconstruction and history update for six GPU-resident FP32 passes. It uses FP16 convolutions and FP32 recurrent state. It was timed on native renders from Gallery and Lightwell at 1 and 4 spp using the four-clip protocol below. Rendering and transfers between host and GPU are excluded. The maximum measured frame-mean log-RGB discrepancy against eager inference was 0.0000279. The dynamic FP32 ONNX export reproduced PyTorch CPU outputs within 0.00000620 in RGB and 0.00000477 in state over four input shapes and five recurrent frames per shape. The same model architecture with seeded random weights also passed the Apple MPS check. [Timings by clip](noise_core_528_latency.csv) · [Selected checkpoint record](selected_noise.json)

The compute-server run directory contains `noise_core_528.pt` (SHA-256 `f817966438b444ecf1cd1dc97b87f09684f509186c088512e4ff190ee8be1632`), `noise_core_528_1080p.plan` (`e0ce3950ada1484be6c0da9df3abf1c77e331830915e20583ebad619e7056c26`) and `noise_portable.onnx` (`092dd5036e8c34ccb25e040e1040ee7d0a1ebd91acdea8af0e1032f76b045316`). Initialize the 13-channel tile history at a cut or when switching models.

### Test scenes for the noise-trained hybrid

| HDR-FLIP ↓ | spp | Sharper parent | Noise-trained core | ReLAX | Full-size DaND |
|---|---:|---:|---:|---:|---:|
| 13 · Kinetic Mirror Gallery | 1 | 0.2173 | 0.2125 | 0.2119 | 0.1528 |
| 13 · Kinetic Mirror Gallery | 4 | 0.1692 | 0.1642 | 0.1860 | 0.1140 |
| 14 · Chromatic Lightwell | 1 | 0.3513 | 0.3472 | 0.3798 | 0.2906 |
| 14 · Chromatic Lightwell | 4 | 0.2678 | 0.2781 | 0.3395 | 0.2276 |
| Mean of 16 scenes | 1 | 0.2208 | 0.2118 | 0.1914 | 0.1605 |
| Mean of 16 scenes | 4 | 0.1715 | 0.1692 | 0.1677 | 0.1266 |

At 1 spp, independent-seed noise fell by 16.2% on Gallery and 11.9% on Lightwell. Mottle error fell by 11.4% and 10.9% on Gallery at 1 and 4 spp, and by 6.5% and 6.1% on Lightwell. Lightwell at 4 spp retained a perceptual tradeoff despite quieter patches. The stills show residual mottling in the turquoise light field and a softer ledge in Gallery relative to full-size DaND. Each crop was chosen using disagreement between two input rays in relatively smooth reference regions, then reused for all models and both sample counts. The compute server stores the four five-panel 120-frame videos in `results/videos/hybrid2ms01/noise_raw/` and the four-panel playback versions in `results/videos/hybrid2ms01/noise_comparison/`. [Matched priority crops](scenes_13_14_noise.png)

| Mean test error relative to the sharper parent | 1 spp change | 4 spp change |
|---|---:|---:|
| Independent-seed noise | −14.4% | Two independent 4-spp inputs available only on validation |
| Flat-region mottle error | −8.2% | −5.0% |
| Fine grain error in flat regions | −1.8% | −1.2% |
| Quiet-region drift over 4–12 frames | −9.7% | −5.3% |
| Strong-edge error | −2.3% | −2.3% |
| Error on genuinely changing patches | −1.2% | +2.2% |
| Newly exposed surface error | −5.6% | −2.7% |

Across all 16 scenes the noise-trained checkpoint improved HDR-FLIP, independent-seed noise, mottle error and tFlicker on every 1-spp sequence. At 4 spp, mottle error improved on 15/16 scenes and HDR-FLIP on 13/16. The three 4-spp HDR-FLIP regressions were Lightwell, Lantern Alley and Midnight Medusae. Contrast transfer rose from 0.468 to 0.478 at 1 spp and from 0.502 to 0.516 at 4 spp. One scene lacked qualifying changing patches, so that measure covers 15 scenes. Against ReLAX, the noise-trained hybrid wins HDR-FLIP on 4/16 scenes at 1 spp and 8/16 at 4 spp. Full-size DaND still has the best mean perceptual quality, lower flat-region mottle error and substantially higher contrast transfer. [All 128 matched scene results](noise_test.csv) · [Means, scene counts and paired wins](noise_means.csv)

## Sharper reconstruction with a temporally filtered color correction

The latest validation-selected candidate, `sharpness_gain_kernel.pt`, starts from the reflection-tuned checkpoint. It gives the learned nine-tap spatial kernel more weight near its dominant tap, adds a small preference for the central sample and raises the response to native albedo contrast. It also stores three log-color gains per tile. The current frame reprojects the previous gains and blends them according to surface agreement and measured radiance change. Stabilizing the correction separately lets the measured radiance keep its existing response to light changes. The model still has 41,414 parameters. This experiment calibrated existing weights and filter behavior without additional training. [Model](model.py) · [Calibration and metric definitions](sharpness.py)

Seven variants used the same two independent ray realizations on the 22 validation scenes. Reference-defined strong edges were the strongest 10% per frame and direction, above an absolute contrast floor, after a shared 3 × 3 average in normalized log RGB. Signed edge error measures the discrepancy at those locations. Contrast transfer is the projection of the prediction's gradients onto the reference gradients, with 1.0 indicating matched contrast. Qualification also used long-lag quiet-region drift, seed disagreement, changing regions, newly exposed surfaces, color error and validation HDR-FLIP. Against the previous reflection refinement, the selected candidate raised contrast transfer from 0.438 to 0.454 at 1 spp and 0.457 to 0.475 at 4 spp. Quiet-region drift decreased 0.9% and 1.2% on validation. [Validation results](sharpness_validation.json) · [Selection record](selected_sharpness.json)

Across all 16 test scenes, quiet-region drift fell on every scene at both budgets. The mean reductions were 3.0% at 1 spp and 2.7% at 4 spp. Signed strong-edge error fell by 1.9% and 2.6%, and mean contrast transfer rose from 0.452 to 0.468 and from 0.483 to 0.502. The sharper hybrid's mean HDR-FLIP was 0.2208 at 1 spp and 0.1715 at 4 spp, compared with 0.2190 and 0.1730 for the previous hybrid. Rare quiet-patch flashes increased 3.4% and 5.7% and remained visible in playback. At 1 spp, Gallery rose from 0.2155 to 0.2173 HDR-FLIP and Lightwell from 0.3436 to 0.3513. At 4 spp, Gallery fell from 0.1704 to 0.1692 and Lightwell rose from 0.2659 to 0.2678. The comparison videos are in `results/videos/hybrid2ms01/sharpness_raw/` on the server. [Scene scores](sharpness_test.csv) · [Means and win counts](sharpness_means.csv) · [Priority scene details](scenes_13_14_sharpness.png)

| Selected sharpness candidate, native 1920 × 1080 | Passes | Median ms | p95 ms | Maximum ms | Passes ≥ 2 ms |
|---|---:|---:|---:|---:|---:|
| TensorRT GPU events | 3,840 | 1.687 | 1.736 | 1.830 | 0 |
| TensorRT synchronized host call | 3,840 | 1.886 | 1.931 | 1.977 | 0 |
| Eager PyTorch GPU events | 3,840 | 3.106 | 3.429 | 4.014 | 3,840 |

The benchmark used the native four-clip protocol described below on the RTX 3090. The largest per-frame mean absolute log-RGB discrepancy between the reloaded engine and eager inference was 0.0000216. The dynamic FP32 ONNX export matched the PyTorch CPU output within 0.00000668 in RGB and 0.00000477 in state over four resolutions and five recurrent frames per resolution. [Per-clip timings](sharp_gain_kernel_latency.csv) · [Cross-runtime check](portable.py)

The compute-server run directory contains `sharpness_gain_kernel.pt` (SHA-256 `924164a2aa5220e7c7eb4a39de284c77f29a183f5ab71647ecfa9e5c1c8ccdb7`), `sharp_gain_kernel_1080p.plan` (`0e0ba79fcf1b007bf069895c527507e556130068e5cf4da675806ac24ba5a32e`) and `sharp_portable.onnx` (`c59cf681077c209618a6af18dac390b4f3c8d8172094955e06da3727840eadec`). Initialize this model's 13-channel tile history at a cut or when switching from a 10-channel model.

## Original hybrid compared with ReLAX and DaND

The 264-update pilot won a validation comparison of eight trained architectures. The continuation used 2,112 more updates, the existing 264/22 training/validation split, 1,024-spp reference targets and an auxiliary DaND loss. The final update had the best validation score, 0.73039, and was frozen before test scoring. Its inference graph runs independently of DaND. [Pilot results](pilot_comparison.csv) · [Training](train.py)

| Test scene | spp | Hybrid HDR-FLIP | ReLAX HDR-FLIP | DaND HDR-FLIP |
|---|---:|---:|---:|---:|
| 13 · Kinetic Mirror Gallery | 1 | 0.2216 | 0.2119 | 0.1528 |
| 13 · Kinetic Mirror Gallery | 4 | 0.1765 | 0.1860 | 0.1140 |
| 14 · Chromatic Lightwell | 1 | 0.3478 | 0.3798 | 0.2906 |
| 14 · Chromatic Lightwell | 4 | 0.2691 | 0.3395 | 0.2276 |

| All 16 scenes, equal scene weight | spp | HDR-FLIP ↓ | tWarp_gt ↓ | tFlicker ↓ |
|---|---:|---:|---:|---:|
| Hybrid | 1 | 0.2307 | 0.02660 | 0.05216 |
| ReLAX | 1 | 0.1914 | 0.02159 | 0.04536 |
| DaND | 1 | 0.1605 | 0.01999 | 0.04076 |
| Hybrid | 4 | 0.1789 | 0.02271 | 0.04620 |
| ReLAX | 4 | 0.1677 | 0.02111 | 0.04407 |
| DaND | 4 | 0.1266 | 0.01956 | 0.03987 |

The hybrid beats ReLAX on HDR-FLIP in 3/16 scenes at 1 spp and 7/16 at 4 spp. Hair, frosted translucency and Lightwell improve at both sample counts. The complex interior and high-frequency thin geometry account for the two largest 1-spp deficits. ReLAX has lower flicker on Gallery and Lightwell at both sample counts. In the Gallery crop, the hybrid softens the cyan and metallic boundaries. In Lightwell it leaves coarse mottling. The 1,024-spp reference itself has visible noise in this region. [Scene scores](test_quality.csv) · [Means and win counts](test_means.csv) · [Priority scene details](scenes_13_14.png)

Quality uses all 120 sequential 512 × 512 test frames at both sample counts. History resets per scene and sample count. Every model sees the same first ray at 1 spp and the same four-ray average at 4 spp. The ReLAX control uses the archived NRD RELAX_DIFFUSE output on Combined HDR, with archive, executable, library and adapter signatures checked. DaND is the full-size FP16 release fine-tune. Predictions share FP16 output storage precision for scoring. HDR-FLIP samples frames 0, 8, …, 112 with a shared exposure from the reference. The temporal metrics use the full sequence. tWarp_gt measures motion-compensated error against reference changes outside disocclusions. tFlicker measures the error in second temporal differences. [Evaluator](evaluate.py) · [ReLAX adapter](../../../src/baselines/nrd_relax.py) · [DaND release](../precision01/README.md)

## Native 1920 × 1080 timings

| Original hybrid, RTX 3090 | Measured passes | Median ms | p95 ms | Maximum ms | Passes ≥ 2 ms |
|---|---:|---:|---:|---:|---:|
| TensorRT GPU events | 3,840 | 1.617 | 1.665 | 1.714 | 0 |
| TensorRT synchronized host call | 3,840 | 1.816 | 1.855 | 1.900 | 0 |
| Eager PyTorch GPU events | 3,840 | 3.132 | 3.441 | 3.505 | 3,840 |

Batch-one timings use native independently rendered Gallery and Lightwell frames at 1 and 4 spp. Each of the four clips contains 12 consecutive frames at scene poses 48–59, replayed for two warm-up sweeps and 80 measured sweeps. Each pass receives six GPU-resident FP32 image passes and prior history, packs the input layout, reprojects and filters, and outputs full-resolution linear HDR RGB and next history. The synchronized run times Python dispatch through CUDA completion per frame. Rendering, device transfers and engine construction are outside this interval. The machine had a 250 W power limit, PyTorch 2.15.0+cu132 and driver 620.85.02. The maximum per-frame mean absolute log-RGB discrepancy between the reloaded engine and eager inference was 0.0000159. [Timings by clip](latency_summary.csv) · [Benchmark](benchmark.py) · [Engine runner](native_runtime.py)

## Server artifacts

From the compute-server repository root, the original checkpoint is `temporal_denoiser/runs/hybrid2ms01/extended_tile3wide_best.pt` (SHA-256 `15611123cf3ed7c5dda30d48b4b2ae8b64f35e0bd78a913369e006534ec37213`). The reloaded engine is `temporal_denoiser/runs/hybrid2ms01/selected_1080p.plan` (SHA-256 `ce8d27de2947dd038c023efc9eb7852ab081a7d8938243783efa93f307e5f6a8`). Four labeled 120-frame videos for scenes 13 and 14 are in `results/videos/hybrid2ms01/final_comparison/` on the server. They show ReLAX and the hybrid on top, full-size DaND and the reference below.

## Reflection and loss experiments

The Gallery and Lightwell comparisons motivated a second experiment. Their later scores are follow-up measurements on known examples. Training, loss design comparisons and checkpoint selection use the existing training and validation split. All continuations initialize from the original hybrid. The 1,024-spp radiance reference provides direct supervision throughout the continuations.

Four matched runs use 528 optimizer updates, eight clips and two disjoint noisy views per clip. Each network sees 4,224 augmented clips. The recurrent state and photometric scale stay independent for each clip. The batch-size probe compared FP32 batch one and BF16 batches of 1, 2, 4 and 8. At batch eight the measured GPU training step processes 41.5 clips/s at 128 × 128 × 16 and 26.3 clips/s at 160 × 160 × 24. The FP32 batch-one rates were 5.6 and 3.7. These timings use prepared real inputs and include forward, loss, backward and optimizer update. [Training and loss definitions](reflections.py)

| Run | Network output | Additional training losses |
|---|---|---|
| `original_loss` | Original hybrid | Original reference-supervised objective, serving as the extra-training control |
| `tile3wide` | Original hybrid | Glossy-region color, local contrast, flicker and change disagreement between two independent noisy inputs |
| `reflection_detail` | Adds a learned mix of bounded native noisy radiance into the reconstruction | Same glossy-region losses |
| `edge_flash` | Same native radiance mix | Same glossy-region losses, plus reference-guided edge error and unusually strong flashes in quiet regions |

The native detail gain starts at zero so both architectures initially reproduce the same image. During training the predicted gain controls how much measured sub-tile contrast survives reconstruction. A bound relative to estimated radiance limits the influence of a single bright sample. The glossy mask is a first-hit material proxy, using finite positive surface depth below 9,999 and roughness ≤ 0.30. It includes smooth glass and metal. The archives do not provide a separate reflection radiance target. Gradient loss compares signed reference and prediction differences at one- and three-pixel offsets. Flicker loss compares their second temporal differences. The extra flash term measures the worst 1% of 4 × 4 patches in each frame where the reference is temporally quiet. Validation averages glossy errors across the 21 held-out windows with at least 1% mask coverage and computes whole-frame metrics on all 22 validation windows.

Candidate selection uses average ratios to the parent at 1 and 4 spp. The score weights glossy gradient 25%, glossy flicker 20%, glossy color 10%, global HDR-FLIP 20%, global edge 10% and global flash 15%. Both glossy gradient and flicker must improve on average, the combined score must improve, whole-frame HDR-FLIP must stay within 2% at each spp, and mean global flash must stay within 2%. Candidates then take the native timing test in validation order. Both GPU events and synchronized call times must stay below 2 ms on every measured pass. [Timing qualification](qualify_refinement.py)

| Validation run | HDR-FLIP 1 / 4 spp | Glossy gradient error 1 / 4 | Glossy flicker 1 / 4 | Quiet-patch flash error 1 / 4 |
|---|---:|---:|---:|---:|
| Original hybrid before continuation | 0.2160 / 0.1828 | 0.1025 / 0.0976 | 0.1908 / 0.1686 | 0.3258 / 0.2426 |
| Further training with original loss | 0.2099 / 0.1771 | 0.1016 / 0.0969 | 0.1871 / 0.1667 | 0.3166 / 0.2394 |
| Glossy loss, original architecture | 0.2113 / 0.1795 | 0.1004 / 0.0966 | 0.1812 / 0.1643 | 0.2980 / 0.2307 |
| Glossy loss, native detail gain | 0.2105 / 0.1784 | 0.1004 / 0.0960 | 0.1809 / 0.1632 | 0.2872 / 0.2183 |
| Edge and flash loss, native detail gain | 0.2129 / 0.1812 | 0.1003 / 0.0962 | 0.1783 / 0.1626 | 0.2611 / 0.2033 |

Further training alone achieved the lowest validation HDR-FLIP. Against that matched control, the glossy loss on the original architecture lowered glossy flicker by 3.1% at 1 spp and 1.5% at 4 spp. With the native detail gain held fixed, the edge-and-flash loss reduced quiet-patch flash error by a further 9.1% and 6.9%, with HDR-FLIP increasing by 0.0024 and 0.0028. The effect of the loss is most visible in temporal metrics. [Full validation ablation](loss_validation.json)

The second pair shared a read-only RAM copy of all nine loader fields in the original array dtypes. Loading all 264 training and 22 validation archives took 392 seconds and occupied 109.34 GiB, leaving 10.21 GiB available. Twelve RAM-derived windows, including all their model inputs and targets, matched their stored counterparts exactly. Cached-window coordinates, fresh-window schedule, random seeds and per-clip noise transformations were preserved. The streamed pair trained in 381 seconds at 22.2 model-clips/s and 28.2% average GPU activity. The resident pair trained in 283 seconds at 29.8 model-clips/s and 34.5% average activity, reserving 7.41 GiB of GPU memory. These timings exclude the one-time preload and validation. The two pairs used different losses. [RAM record](resident_corpus.json) · [Batch probe](reflection_batches.json) · [Streamed pair](reflection_training_stats.json) · [Resident pair](loss_training_stats.json)

## Selected refinement and deployment

The budget-qualified refinement is `reflection_tile3wide.pt` on the server. It keeps the original 41,414-parameter inference architecture and trains it with the glossy-region losses. SHA-256 is `83387e30ab1a8ac97cea041a38ce809a382f7d240596613bf239186d121f0a68`. Its batch-one engine is `refined_tile3wide_1080p.plan` in the same directory (SHA-256 `e98e28af3393dfee0fbed0a105e513c6874793282f7d9468c17c1a4f85458fd8`). `refined_portable.onnx` is the dynamic FP32 export. On four resolutions with five recurrent frames each, CPU ONNX Runtime agreed with PyTorch to within 0.00000573 in RGB and 0.00000477 in state. [Selection record](selected_refinement.json) · [Portable adapter](portable.py)

| Selected hybrid, native 1080p | Measured passes | Median ms | p95 ms | Maximum ms | Passes ≥ 2 ms |
|---|---:|---:|---:|---:|---:|
| TensorRT GPU events | 3,840 | 1.619 | 1.670 | 1.884 | 0 |
| TensorRT synchronized host call | 3,840 | 1.833 | 1.882 | 1.934 | 0 |
| Eager PyTorch GPU events | 3,840 | 3.167 | 3.466 | 3.542 | 3,840 |

The GPU-resident pass includes layout packing, geometry and motion processing, the learned and analytical filters, native reconstruction and the next history. The largest frame-mean log-RGB discrepancy between the selected TensorRT engine and its eager model was 0.0000206. A second deployment exposed the renderer's interleaved layout directly to TensorRT for the two higher-ranked native-detail candidates. For the edge-and-flash model this reduced GPU p95 to 1.965 ms. Its 2.092 ms GPU maximum and 13 GPU passes at or above 2 ms missed the strict target. Its synchronized host maximum was 2.438 ms. The glossy-loss native-detail candidate also missed the target. [Selected timings](refined_tile3wide_latency.csv) · [Edge-and-flash timings with interleaved input](refined_edge_flash_renderer_latency.csv)

The compute server stores the 120-frame priority comparisons under `results/videos/hybrid2ms01/reflection_raw/`. Each video shows ReLAX, the original hybrid, the selected refinement, full-size DaND and the reference at a common exposure. `results/videos/hybrid2ms01/reflection_comparison/` contains the four-panel before-and-after edits. The 1- and 4-spp files for both scenes use the original 24 fps. [Still comparison](scenes_13_14_refined.png)

### Test results for the reflection refinement

| HDR-FLIP ↓ | spp | Original hybrid | Reflection refinement | ReLAX | Full-size DaND |
|---|---:|---:|---:|---:|---:|
| 13 · Kinetic Mirror Gallery | 1 | 0.2216 | 0.2155 | 0.2119 | 0.1528 |
| 13 · Kinetic Mirror Gallery | 4 | 0.1765 | 0.1704 | 0.1860 | 0.1140 |
| 14 · Chromatic Lightwell | 1 | 0.3478 | 0.3436 | 0.3798 | 0.2906 |
| 14 · Chromatic Lightwell | 4 | 0.2691 | 0.2659 | 0.3395 | 0.2276 |
| Mean of 16 scenes | 1 | 0.2307 | 0.2190 | 0.1914 | 0.1605 |
| Mean of 16 scenes | 4 | 0.1789 | 0.1730 | 0.1677 | 0.1266 |

The reflection refinement improved HDR-FLIP over the original hybrid on all 16 scenes at each spp. It lowered full-frame tFlicker on 15/16 at both sample counts. Moving Shadows was the exception. Its mean tWarp_gt and tFlicker were 0.02533 and 0.05005 at 1 spp, and 0.02219 and 0.04532 at 4 spp. At 1 spp, flicker on glossy surfaces decreased by 10.3% on Gallery and 6.3% on Lightwell. ReLAX retained lower glossy-gradient and glossy-flicker errors on both priority scenes at both sample counts. The full-size DaND led the refinement on HDR-FLIP in 31 of the 32 scene/spp combinations. [Per-scene scores](refinement_test.csv) · [Means and win counts](refinement_means.csv) · [Scene chart](scene_quality.png)

### Measuring boiling over longer intervals

The follow-up validation study used 32 consecutive frames from each of the 22 validation scenes, two independent noisy inputs for each spp, and a shared 192 × 192 crop per scene. It followed 8 × 8 and 16 × 16 patches over intervals of 4, 8 and 12 frames using the composed backward motion fields. Each prediction's change in mean normalized log RGB was compared with the reference change. Quiet and changing patches had reference changes below 0.05 and above 0.10 respectively. The measurement masked invalid trajectories and tracked newly exposed surface error separately. First-hit motion can describe a mirror surface more accurately than the reflected object. The long-lag scores therefore describe change relative to reference along the available surface tracks. [Metrics and validation](boiling.py)

All three ways to increase history reuse reduced the difference between independent noise realizations, but increased reference-relative quiet drift at both sample counts. The constant reuse bias raised quiet drift by 4.4% at each spp. It also raised error on genuinely changing patches by 6.9% and 10.4%. These candidates failed the validation screen. [History reuse results](boiling_validation.json)

### Using the noise-trained engine on the compute server

Run from the compute-server repository root with `PYTHONPATH=.:results/cache/fp16_speed01/runtime` and `.venv/bin/python`. Supply batch-one CUDA FP32 images in NCHW shape for Combined HDR, albedo, world normal, linear depth, roughness and backward pixel motion. The renderer may store these images interleaved. The runtime includes any required layout conversion. Initialize history at a cut and reuse the returned history on every subsequent frame. The native output is shaped `[1, 3, 1080, 1920]` and the next history is `[1, 13, 360, 640]`.

```python
import torch
from temporal_denoiser.runs.hybrid2ms01.native_runtime import TensorRTDenoiser

runner = TensorRTDenoiser("temporal_denoiser/runs/hybrid2ms01/noise_core_528_1080p.plan")
history = None
with torch.inference_mode():
    for color, albedo, normal, depth, roughness, flow in frames:
        if history is None:
            history = runner.empty_state(color)
        rgb, history = runner(color, albedo, normal, depth, roughness, flow, history)
```
