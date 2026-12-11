# Paired-noise temporal correction

The frozen parent is `results/weights/temporal_base.ckpt` on the training server. It is an independent, read-only copy of the hybrid checkpoint reviewed in the first videos. Its SHA-256 is `ee8aa2c6d485d27e490d8f138685e2387f458281e149372536e4dd8bebba9c85`. The full-model fine-tune started directly from this checkpoint. The two correction pilots, `paired01` and `paired_gate01`, were retired and their run directories removed. Their validation and test results are summarized below. The full-model trainer uses the fixed validation windows in `temporal_denoiser/cache/paired01_128x16/validation/` and the sequence split in `temporal_denoiser/runs/long01/split.json`.

Store each experiment’s comparisons in its own run directory, including videos that show the frozen baseline. For previews of successive checkpoints, use `temporal_denoiser/runs/<run>/previews/step<NNNNN>/` as the output directory.

## What can change

The original 4,299,902 parameters are frozen. The correction head runs three convolutions at one-quarter resolution per dimension. It uses the parent prediction, the warped previous corrected output, noisy radiance, reprojection confidence, and surface guides. It predicts one history-blend coefficient and three bounded color corrections. The result is upsampled, gated by history validity and applied in normalized log-radiance space. The parent keeps its own original recurrent history. The new state adds three channels for corrected RGB. Zero initialization preserves the original output exactly, and the first frame uses the frozen reconstruction. Inference requires one averaged noisy RGB and the usual guides.

## What the paired loss measures

Each optimizer step draws a 16-frame training window and two independent noise realizations at the same SPP. Both views use identical crops, exposure, tint, flip, guides and reference. At each pixel the ray indices come from a permutation of the eight independent stored samples. Views A and B take successive disjoint groups of size 1, 2, 3 or 4. In 65% of draws each pixel gets its own permutation, otherwise a whole frame shares a permutation. Training windows are cached outside the dataset. Two independently drawn windows from each of the 264 training sequences are available. Both views are unrolled with separate history.

All terms use one shared luminance scale from the first reference frame. Let P and R denote scaled linear RGB, and E = log1p(P) − log1p(R). Average E in nonoverlapping 8 × 8 patches, discard the first two frames for patch terms, and call the resulting series B. For each lag k in {1, 4}, Dk is B at time t minus B at time t − k. The pair term averages |Dk(A) − Dk(B)| over both lags, times, patches and color channels. The shared reference cancels in this term. The reference motion is supervised separately via the mean absolute Dk for each view.

| Training term | Multiplier |
|---|---:|
| Mean absolute log-RGB error | 1.00 |
| Relative linear RGB error, denominator 0.12 + detached P + R | 0.50 |
| Sum of horizontal and vertical gradient errors in log RGB | 0.20 |
| Mean absolute 8 × 8 patch error | 0.40 |
| Reference-relative patch change, one frame | 0.70 |
| Reference-relative patch change, four frames | 0.70 |
| Disagreement between the two independent noise realizations | 0.35 |
| Sum of positive clip-level regressions vs parent on log RGB, relative RGB and gradient errors | 2.00 |

The new total has a different scale from the original hybrid training loss. The two-view overhead and high-SPP supervision apply only during training.

## Evaluation protocol

The 600-update pilot uses AdamW with cosine decay from 0.0006 to 0.00009. The trainer checks all 22 fixed eight-frame validation windows at 1 and 4 spp after each 150 updates. Checkpoint selection uses candidate-to-parent ratios on image, gradient, temporal and pair errors and a penalty for spatial regressions. A second 16-frame 192 × 192 window per validation sequence provides a separate window-level check on those same held-out seeds. Neither the 14 test scenes nor their metrics enter selection.

The final comparison records HDR-FLIP, horizontal/vertical gradient error, one-/four-frame patch change error and a diagnostic on changing regions. The latter takes the mean absolute motion-compensated change of log-RGB error on the 10% of in-bounds pixels with the largest reference change per frame, including newly visible regions that reproject in bounds. A sixth metric measures local contrast error using the difference between 3 × 3 and 15 × 15 means. It uses the top quarter of reference contrast and restricts scene 04 to the four spheres using their roughness values. All six metrics are lower-is-better. HDR-FLIP and local contrast are sampled every fourth validation frame and every eighth test frame. Test evaluation covers scenes 03, 04 and 12 at 1 and 4 spp, with scenes 02 and 13 as 4-spp controls. Full-rate synchronized videos use the same exposure for all panels.

The experiment scripts are `temporal_denoiser/scripts/prepare_paired_clips.py`, `temporal_denoiser/scripts/train_paired_temporal.py` and `temporal_denoiser/scripts/evaluate_paired_temporal.py`. Run them from the project root using `PYTHONPATH=. .venv/bin/python`. Use `--split validation` and `--split test` with the evaluator. Standard Stage 4 inference and export load the new checkpoint through `model_from_checkpoint`.

## Selection and validation results

The full correction has 13,732 trainable parameters. A second 600-update pilot, `--gate-only`, used the same initialization, seed, clip order, pair objective and guard terms. It fixed the three residual channels to zero and raised the initial learning rate to 0.004. This comparison changes both the permitted correction and the learning rate, so it cannot isolate either effect. Both pilots logged validation ratios to the frozen parent, first at 1 spp and then at 4 spp. Within each list the order is log RGB, relative RGB, spatial gradients, patch color, one-frame change, four-frame change and paired disagreement.

The full correction at update 450 scored 0.998915, ahead of the best gate-only checkpoint at update 600 (1.001077). The selection score equals 1 for the frozen parent. The selected checkpoint SHA-256 is `af1ec665ab379aa32ab7359880e5d0b2e25b4aad218e0a4ad523436c4f43f485`. The evaluator checked every parent parameter tensor for bitwise equality with the frozen checkpoint.

On the separate set of 22 longer validation windows, the table gives percentage changes in mean error relative to the parent. Negative values indicate improvement. One-frame patch error improved on 18/22 windows at 1 spp and 20/22 at 4 spp.

| SPP | One-frame patches | Four-frame patches | HDR-FLIP | Gradients | Changing regions | Feature contrast |
|---|---:|---:|---:|---:|---:|---:|
| 1 | −0.150% | −0.077% | −0.068% | +0.001% | +0.022% | −0.003% |
| 4 | −0.231% | −0.067% | −0.229% | +0.002% | −0.013% | +0.001% |

The selected checkpoint ran on CUDA and Apple MPS. Full-FP32 CUDA and MPS passed the recurrent HDR scaling check. With cuDNN TF32 active, both parent and candidate had the same first failing maximum relative error of 0.00175 against the test tolerance of 0.0002. ONNX Runtime CPU matched the candidate's PyTorch outputs and next states over four consecutive frames at 64 × 80 and 57 × 91. Export used the existing Mac ONNX environment.

## Test results

The percentage changes below use the original HDR frames. Across eight test inputs the correction reduced one-frame patch error in seven cases. Its largest gain was on moving shadows. The eight original videos were removed after review. To reproduce the comparisons, train the paired pilot again and run its test evaluator. It writes videos to `temporal_denoiser/runs/paired01/previews/` on the server. Each places the parent above the reference on the left and the candidate on the upper right.

| Scene | SPP | One-frame patches | Four-frame patches | HDR-FLIP | Changing regions | Feature contrast |
|---|---:|---:|---:|---:|---:|---:|
| 02 fast camera | 4 | −0.443% | −0.144% | −0.035% | −0.051% | −0.037% |
| 03 moving shadows | 1 | −1.145% | −0.523% | −0.637% | <0.001% change | −0.032% |
| 03 moving shadows | 4 | −0.997% | −0.522% | −0.047% | <0.001% change | −0.030% |
| 04 glossy reflections | 1 | +0.036% | +0.012% | +0.110% | +0.057% | −0.015% |
| 04 glossy reflections | 4 | −0.190% | −0.079% | +0.184% | −0.011% | −0.054% |
| 12 volumetric fog | 1 | −0.416% | −0.257% | −0.171% | −0.002% | −0.006% |
| 12 volumetric fog | 4 | −0.209% | −0.160% | −0.153% | −0.001% | −0.002% |
| 13 moving hair | 4 | −0.199% | −0.048% | +0.026% | −0.004% | +0.001% |

These gains are small compared with the stability gap seen in playback. Keep step 2750 as the project baseline. The experiment measures the effect of this trained correction as a whole; isolating the pair loss would require a matched run with its coefficient set to zero.

## Full-model follow-up

A gradient-only check loaded the original step-2750 model and applied no optimizer updates. It used the first training seed of each of six predefined families (glossy parallax, volumetric fog, baffled GI, textured surfaces, hair strands and real production scenes), at both 1 and 4 spp. Each example used a 10-frame, 96 × 96 crop from the pilot cache. At the original 0.35 coefficient, the median paired-gradient norm divided by that of the reference-supervised loss was 0.112 in the motion/fusion heads, 0.123 in the trunk/kernel heads and 0.037 in the spatial prior. Median gradient-direction cosine similarities were 0.52, 0.05 and −0.01 respectively. This small-sample diagnostic establishes that the paired supervision reaches the parent branches; it cannot predict image quality after optimization.

The proposed next comparison starts two trainable copies of the original parent, using the same paired draws, reference losses, schedule and update count. One arm adds paired consistency of same-time patch colors and temporal changes. Use a smaller learning rate on the pretrained spatial prior than on the temporal/trunk parameters; keep full-resolution reference supervision. Preselect using validation, assess playback blind, and retain separate checks for ghosting, gradients and reflection/shaft detail. This is a proposed experiment.

### Full temporal fine-tune

The selected training arm is `temporal_denoiser/runs/full_temporal01/` on the server. It starts from the protected step-2750 hybrid with a new AdamW optimizer. All 4,299,902 weights can change. The 451,515 temporal/trunk parameters include the encoder-decoder, filtering heads, motion correction and fusion. The motion head corrects the backward flow before radiance accumulation. The 3,848,387-parameter OIDN-derived U-Net processes the current accumulated HDR estimate, albedo and normal. Fusion blends its spatial estimate with our kernel reconstruction and sets the final amount of output history to reuse.

The run is scheduled for 3,600 optimizer steps, with 50-step learning-rate warm-up and cosine decay to 15% of peak. Peak rates are 0.00010 for the temporal/trunk group and 0.000004 for the spatial prior. Each optimizer update accumulates gradients from two independent 16-frame crops. One is a freshly selected 160 × 160 window from the original render archive, the other a random 128 × 128 window from the previous paired cache. Six full training sequences at a time are loaded read-only, with six prefetched, to preserve the original trainer's suspended state. The fresh-window sampler includes disjoint ray subsets at 1–4 spp, the native independently seeded 4-spp QMC render for half its 4-spp draws, and single-view real 8/12-spp samples. Both views share augmentation. BF16 autocast covers the model forward, and loss arithmetic and optimizer state use FP32.

The reference losses retain full-resolution color and gradients and add geometry-weighted motion-compensated changes. In normalized log RGB, signed errors are also averaged in 4 × 4 and 16 × 16 patches. After two warm-up frames, the loss supervises patch color and its changes over 1, 4 and 8 frames. At paired SPPs it additionally compares the two views' same-time patch colors (weight 0.55) and their patch changes averaged across the three lags (weight 0.80). Single-view high-SPP clips skip both pair terms. Inference still uses one averaged HDR image and standard guides per frame.

Validation uses two noise realizations of all 22 fixed, 16-frame 192 × 192 held-out windows at both 1 and 4 spp. The score starts at 1 for the frozen parent. It combines ratios to that parent for temporal patch error (50%), geometry-weighted warped error (20%), warped error in rapidly changing reference regions (20%) and log-RGB error (10%). Regressions in log RGB, edges and changing-region error count an additional penalty. A lower score updates `best.ckpt`. `last.ckpt` always contains the latest validation checkpoint and optimizer state. The log shows mean ratios across both sample budgets; `validation.jsonl` separates them. These measurements do not establish perceptual superiority over OptiX or NPPD.

The active run trains the paired arm only. A matched reference-only control can use the same script and seed with `--pair-strength 0` and a separate `--run` directory. From the project root on the server, follow the active arm with `tail -f temporal_denoiser/runs/full_temporal01/train.log`. To recover an interrupted run, use `PYTHONPATH=. .venv/bin/python -u temporal_denoiser/scripts/train_full_temporal.py --resume`. A process lock prevents concurrent writes.

### GPU utilization and resident continuation

A 30.2-second sample of the initial full fine-tune measured mean GPU utilization of 18.75%, median 17.5%, and 63.6 MiB/s of physical reads by the trainer. The suspended old process held 19,162 MiB of GPU memory and about 106 GiB of host RAM. The user authorized its immediate retirement using its existing step-3250 recovery checkpoint. The frozen parent remains separate. Short-term patch error at update 200 was 7.16% lower than the parent, but the eight-frame metric was 4.54% higher and the composite selection score was 1.028857. The parent was still the selected checkpoint.

The streaming process stopped at the completed update-200 validation. Its weights and optimizer checkpoint were verified before releasing the process. The resident continuation loads all 264 training sequences into RAM in native dtypes, selects two distinct sequences per update, and draws fresh 16-frame 256 × 256 crops from both. The first draw retains high-SPP supervision and the second always supplies a paired example. Their views are batched into one model forward (three or four views); each clip contributes half the objective. This replaces sequential 160 × 160 and 128 × 128 microbatches. Optimizer, schedule, validation windows and selection criteria carry through the handoff. The source archives are read-only.

To resume the resident run after an interruption, use `PYTHONPATH=. .venv/bin/python -u temporal_denoiser/scripts/train_full_temporal.py --resident --resume` under the project root. `train.log` is the same log across both workers. The resident process locks its preload and waits for exclusive access to the optimizer checkpoint before continuing.

The resident trainer resumed at update 201 with 100.93 GiB of native-dtype render data in RAM. Over 60 GPU samples in 49.4 seconds of real training, utilization averaged 78.1% (median 96%), power averaged 235 W, driver-level memory use reached 15,438 MiB, and the process read 0.02 MiB/s from disk. Updates 225–250 averaged 0.728 seconds each versus 1.455 seconds over updates 75–200 in streaming mode, even with both training crops increased to 256 × 256. The raw aggregate is in `temporal_denoiser/runs/full_temporal01/resident_gpu_sample.json`.

A lag-k patch error is the absolute difference between the denoiser's color change from frame t − k to t and the reference's color change over the same interval. The screen-space patch stays at the same coordinates, and the metric averages over color channels, patches, frame pairs and the two patch sizes. A persistent constant bias cancels in this metric and is captured by spatial supervision. At 24 fps the one-frame interval is about 42 ms and the eight-frame interval about 333 ms. The latter is a longer-baseline measurement and is not an explicit eight-frame input buffer.

### Reading a full-model validation line

In `validation.jsonl`, each ratio compares the candidate's mean error on 22 held-out clips to the frozen step-2750 model's mean error on those same clips at that SPP. The short `train.log` line averages the 1- and 4-spp ratios equally. A ratio of 0.96 means 4% less error. The initial `baseline validation` line prints raw errors. The training `clip_loss` is a weighted objective on the current training examples and uses different units from the checkpoint score.

| Field | Meaning |
|---|---|
| `step`, `score`, `best` | Optimizer updates in this fine-tune, current checkpoint selection score, and lowest score seen so far including the frozen start at 1.0. |
| `lag1`, `lag4`, `lag8` | Error in screen-space patch color changes across 1, 4 and 8 frames relative to the reference, averaged over 4 × 4 and 16 × 16 patches. |
| `edge` | Error in horizontal and vertical differences of neighboring log-RGB pixels relative to the reference. Both blurred and spurious edges can increase it. |
| `changing` | Motion-compensated temporal error on in-bounds pixels meeting the per-frame 90th-percentile threshold for reference change. A sensitivity check for moving lighting, highlights and newly visible areas. |
| `log_rgb`, `relative`, `patch` | Per-pixel absolute error in log RGB, linear RGB error divided by 0.12 + prediction + reference after common scaling, and error in average log RGB over patches. |
| `warp` | Consecutive-frame error changes after surface-motion reprojection, weighted by agreement of depths and normals and by image bounds. |
| `pair_color`, `pair_change` | Disagreement between the two independent noisy views after denoising: same-time patch colors and changes in patch color across the three lags. These measure sensitivity to the ray draw and are reported separately from accuracy against the reference. |

### Full-model update 800 on benchmark scenes 04 and 12

The best checkpoint when these previews started was update 800 (validation score 0.981618). Its immutable snapshot is `temporal_denoiser/runs/full_temporal01/preview_snapshots/step00800_c384ab940c.ckpt`. The four videos in `temporal_denoiser/runs/full_temporal01/previews/step00800/` show the frozen step-2750 model on the left and update 800 on the right. Each panel uses the same archived rays and guides, starts with empty history and gets the same fixed exposure for the full five seconds. At 1 spp the input uses the first stored ray. At 4 spp it averages all four in linear RGB.

The table reports the percent reduction in temporal error versus the frozen model on the full 120-frame test clips. For each native 8 × 8 screen-space block, the preview script averages the signed log(1 + RGB) error relative to the reference, then measures its mean absolute change across the indicated frame interval. It uses HDR predictions before display encoding. These full-frame results complement the validation score. They average over the whole scene and can miss artifacts confined to a reflection or a fog bank.

| Scene | SPP | 1 frame | 4 frames | 8 frames |
|---|---:|---:|---:|---:|
| 04 glossy reflections | 1 | 16.2% | 13.3% | 7.1% |
| 04 glossy reflections | 4 | 16.2% | 11.6% | 5.6% |
| 12 volumetric fog | 1 | 9.3% | 18.6% | 16.5% |
| 12 volumetric fog | 4 | 4.9% | 11.5% | 10.7% |

### Completed full-model run and six-way test videos

The run finished at update 3,600 with a validation score of 0.965826. Update 2,800 had the lowest validation score (0.964516, with the frozen baseline at 1.0). The six-way comparison uses `temporal_denoiser/runs/full_temporal01/best.ckpt` from update 2,800, SHA-256 `94f60a6e466ebb29940c207a32313c75d106491cdc778b6164f4f63100adc6ce`, and the protected step-2,750 baseline.

The videos live in `temporal_denoiser/runs/full_temporal01/previews/step02800/six_way/` on the server. Each test scene has a 1-spp and a 4-spp clip with 120 synchronized frames at 24 fps. The top row shows the high-spp reference, frozen model and new model. The bottom row shows the noisy input, OptiX-Temporal and NPPD. Every panel uses its native 512 × 512 pixels and the same fixed exposure derived from the scene reference.

The 1-spp input uses the first stored ray. At 4 spp the noisy panel, both project models and OptiX use the float32 average of the four stored rays. NPPD uses those same samples individually. The variants follow the preview benchmark convention of NPPD-Small at 1 spp and NPPD-Large at 4 spp. Ten 4-spp scenes reuse stored OptiX and NPPD outputs. Their cached noisy inputs and references matched the test archives at the cache’s stored precision across all frames. Other baseline outputs are generated from the existing ray data.

This command reproduces the two priority scenes from the project root on the server.

```bash
PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/preview_stage4.py \
  --weights results/weights/temporal_finetuned.ckpt \
  --compare-to results/weights/temporal_base.ckpt \
  --six-way --scenes 04_glossy_specular_reflections 10_volumetric_fog_godrays --spps 1 4
```

### Corrected-albedo continuation, stopped 11 December 2026

The retired `albedo_v2_paired01` experiment started from the released update-2,800 fine-tune with a fresh AdamW optimizer. It used the corrected diffuse guide, seed 12713, the original paired loss and 16-frame 256 × 256 training windows. Peak learning rates were 0.000030 for the temporal network and 0.0000012 for the spatial prior, 30% of the previous peaks. The planned 2,400-update schedule included 50 warm-up updates and cosine decay.

The split reproduced the original 264 training and 22 validation IDs in order, with zero shared sequence IDs or render seeds. The split SHA-256 was `b9047922a8c349c5fe37b31679f036b208c3d85684ab5a3ec3d4b005470ca223`. The two validation seeds per family used the original fixed 16-frame, 192 × 192 windows and paired 1- and 4-spp draws. Re-evaluating the **released fine-tune on corrected guides** set the control score to 1.000000 for this experiment. The historical 0.964516 used a different parent and guide.

| Update | 50 | 200 | 400 | 600 | 800 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Validation score, lower is better | 1.003423 | 1.002144 | 1.006313 | 1.003274 | 1.004223 | 1.001765 |

Update 1,000 was the best trained checkpoint evaluated. The table gives percentage changes in error relative to the release on the same inputs. Negative values are improvements.

| Error measure | 1 spp | 4 spp |
|---|---:|---:|
| Paired disagreement in patch changes | −0.41% | −1.81% |
| One-frame reference-relative patch change | −0.18% | −0.63% |
| Four-frame reference-relative patch change | −0.07% | −0.17% |
| Eight-frame reference-relative patch change | +0.08% | −0.07% |
| Geometry-weighted warped error | −0.23% | −0.46% |
| Error in rapidly changing regions | +0.19% | +0.15% |
| Patch color error | +0.76% | +0.78% |
| Log-RGB error | +0.23% | +0.03% |
| Spatial gradient error | +0.01% | −0.12% |

The two outputs agreed more closely across noise draws, especially at 4 spp. Their patch colors moved slightly farther from the reference, and eight-frame accuracy barely changed. The released checkpoint retained the best selection score at every check. The last logged optimizer update was 1,075. Training stopped before the test benchmark or previews, so the experiment provides no new result on scene 16 or against DLSS RR. The release weight and split fingerprints were verified at shutdown. The run directory and its working checkpoints were retired.

### Can a different history lookup recover detail?

The released model predicts one displacement per pixel, bounded to ±6 pixels per axis around first-hit flow. It uses that same coordinate for accumulated radiance and previous output. A reflection can move across a stationary surface, and a moving shadow can change without any surface motion. Zeng et al. demonstrated the value of tracking the cause of these effects in a renderer. The experiment proposed here would estimate where to look from the existing averaged image and guides available in Cycles. [Model implementation](../model/temporal_filter.py) · [Temporally Reliable Motion Vectors for Real-time Ray Tracing](https://zheng95z.github.io/publications/trmv21)

A CPU diagnostic used the released model with frozen weights and independent runs at 1 and 4 spp. It took window 0 (16 frames, 128 × 128) of the first three **training** IDs in split order from each of three families. The glossy IDs were 271, 260 and 282, fog 071, 115 and 137, and textured PBR 055, 242 and 110. Each budget averaged the first available rays. Frames 0–3 warmed the recurrent state. Only the original model output fed the next frame.

For each 8 × 8 block in frames 4–15, a selector could keep the released output or blend it with the previous denoised image. The blend fraction was 0.25 times the model's bounds, age, depth and normal validity at the proposed coordinate. The single-lookup control used only the released model's learned coordinate. The wider search also tried zero motion, first-hit motion, and offsets of ±8 or ±16 pixels along either axis from first-hit motion. Each choice was scored by mean absolute RGB error after `log1p(RGB / scale)`, with the released model's scale from the current noisy frame.

Selection used one checkerboard half of each block and scoring used the opposite half, then the halves swapped. The reference-guided variant had access to the 1,024-spp target on the selection pixels. The noisy variant used the current 1- or 4-spp image there. The table gives percentage change from the released output in mean error across nine equally weighted clips.

| How the history location was chosen | 1 spp | 4 spp |
|---|---:|---:|
| Reference-guided, single lookup or keep current output | −0.50% | −0.45% |
| Reference-guided, wider search or keep current output | −7.33% | −4.86% |
| Noisy RGB matching, same wider search and choices | +8.74% | +10.63% |

Reference guidance found lower-error candidates across all three families at both budgets. The noisy matching rule made the largest errors on textures. An offset can compensate for a local brightness error as well as track moving content. These numbers measure single-frame reconstruction on nine training windows with frozen recurrence. They do not measure a trained model's temporal improvement.

### History selector results, 11 December 2026

The retired `history_selector01` run trained two 31,817-parameter convolutional heads for 1,056 AdamW updates (seed 17383, peak learning rate 0.001). They started from identical weights and saw the same 528 training windows, augmentation and paired noise draws. Both could keep the released output. One could also choose the existing history lookup. The other could choose any of the 11 history locations above. Each candidate reused at most 25% of previous output, further attenuated by geometry and the head's predicted benefit. Only the released output entered the next frame's state. The release was frozen and verified bit-for-bit after training.

The heads learned the reference-measured improvement per unit of candidate color change in each 8 × 8 tile. Output supervision included reference color and edges, motion-compensated error, rapidly changing regions, patch changes over 1/4/8 frames, second-difference flicker, and disagreement between paired noise draws. A real paired clip produced nonzero gradients from each temporal term. Validation retained the original 22 seeds and fixed windows. HDR-FLIP used every fourth frame of both views at each budget.

| Selected model | Update | Validation score ↓ | HDR-FLIP at 1 spp ↓ | HDR-FLIP at 4 spp ↓ |
|---|---:|---:|---:|---:|
| Released fine-tune | Parent | 1.000000 | 0.12491119 | 0.09799173 |
| Single lookup | 64 | 1.000000 | 0.12491119 | 0.09799173 |
| Wide search | 792 | 0.999994 | 0.12491295 | 0.09799168 |

At update 792 the wide head reduced one-frame patch-change error by 0.0183% at 1 spp and 0.0011% at 4 spp. Log-RGB error rose 0.0016% and 0.0001%, respectively. Eight-frame and changing-region errors also rose slightly at 1 spp. The result fell short of the predeclared conditions for feeding the selected RGB back into the model. The release remains selected. This experiment ended at validation, before any test-scene or DLSS RR comparison.

#### Why the reference-guided gain disappeared

Before removing the run, we repeated the lookup comparison on **the same 22 validation windows** used to score the trained head. This controls for the earlier diagnostic having used nine training clips. The table shows changes in mean absolute log-RGB error relative to the release on frames 4–15, normalized by the noisy frame's scale. Both noise views were evaluated, with equal weight per clip.

| Choice at each tile | 1 spp | 4 spp |
|---|---:|---:|
| Reference chooses on half the pixels, scored on the other half | −6.63% | −4.62% |
| Uniform random history candidate, expected error over all 11 | +18.44% | +24.92% |
| Trained head's preferred candidate, always apply its full geometry-gated blend | +0.41% | +0.44% |
| Deployed head, including fallback, confidence attenuation and interpolation | +0.00067% | −0.00004% |

The reference could inspect the actual highlight, shadow edge or texture on neighboring pixels before choosing. That information survives swapping the two checkerboard halves. A nearby color can also reduce frame error without tracking the same moving feature. At 4 spp, **71.1% of tiles had at least one candidate** that reduced error by more than 0.0001 in normalized log RGB, but only **23.3% of individual candidate–tile pairs** cleared that threshold. The head learned enough to avoid much of the damage from choosing at random. Its preferred candidate still increased error on average when forced. Before interpolation, it assigned a positive blend to a candidate with nonzero color change on only **1.20% of tiles at 4 spp** and **9.52% at 1 spp**. Those measurements explain the near-identical output. They leave open how much a different feature representation or training objective could recover.

### Separating ray noise from real lighting changes

A second read-only check on the nine original **training** clips separated two sources of variation in the release. At each frame, two disjoint ray draws A and B supplied current colors and two independent histories of the same preceding scene. Crossing the two current colors with the two states let us vary either source while holding the other fixed. We measured the mean absolute difference of 8 × 8 patch colors in log RGB using one reference exposure per clip, over frames 4–15.

| Source varied | 1 spp | 4 spp |
|---|---:|---:|
| Current ray draw, identical history | 0.01066 | 0.00833 |
| Previous ray draws, identical current frame | 0.01205 | 0.00760 |
| Current ray draw, both histories cleared | 0.03209 | 0.02035 |

Both sources matter on these clips. Clearing the state every frame also raised mean per-pixel log-RGB error by 12.7% at 1 spp and 7.6% at 4 spp. These are same-frame noise-sensitivity measurements. Real motion and temporal lag need separate sequence tests.

**Train a copy of the release to reconstruct the current frame under different histories.** The previous paired loss changed both current noise and history noise together. Use the crossed inputs above on a fraction of each batch. Supervise all four outputs against the same 1,024-spp current reference. Measure consistency separately when only current noise changes and when only history noise changes. On a subset of draws, also clear the whole state and apply the spatial color, edge and patch losses. Clearing both accumulated radiance and previous output gives the spatial reconstruction a learning signal it cannot satisfy by copying an old image. Normal recurrent clips retain useful sample accumulation. The student takes the same averaged color and Cycles guides as the release.

**Teach response to genuine changes explicitly.** Use real moving-shadow, glossy and fog clips with low first-hit motion and large reference radiance changes. On some transitions, supply older radiance reprojected onto valid, corresponding geometry for a few frames, and supervise recovery toward the true current reference. Compare the signed predicted brightness change with the signed reference change at moving edges, including both brightening and darkening. Score the error on the transition and the next few frames to expose afterimages. For a complementary noise-only test, re-use one exact pose in memory with disjoint ray draws, fixed guides and zero motion. Measure flicker **and** reference edge accuracy so blurring cannot win the test. The eight archived rays allow only two fully disjoint 4-spp draws per pixel. Fixed-pose, different-seed testing also has precedent in production Monte Carlo denoising. [Vogels et al., Figure 12](https://media.disneyanimation.com/uploads/production/publication_asset/174/asset/Denoising-with-Kernel-Prediction-and-Asymmetric-Loss-Functions-1.pdf#page=10)

**Decision rule.** Compare a conventional paired fine-tune with the crossed-noise version under the same compute budget and seed. Then add stale-history examples as a separate ablation. Use the same 22 validation sequences. Require lower held-out noise-only variation and reference-relative 1/4/8-frame errors, with preserved HDR-FLIP, edge accuracy and transition response at both sample budgets. Report results per scene and budget so an average cannot hide trailing on fast changes. Reserve scene 16 for a final full-sequence check after selection.

**If stale color persists, limit the history window.** Train a causal model that can borrow from a short fixed window of previous noisy frames or independently computed spatial features. Omit recursive denoised RGB and recursive accumulated-radiance inputs so a single stale observation has a known maximum lifetime. This trades steady-scene sample count for bounded trailing and warrants a matched comparison with the first choice.

### Crossed-noise and stale-history results, 11 December 2026

The retired `crossed_noise01` pilot trained three copies of the released update-2,800 model for 528 updates each. All 4,299,902 weights were trainable. The arms shared initialization, seed 24819, optimizer settings, the order of the 528 original corrected training windows, disjoint noise draws, spp and compute schedule. Peak learning rates were 0.000030 for the temporal network and 0.0000012 for the spatial prior. Each arm used the same reference-relative temporal losses, occasional state resets and three-frame lighting-response supervision. The paired control used each noisy view with its own history. The crossed arm also evaluated A with B's history and B with A's history, directly penalizing sensitivity to the two sources of noise. The stale arm added a single intervention on approximately half the windows in its auxiliary lighting branch. It reprojected older accumulated and denoised RGB onto matching low-motion geometry while preserving the factual age and geometry.

Validation used the same 22 held-out sequence IDs, fixed windows and both noise draws at each budget. The split fingerprint was `b9047922a8c349c5fe37b31679f036b208c3d85684ab5a3ec3d4b005470ca223`. The table gives the ordinary composite score, with the release at 1.000000 and lower values better.

| Update | Paired | Crossed | Crossed + stale |
|---|---:|---:|---:|
| 132 | 1.005263 | 1.004815 | 1.004049 |
| 264 | 1.005991 | 1.006255 | 1.006146 |
| 528 | 1.003627 | 1.003347 | 1.002811 |

The independent comparison covered all 176 sequence/budget/model combinations at the fixed 528-update endpoint. Relative to paired training, crossing alone reduced eight-frame patch-change error by 0.023% at 1 spp and 0.116% at 4 spp. One-frame changes were −0.023% and +0.003%. The release retained the best overall score. Compared with the release, crossed + stale raised mean HDR-FLIP from 0.124911 to 0.125301 at 1 spp and from 0.097992 to 0.098288 at 4 spp.

The table isolates **adding stale examples to crossed training**. Entries are percent changes in mean error, weighted equally per qualifying sequence. Negative values are improvements.

| Error measure | Sequences | 1 spp | 4 spp |
|---|---:|---:|---:|
| Current-noise sensitivity, history held fixed | 22 | +0.19% | +0.45% |
| History-noise sensitivity, current input held fixed | 22 | −0.29% | −0.38% |
| First-frame response to a controlled one-stop brightening | 22 | −1.51% | −2.19% |
| First-frame response to a controlled one-stop dimming | 22 | −0.21% | −0.74% |
| First-frame response to a natural transition on a moving-light clip | 8 | +0.22% | −0.24% |
| Two-frame recovery in the moving-light region after a stale-state fault | 4 | −0.27% | −0.31% |

The controlled light step changed noisy RGB and reference radiance together in a fixed region, starting from identical warm state. Brightening error fell on 22/22 clips at 1 spp and 21/22 at 4 spp. On natural transitions, only eight of ten moving-light windows had enough valid changed pixels at the event and four retained coverage for both recovery frames. The natural change direction varied by sample budget. Stale training improved controlled brightening and shifted sensitivity from past toward current ray noise, with no consistent improvement on real moving lights or overall denoising. The release remains selected. The dataset file inventory, sizes and modification times matched at training exit. Both released checkpoint fingerprints were verified after evaluation. The run stopped after validation and lighting diagnostics.

### Proposal: weight temporal errors by local reference activity

The released trainer already compares the predicted signed change with the reference signed change over one, four and eight frames. Its screen-space patch terms give equal weight to patches at a given scale and lag. The proposed change gives additional weight to temporal errors in areas where the reference is nearly steady. A slowly fading reflection still supplies its actual nonzero target change. The reference determines the training weight only. Inference and its history controls can use the existing architecture. [Existing temporal loss](../scripts/train_full_temporal.py)

A read-only check took the first 16-frame training window from each of the 264 training seeds. At every eight-frame interval, it measured mean absolute pixelwise change in clip-normalized log RGB within 8 × 8 tiles. The pooled 25th and 75th percentiles of endpoint change were 0.03675 and 0.21031. In 24.0% of the 2,112 intervals, at least 10% of the tiles were in the quiet quartile and at least 10% were in the active quartile. This favors a local weight. Among endpoint-quiet tiles, 0.36% reached the active threshold at an intervening frame before returning. These descriptive cutoffs apply to this scale and lag.

**First ablation.** Start from the release's paired-noise recipe. For each existing patch and lag, compute activity from the clean reference in the same screen coordinates and shared log exposure as that loss. A practical activity measure is the largest of the patch's mean absolute pixelwise excursions from the first frame across the interval. Taking absolute values before spatial averaging keeps opposing changes in neighboring pixels from cancelling. Calibrate low and high activity thresholds on training references separately for each patch scale and lag. Interpolate a quietness score `q` from 1 at the low threshold to 0 at the high threshold. As an initial setting, multiply the existing absolute error in signed temporal change by `1 + 0.5 q`. The weight stays bounded even on black or perfectly still tiles, and active regions retain their original temporal penalty.

Compare three matched arms: the existing constant weight, a uniform increase matched to the adaptive arm's mean training weight per scale and lag, and the local adaptive weight. Keep the spatial, edge, paired-noise and motion-compensated terms fixed. Use the original held-out windows and the original **unweighted** score for selection. Report quiet, intermediate and active regions separately with thresholds fixed from training. Look for reduced reference-relative flicker on quiet regions at 1 and 4 spp, preserved detail, and immediate response on the real moving-light transitions. A lower weighted training loss alone would leave the hypothesis untested.

### Adaptive temporal loss results, 11 December 2026

**The released fine-tune remains selected.** Weighting quiet patches more heavily reduced their flicker on 18 of 20 eligible validation sequences at both 1 and 4 spp compared with a uniform increase in temporal weight. The adaptive model also made larger errors in active patches and scored worse on HDR-FLIP. Training for two more passes confirmed the quiet-patch benefit. All three copies achieved their best overall validation score during the second pass.

The retired `reference_activity01` experiment started three copies from release update 2,800. The original control kept the release loss. The uniform control increased the temporal weight by the adaptive model's mean increase for each patch size and lag (about 27–28% in the first pass). The adaptive model used the reference-activity rule above on 4 × 4 and 16 × 16 patches at lags of 1, 4 and 8 frames. Its weight ranged from 1 to 1.5. We fixed the activity thresholds from the first pass's training references and recalculated the uniform control's mean weights on the additional training draws.

All three copies trained the same 451,515 temporal-network and 3,848,387 spatial-prior parameters. They shared seed 27539, training windows, disjoint noise draws and augmentations. AdamW used FP32 weights and state with BF16 forward passes. The first 528 updates used 30 warm-up steps and cosine decay from peak learning rates of 0.000030 and 0.0000012. Two more shuffled passes used fresh draws and resumed each optimizer at 20% of its peak rate. Each pass covered two 16-frame 128 × 128 windows from each of the 264 training sequences. Validation used the original 22 held-out sequence IDs with disjoint render seeds, their fixed 16-frame 192 × 192 windows, and two noise views at both budgets.

| Update | Original loss | Uniform increase | Adaptive weight |
|---:|---:|---:|---:|
| 0 (release) | 1.000000 | 1.000000 | 1.000000 |
| 132 | 1.010932 | 1.011159 | 1.011618 |
| 264 | 1.009028 | 1.009961 | 1.010683 |
| 528 | 1.007427 | 1.007525 | 1.008454 |
| **792** | **1.003991** | **1.004278** | **1.004920** |
| 1,056 | 1.005695 | 1.005886 | 1.006706 |
| 1,320 | 1.007299 | 1.007442 | 1.009063 |
| 1,584 | 1.005886 | 1.005801 | 1.006846 |

Lower values are better on the ordinary unweighted validation score. At update 528 the adaptive model reduced quiet-region flicker by 0.80% and 4.23% versus the release at 1 and 4 spp. At update 792, its best overall checkpoint, quiet-region flicker rose 0.26% at 1 spp and fell 3.20% at 4 spp. Moving-light response error at that checkpoint rose 1.27% and 1.16%, respectively.

The final comparison below gives percent changes in mean validation error at equal training exposure (1,584 updates). Negative values favor the adaptive model. Each qualifying sequence has equal weight.

| Error measure | vs. release, 1 spp | vs. release, 4 spp | vs. uniform, 1 spp | vs. uniform, 4 spp |
|---|---:|---:|---:|---:|
| Quiet-patch flicker | −0.07% | −3.93% | −0.35% | −0.57% |
| Quiet-patch change | −1.85% | −3.48% | −0.16% | −0.20% |
| Intermediate-patch change | −0.37% | −0.44% | −0.05% | −0.01% |
| Active-patch change | +0.36% | +1.08% | +0.08% | +0.17% |
| Eight-frame change | +0.04% | +0.69% | +0.14% | +0.20% |
| Moving-light response | +1.11% | +1.09% | +0.02% | −0.05% |
| HDR-FLIP | +0.54% | +0.62% | +0.09% | +0.09% |

Flicker measures the absolute second temporal difference of the signed patch reconstruction error. Its paired 95% bootstrap intervals versus the uniform control were [−0.89%, −0.13%] at 1 spp and [−0.85%, −0.30%] at 4 spp. Ordinary continuation alone reduced 4-spp quiet-patch flicker by 3.50% versus the release, accounting for most of the adaptive model's 3.93% gain.

The lighting check measured error in signed log-luminance change after reprojection on matching geometry with at most one pixel of first-hit motion. Eight of ten moving-light windows had enough changing pixels to score. Ordinary continuation also raised this error, by 1.01% at 1 spp and 0.99% at 4 spp. The small adaptive-versus-uniform differences had paired intervals spanning zero. HDR-FLIP used every fourth frame of both views at a common reference exposure. Evaluation ended on the validation split, with scene 16 reserved for a future model selected on validation. The split and both released checkpoint hashes were verified, as were the dataset file inventory, sizes and modification times.
