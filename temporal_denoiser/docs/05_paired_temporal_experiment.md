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
  --six-way --scenes 04_glossy_specular_reflections 12_volumetric_fog_godrays --spps 1 4
```
