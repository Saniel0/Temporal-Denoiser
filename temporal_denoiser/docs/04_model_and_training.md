# Stage 4 model and training

## Render audit

On 10 December 2026 the read-only audit opened all 286 archives on the RTX 3090 and decompressed all 13 required members in each one. The ZIP reads include CRC verification. Shapes, dtypes, finiteness, nonnegative radiance and depth, bounded albedo and roughness, zero initial flow, and seed uniqueness passed. Every archive has a matching metadata file and different values in the first two ray samples on the sampled grid.

At the original audit, the archives occupied 91,950,410,261 bytes (85.64 GiB) for 9,152 frames at 384 × 384. Each of the 11 archetypes has 26 seeds. There are 135 moving-light sequences, 22 static cameras, 45 whip-fast cameras, and 18 moving-hair sequences. The 26 production sequences reuse four underlying scenes, including eight each of car2 and coffee. Sequence count therefore overstates independent asset diversity. The reserved 14-scenario suite provides the stronger test of generalization to new assets.

The median sequence has a 99th-percentile flow magnitude of 18.5 pixels, and the most extreme sequence reaches 212.5 pixels by this measure (sampled every eighth pixel after frame zero). The exact per-sequence disocclusion fractions range from 0.53% to 21.49%, with a median of 3.68%. A small fixed crop can lose otherwise valid history at high camera speeds. Reprojection explicitly checks crop bounds. A still frame from each archetype also showed where guides are unreliable, especially textured surfaces behind glass, light in participating media, fine hair, and reflections.

The original loader expands renders to float32 before cropping. Stage 4 caches only the required native-dtype fields in process memory, reads from the original archives, and builds float32 crops on demand. A deterministic split reserves two entire seeds per archetype, 264 training and 22 validation. Training checkpoints are selected on fixed paired 1/4-spp eight-frame validation crops. Repeated underlying training assets can occur across this seed split. The test suite is separate.

## Training albedo migration

On 11 December 2026 the server corpus was migrated in place to `albedo_guide_version=2`. First-hit BSDF flags identified surfaces without diffuse reflection. Matching the replayed hits to archived depth and normals established the material class of each affected instance. The migration zeroed 132,020,575 albedo pixels across frames (9.78% of all pixels). This changed guide values in 158 of 286 sequences. All 286 archives have a version marker and retain their original paths and train/validation split. They now occupy 91,690,167,313 bytes (85.39 GiB).

All 598 cached training and validation clips were checked against their exact source windows, including the separately rendered high-SPP probes. Of these, 251 required corrected albedo. SHA-256 over the decompressed NPY members matched the pre-migration fingerprints for all 7,094 original non-albedo members across source and derived data. These include the independent ray samples, QMC averages, reference images, motion vectors and geometry passes. The base and fine-tuned checkpoint hashes also matched. The training pipelines loaded 1-, 4- and 12-spp samples, and the released fine-tuned model completed a read-only forward pass on a repaired crop.

The server audit lives in `results/cache/train_albedo_v2/`. The original fingerprints are in `before.json`, the geometry matches in `plans/`, and the final counts and per-sequence verification in `verified.json`. To inspect an original archive, run `PYTHONPATH=. .venv/bin/python scripts/refresh_train_albedo.py inspect <archive.npz>`. Build the raw ZIP-copy helper with `go build -o /tmp/denoiser-copy-npz-v2 scripts/copy_npz_members.go`. The `apply` and `crops` actions take the same archive path and `--copier /tmp/denoiser-copy-npz-v2`. Each replacement is verified alongside its source and installed atomically. [Migration script](../../scripts/refresh_train_albedo.py)

## Research and architecture

The released weights were trained with the original Mitsuba albedo pass. Clean radiance targets are independent of this pass. The false glossy contour in the original guide could weakly influence the output. The same checkpoint runs with corrected diffuse albedo, with a small average error increase on eight held-out training scenes and a reduction in contour error on both reflection tests. [Matched-guide evaluation](../../docs/03_dataset_and_benchmark_design.md#reflection-guides-and-checkpoint-transfer)

Bálint et al. show the value of learned filtering at multiple spatial scales and retaining temporal radiance. Their sample encoder has access to individual rays. Stage 4 instead predicts 3 × 3 gather kernels and scale-blend weights from averaged inputs. Four scales allow a noisy pixel to borrow energy from a broad region while retaining a fine-scale route for edges. [Neural Partitioning Pyramids](https://balint.io/nppd/nppd_paper.pdf)

Hasselgren et al. use reprojected output with a hierarchical spatial filter. Işık et al. separately accumulate noisy radiance and intermediate features before a temporal output filter. Those designs motivate separate history controls here. A U-Net uses current and reprojected colors along with material and geometry guides to predict how much raw radiance to accumulate, then how much previous output to reuse. Blending the raw estimate first lets static detail gain effective samples over time. [Neural Temporal Adaptive Sampling and Denoising](https://research.nvidia.com/labs/rtr/publication/hasselgren2020neuraltemp/) · [Affinity of Neural Features](https://www.mustafaisik.net/pdfs/isik2021-anf.pdf)

Robust Average Networks identify two relevant failure modes. A spatial model can learn to ignore its temporal evidence, and small nonzero kernel weights can spread an extreme highlight. Our first experiment includes ground-truth temporal differences and an explicit raw accumulator. Positive kernels can still spread fireflies. Measure the error on caustics and defocused highlights separately. [Robust Average Networks](https://arxiv.org/abs/2310.04080)

The causal model consumes averaged linear HDR RGB, albedo, world-space unit normal, camera depth, roughness and backward XY flow in pixel units. Current and past radiance features use the same current-frame scale derived from log luminance. History retains physical linear radiance, previous output, normal, log depth and age. Bounds, depth and normal disagreement attenuate reuse before the learned gate. A learned per-pixel exponent controls guarded albedo demodulation, followed by remodulation and a bounded color correction. A narrow identity path can retain detail. First-hit motion remains an approximation for reflected objects and moving shadows. The model learns to reject unreliable history and does not have reflected-object flow. Causal recurrence supports a live viewport and streaming compositing. A future-frame filter would require look-ahead and validated reverse correspondences.

## Sampling and supervision

Each training clip shares its crop, exposure, RGB gains and dihedral transform. Transposition swaps flow components and each flip negates the matching component. World-space normals follow pixels spatially and keep their component basis. Applying the same RGB gains to input and reference changes illuminant color while preserving nonnegative radiance. Applying independent random gains every frame would add artificial flicker.

At 1–8 spp, the loader mixes per-frame subsets with per-pixel subsets. Each pixel chooses distinct rays without replacement and uses the same ray indices for all three channels. Exactly half of training 4-spp draws in expectation use the native QMC render. The 12-spp draw combines eight independent rays and the separately seeded 4-spp QMC image with weights 8/12 and 4/12. Recombination changes noise realizations but gives each pixel only eight independent stored rays plus that QMC render.

For each clip, 1 and 4 spp each have probability 3/11, and 2, 3, 6, 8 and 12 spp each have probability 1/11. When choosing a subset of the eight passes, 65% of clips draw indices per pixel and frame, and 35% draw indices once per frame. The latter preserves any spatial noise correlations within the original passes. The split is a heuristic whose effect on held-out quality has yet to be measured. At a fixed pixel and frame there are only 70 possible four-ray subsets, all drawn from the same eight observations. The expected average over repeated draws at that pixel equals its stored eight-ray mean.

Interpolating an n-spp image toward the reference with coefficient sqrt(n/K) on the noisy residual approximately matches a K-spp variance under an independent-sample model. It also puts reference noise directly into the input and preserves low-spp rare-path statistics. This experiment uses real samples only. Performance at 64 or 128 spp needs independent renders at those budgets.

The loss combines normalized log-radiance error, relative color error, spatial-gradient error, motion-warped temporal error, and screen-space second differences. All temporal penalties compare predicted changes with reference changes. The renderer's disocclusion mask is available only to the loss and metrics. The model reconstructs a reliability estimate using deployable passes.

The clip loss uses one luminance scale from the first 1024-spp reference frame for all predictions and targets. Let P and R be the resulting linear RGB values and E = log1p(P) − log1p(R). For each frame, the spatial terms are mean absolute E (weight 1), mean absolute P − R divided elementwise by 0.12 + stop_gradient(P) + R (weight 0.50), and horizontal plus vertical mean absolute finite differences of E (weight 0.14). Starting at frame two, a backward-flow warp compares E with the preceding error, masking disocclusions and out-of-crop locations before taking the mean (weight 0.35). Starting at frame three, a screen-space second difference of E measures flicker (weight 0.10). The weighted sum is divided by the full clip length, including warm-up frames. See [training_loss.py](../model/training_loss.py).

## Running the experiment

From the repository root on the server, run the following commands. The audit JSON and checkpoints belong outside the dataset. Use a fresh directory for a new experiment. For an interrupted run, pass the same training options with `--resume` to restore the most recent validation checkpoint.

```bash
mkdir -p temporal_denoiser/runs/run01
.venv/bin/python temporal_denoiser/scripts/audit_training_renders.py --output temporal_denoiser/runs/audit.json
MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/train_stage4.py \
  --run temporal_denoiser/runs/run01 --steps 3600 --batch 6 --frames 6 --crop 96 --clip-workers 1
PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/benchmark_stage4.py \
  --weights temporal_denoiser/runs/run01/best.ckpt --output temporal_denoiser/runs/run01/benchmark.csv
PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/export_stage4.py \
  --weights temporal_denoiser/runs/run01/best.ckpt --output temporal_denoiser/runs/run01/model.onnx
```

The benchmark uses the existing SequenceEvaluator, reference exposure, frame stride and 24 fps video settings. It writes a separate CSV and opens it exclusively to protect earlier results. The ONNX export uses opset 18, accepts dynamic batch and image dimensions, and checks recurrent RGB and state against PyTorch in ONNX Runtime. Export requires the optional onnx and onnxruntime packages.

## Cycles pass contract

`temporal_denoiser/data/cycles.py::cycles_frame` packs one perspective frame. Supply scene-linear straight Combined RGB, Denoising Albedo, Denoising Normal, Z, Roughness AOV, Vector and the camera object's world matrix. Feed the resulting CHW frame with a leading batch dimension into `TemporalFilter(frame, history)`. Initialize history with `initial_state(frame)` and reset on cuts, resolution changes, or nonconsecutive frames. Preserve alpha separately in a compositor. The conversion assumes the standard perspective camera and a rigid camera orientation.

The first two Cycles Vector channels store previous minus current raster position. Flip the Y component for top-down model coordinates. A Blender bottom-up pixel buffer additionally requires reversing rows of every pass. Cycles writes Denoising Normal in camera space. Convert its basis to world space using the camera matrix and the Cycles-to-Blender camera Z sign. The Z pass uses camera depth. The material and denoising passes can differ from Mitsuba around glass and antialiased edges, so a Cycles render remains a separate transfer test. [Cycles camera motion](https://github.com/blender/blender/blob/main/intern/cycles/kernel/camera/camera.h) · [Denoising passes](https://github.com/blender/blender/blob/main/intern/cycles/kernel/film/denoising_passes.h) · [Camera basis](https://github.com/blender/blender/blob/main/intern/cycles/blender/camera.cpp) · [Depth pass](https://github.com/blender/blender/blob/main/intern/cycles/kernel/film/data_passes.h)

## RTX 3090 runtime findings

The host exposes one socket with 18 physical Xeon cores and 36 threads. The 264 decompressed training sequences occupy 100.93 GiB in native precision. With the trainer running, the measured resident process size was approximately 104 GiB. Reading the compressed NPZ files into array memory took about eight minutes on the first run. A second full cache would exceed physical RAM. Stored archives and the operating system's file cache should not be counted as additional permanently available memory.

An on-host CPU timing test prepared six clips from one resident sequence per batch. With six CPU worker threads, 96 × 96 × 6 preparation took 24.7 ms, compared with 123.4 ms using one worker. For 192 × 192 × 10 it took 156.2 ms versus 680.1 ms. These timings cover crop construction only. The first run used serial clip preparation overlapping GPU execution. Subsequent runs use six clip workers by default, with a separate thread assembling and asynchronously staging the next batch. Each clip has a deterministic RNG stream independent of the order in which the threads finish.

Use the server's 252-row baseline table alongside its 120-frame test data. The local project snapshot includes older 32-frame test renders and a different baseline CSV. Server baseline CSV SHA-256 is `4216d623e83cd352d751ebd30e0089a059eb30ed0066284729de18ea4fce705f`.

The first model has 442,630 trainable parameters. A CPU check, native Apple MPS check, and dynamic ONNX Runtime export check passed with the initial model. The first training run uses BF16 convolutions and float32 radiance, softmax, reductions and reprojection states. Peak PyTorch allocation at batch six, six 96 × 96 frames was 0.55 GiB. The small crop is an initial optimization pass. Larger crops preserve more fast-moving history and longer clips expose the model to its own recurrent errors.

The newly authored Stage 4 model, its training and inference helpers, and its from-scratch checkpoints use the [MIT license](../model/LICENSE). The pre-existing project components and third-party baselines retain their own licensing terms.

## Pretrained spatial candidate and hardware trials

On the frozen eight-frame validation crops at step 600, clearing history each frame changed 1-spp HDR-FLIP from 0.2327 to 0.2579 and tWarp_gt from 0.0277 to 0.0510. The temporal route helped both measures. Spatial error was still substantially above OptiX and NPPD-Small. This motivated a separate candidate with a pretrained spatial branch.

The second candidate applies a PyTorch implementation of the Intel large clean-guide HDR U-Net to temporally accumulated radiance. Its three learned routing outputs blend that estimate with the trainable kernel pyramid, adjust history reuse based on disagreement, and calibrate spatial intensity. A zero-initialized two-channel head predicts a correction of up to six pixels per axis to the analytical surface flow. The prior is fine-tuned at 2% of the temporal network's learning rate. The recurrent state and Blender inputs are identical in both candidates.

Of the hybrid's 4,299,902 trainable parameters, 3,848,387 (89.50%) are initialized from Intel's pretrained spatial U-Net, 442,630 (10.29%) from our pilot, and 8,885 (0.21%) belong to the newly initialized motion-correction and fusion heads (578 and 8,307 respectively).

The imported spatial weights and adapted network follow Apache-2.0. The Stage 4 additions use MIT. Both notices belong with the hybrid weights and exports. The import script verifies the SHA-256 digest of `rt_hdr_calb_cnrm_large.tza` against `08130cdc4f33b7a513d0073757f089ac830f900613bb5bad72ca42c52b934465`. No OIDN native library is needed for either training or inference. [Pinned Intel weights](https://github.com/RenderKit/oidn-weights/tree/28883d1769d5930e13cf7f1676dd852bd81ed9e7) · [Intel network](https://github.com/RenderKit/oidn/blob/master/training/model.py) · [License](../model/licenses/OIDN-Apache-2.0.txt)

Before joint fine-tuning, the hybrid initialized from an intermediate pilot checkpoint produced the following scene-macro averages on the 22 fixed validation crops. The NPPD baseline receives individual rays. These eight-frame measurements use HDR-FLIP on every other frame.

| Model | 1-spp HDR-FLIP ↓ | 1-spp tWarp_gt ↓ | 4-spp HDR-FLIP ↓ | 4-spp tWarp_gt ↓ |
|---|---:|---:|---:|---:|
| OptiX-Temporal | 0.13496 | 0.01873 | 0.10208 | 0.01593 |
| NPPD-Small | 0.13669 | 0.01754 | 0.10675 | 0.01561 |
| Stage 4 from scratch, step 3600 | 0.16784 | 0.02013 | 0.12397 | 0.01694 |
| Stage 4 from scratch, history reset at every frame | 0.19093 | 0.03266 | 0.14033 | 0.02414 |
| Stage 4 with spatial prior | 0.14208 | 0.01823 | 0.10526 | 0.01584 |

### Interpreting the long-run validation loss

All three methods were scored with the same clip loss on the 44 fixed validation windows from 22 held-out sequences. Each window contributes equally and is evaluated at both 1 and 4 spp. OptiX-Temporal used the averaged RGB and its usual guides. NPPD-Small used its baseline sample inputs and the same 1-spp and 4-spp variants as the existing comparison. Each method starts each window with fresh history. Columns are weighted contributions to the total, rounded independently.

| Method | Total ↓ | Spatial terms ↓ | Motion-compensated error change ↓ | Screen-space flicker ↓ |
|---|---:|---:|---:|---:|
| OptiX-Temporal | 0.091191 | 0.074122 | 0.010515 | 0.006554 |
| NPPD-Small | 0.094706 | 0.077862 | 0.010201 | 0.006643 |
| Stage 4 long01, step 2000 | 0.081878 | 0.066311 | 0.009580 | 0.005986 |

Replaying the step-2000 checkpoint reproduced the trainer's aggregate validation loss. The stronger baseline aggregate of 0.09119 is an empirical reference for this split. The hybrid improved on both baselines in all three grouped contributions. Since checkpoint selection and optimization favor this objective, image sharpness and temporal stability on unfamiliar scenes are evaluated separately on the 14-scene benchmark.

The CUDA dry runs below include a complete forward pass, backpropagation through time, gradient clipping and AdamW. Peak allocation is the PyTorch high-water mark, excluding the CUDA context. Timings use a warmed step with synthetic inputs and another small GPU job active.

| Clips × frames × crop | Peak allocated | Seconds/step |
|---|---:|---:|
| 4 × 8 × 160² | 2.93 GiB | 0.252 |
| 6 × 12 × 192² | 9.23 GiB | 0.556 |
| 6 × 12 × 224² | 12.45 GiB | 0.751 |
| 4 × 16 × 256² | 14.41 GiB | 0.888 |

The long run uses 20,000 AdamW steps, five 16-frame 256 × 256 crops per step, and two validation crops per held-out seed at both 1 and 4 spp. One validation window has eight 128 × 128 frames and the other has sixteen 192 × 192 frames. The validation score averages the 44 paired-crop scores. Selection uses only training-family validation seeds. Compare final metrics with the server benchmark after selection.

```bash
PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/import_stage4_prior.py \
  --tza third_party/oidn-weights/rt_hdr_calb_cnrm_large.tza \
  --temporal temporal_denoiser/runs/run01/best.ckpt --output temporal_denoiser/runs/hybrid/initial.ckpt
MALLOC_ARENA_MAX=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -u temporal_denoiser/scripts/train_stage4.py \
  --run temporal_denoiser/runs/long01 --initialize temporal_denoiser/runs/hybrid/initial.ckpt \
  --steps 20000 --batch 5 --frames 16 --crop 256 --lr 0.00025 --seed 403 \
  --clip-workers 5 --extended-validation --validate-every 250
```

The 3,600-step pilot completed in 494.4 seconds of optimization plus validation and the initial data load. The best validation loss was 0.110968 at step 3600, from 0.204692 before training. The selected pilot passed CUDA and native Apple MPS regression checks and successive-frame ONNX Runtime parity on CPU with both odd and even image sizes. Its checkpoint is `temporal_denoiser/runs/run01/best.ckpt` and its export is `temporal_denoiser/runs/run01/model.onnx`. ROCm remains untested. The Cycles pass test below exercises an independently rendered animation.

The long run starts from the final pilot plus the imported spatial prior, with initialization SHA-256 `8d6dfcce74bc9667ffbeaf59b24d725be2fa9bb2d2a7fdcedca71f1b16385e80`. It writes a full configuration and split to `temporal_denoiser/runs/long01`. The console log is `train.log`. Every 250 steps it atomically updates `last.ckpt`, including optimizer state and step, and updates `best.ckpt` if validation improves.

### Why fine-tune the spatial branch

A read-only comparison of the initialization with the step-1000 checkpoint confirmed that all 38 spatial-prior parameter tensors and all 42 other parameter tensors changed. The 50:1 learning-rate ratio is a design choice. Accumulated radiance has more effective samples in stable regions and may contain mixed surfaces around disocclusions. Updating the spatial filters lets them adapt to that changing input distribution and to temporal supervision. A matched run with frozen spatial weights would isolate the effect of this decision.

Published precedents include converting spatial Monte Carlo denoisers into temporal networks via learned feature interpolation, and combining reprojected radiance with learned multiscale filters. Intel has also presented a temporal denoising and supersampling architecture for Cycles. The specific experiment here tests fine-tuning the released Intel spatial checkpoint alongside a causal kernel pyramid and learned motion correction, using averaged inputs. [Robust Average Networks](https://arxiv.org/abs/2310.04080) · [Neural Partitioning Pyramids](https://balint.io/nppd/nppd_paper.pdf) · [Intel’s Blender Conference presentation](https://www.youtube.com/watch?v=50x2bgBdz-E)

## Independent render checks

The high-spp probe re-renders six frames on each of three held-out seeds (baffled GI, glossy parallax and textured surfaces). It renders true 64-spp multijitter input and combines two independently seeded 64-spp estimates for 128 spp. It renders a separate 1024-spp reference in the same scene instance and pose. Files live under `temporal_denoiser/cache/stage4_high_spp_v2` on the server. An earlier diagnostic comparing one freshly generated 1-spp realization with the archived one passed on the GI scene and differed on the glossy scene. The matched protocol avoids relying on bit-identical replay across scene instances.

The initialized hybrid's mean HDR-FLIP was 0.05583 at 64 spp and 0.05293 at 128 spp, versus 0.10917 and 0.08389 for the raw renders. Mean tWarp_gt was 0.00900 and 0.00888, versus 0.03173 and 0.02370 for raw. This supports continuing with real low-spp training for the first long run. A larger high-spp suite is needed to quantify oversmoothing across materials.

A separate Blender 5.3.1 Cycles smoke test rendered a 160 × 128 moving glossy sphere, a diffuse block, ground and an area light. Six 1-spp and 4-spp frames used independent seeds and real multilayer EXR Combined, Denoising Albedo, Denoising Normal, Z, Vector and Roughness AOV data. A separately seeded 256-spp render provided the target. The measured flow pointed left on the rightward-moving sphere. For the completed from-scratch pilot, log-L1 improved from 0.02234 to 0.00805 at 1 spp and from 0.00728 to 0.00661 at 4 spp. The corresponding temporal gradient errors improved from 0.03222 to 0.00862 and from 0.01077 to 0.00690. This small transfer check is separate from the 14-scene production benchmark.

`temporal_denoiser/scripts/verify_stage4_cycles.py` reproduces this check in standalone Python with bpy 5.3.1 and OpenEXR installed. `temporal_denoiser/scripts/probe_stage4_high_spp.py` reproduces the Mitsuba check using the server environment.

## Long run status

The 4,299,902-parameter hybrid started optimization on the RTX 3090. The first 100 steps used 17.95 GiB peak allocated VRAM, about 0.81 seconds per step, and an observed 100% GPU utilization. The render cache occupies 100.93 GiB of host RAM. The starting extended-validation loss was 0.096736. The best-checkpoint evaluator is chained to training process exit and checks that all 20,000 steps finished before starting the 14-scene, 28-row benchmark. It writes `benchmark.csv` and `comparison.csv` in the run directory. To resume an interrupted evaluation, use `bash temporal_denoiser/scripts/rtx3090_evaluate_stage4.sh temporal_denoiser/runs/long01`. The benchmark validates the checkpoint fingerprint against its manifest.

Over steps 50–250 the trainer averaged 0.795 seconds per optimizer step, about 101 cropped 256 × 256 frames/second or 6.6 million pixel-frames/second. The first 300 steps including validation took 246 seconds. The GPU reported 19,186 MiB used at the driver level, 4,958 MiB free, 100% utilization and about 246 W on its 250 W limit. At step 250 the extended-validation score fell from 0.096736 to 0.088716.

Training encloses its model forward in CUDA BF16 autocast. PyTorch's cuDNN convolution descriptor selects CUDNN_DATA_FLOAT for BF16 operands. These convolutions use the BF16 multiplication / FP32 accumulation path targeted by the server's loaded gpu_unlock module. Parameters, AdamW state and recurrent HDR radiance also use float32. The 0.795-second figure is measured with the existing unlock active. [PyTorch cuDNN descriptor](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cudnn/Conv_v8.cpp#L117-L138)

### Following the run

From a laptop, run the following to see the last few training messages and follow both training and evaluation. Ctrl-C disconnects the log viewer. Training and evaluation continue on the server.

```bash
ssh saniel@192.168.1.229 'cd ~/Temporal-Denoiser/temporal_denoiser/runs/long01 && tail -n 5 -f train.log evaluate.log'
```

Training logs an optimizer update every 50 steps and validation every 250 steps. The final training entry is `validation step=20000`. Evaluation then uses the best validation checkpoint. It appends one row per scene and SPP to `benchmark.csv`. The final `comparison.csv` appears once all 28 benchmark rows have been summarized.

At 16:08 Prague time the most recent logged training step was 550. The held-out validation loss improved from 0.096736 at initialization to 0.085994 at step 500. These values are the composite training objective measured on held-out clips. Baseline comparisons use the separate perceptual metrics.

### Step-2750 test videos

The best validation checkpoint at the pause was step 2750, loss 0.081058, SHA-256 `ee8aa2c6d485d27e490d8f138685e2387f458281e149372536e4dd8bebba9c85`. A separate preview pass reads the existing 120-frame test archives for fast camera disocclusion, moving shadows, glossy reflections, moving hair, and volumetric fog. Videos live on the server in `temporal_denoiser/runs/long01/previews_step02750/`. Each 24 fps video uses synchronized, native-size panels and one scene exposure. The upper panels show the hybrid checkpoint and the archived high-spp reference. The lower panels show OptiX-Temporal and NPPD. At 4 spp the preview uses the archived OptiX and NPPD-Large predictions. At 1 spp the baseline predictions are regenerated from the same first stored sample with OptiX and the benchmark's NPPD-Small weights.

The original trainer was suspended after logging step 3350 and subsequently retired at the user's request to release GPU and host memory for the full-model fine-tune. Its on-disk step-3250 checkpoint and the independent frozen step-2750 baseline are preserved. The old PID is obsolete. To restart the old optimization, use its original training options with `--resume`.

To regenerate the comparisons from the project root, use the preserved checkpoint.

```bash
PYTHONPATH=. .venv/bin/python temporal_denoiser/scripts/preview_stage4.py \
  --weights results/weights/temporal_base.ckpt \
  --output temporal_denoiser/runs/long01/previews_step02750 \
  --scenes 02_fast_camera_disocclusion 03_moving_light_shadows \
           04_glossy_specular_reflections 10_volumetric_fog_godrays 11_moving_hair_strands
```

### Diagnosing boiling at step 2750

The playback review identified unstable reflections on the spheres in scene 04, moving shadows in 03, and moving fog illumination in 12. The visible circles inside the spheres were less prominent in the hybrid. These are visual observations. The tests below use the original linear HDR outputs and references before video encoding. They do not identify the cause of the film-like texture.

For the temporal diagnostic, form the signed RGB error `log1p(prediction) - log1p(reference)`, average it in nonoverlapping 8 × 8 screen-space blocks, and measure its mean absolute change at one- and four-frame separations. A moving highlight tracked exactly has zero error. This measure detects coherent fluctuations spanning several pixels, while motion-compensated per-pixel error and spatial HDR-FLIP measure complementary effects. A whole-frame average can still hide a local artifact.

The inference-only probe used the checkpoint's learned flow correction to reproject a separate output history. It applied a bounded correction to the smooth part of the current log HDR output, gated by bounds, depth, normals and coarse color disagreement. The network's own state followed the original prediction. The diagnostic used no future frames or reference data for inference. Its coefficients were fixed across all evaluations.

On 22 fixed, eight-frame validation crops at 1 and 4 spp, respectively, the probe reduced one-frame patch error by 9.3% and 8.1%. Four-frame patch error rose 0.3% and 2.8%. Sampled HDR-FLIP rose 2.1% and 3.7%, and mean absolute spatial gradient error rose about 0.5% at both budgets. The simple correction was not adopted.

On the three reviewed 120-frame test sequences at 4 spp, the following are one-frame patch error and HDR-FLIP, respectively. All values are lower-is-better. HDR-FLIP uses every eighth frame and the stored benchmark exposure. NPPD is the Large baseline.

| Scene | Current | Fixed correction | OptiX-Temporal | NPPD-Large |
|---|---|---|---|---|
| 03 moving shadows | 0.00173 / 0.03815 | 0.00140 / 0.03700 | 0.00140 / 0.04816 | 0.00147 / 0.03898 |
| 04 glossy reflections | 0.00917 / 0.08391 | 0.00667 / 0.08678 | 0.00717 / 0.11898 | 0.00885 / 0.09163 |
| 12 volumetric fog | 0.00548 / 0.12066 | 0.00520 / 0.11937 | 0.00536 / 0.18003 | 0.00587 / 0.12325 |

A separate paired-noise experiment used the central 192 × 192 crop of each 32-frame held-out glossy and fog sequence (two seeds per archetype). Both streams had identical guides and motion. Their noisy colors used disjoint subsets of the eight independent stored rays, at matched 1 or 4 spp. After four warm-up frames, the one-frame changes in the signed patch errors were compared using the sum of squared stream differences divided by the summed squared changes of the two streams. Under independent draws this estimates the share of squared temporal error attributable to noise realization, subject to finite data and reference noise. At 4 spp estimates ranged from 78% to 91% for glossy and 66% to 82% for fog. Individual pixels, other frequencies, and other scenes can behave differently.

The next proposed experiment is to fork the saved checkpoint, freeze its spatial reconstruction initially, and train a gated residual correction limited to coarse spatial scales. Use paired independent noisy clips at matching poses and supervise changes against the reference over multiple lags. Evaluate short-term variation, lag and trailing at moving boundaries, spatial HDR-FLIP, reflection artifacts, and fog beam detail. Use training-family validation for model selection and retain the original checkpoint as the control. The server stores reproducible diagnostic scripts in `temporal_denoiser/runs/long01/boiling_probe/`. Run them from the project root using `PYTHONPATH=. .venv/bin/python` with `compare.py` or `paired_noise.py` from that folder.

The completed paired-noise experiment, frozen parent fingerprint, exact loss and comparison results are recorded in [the paired temporal correction report](05_paired_temporal_experiment.md).
