# Data and training record

Later verification found inconsistent motion in part of the original training corpus. See the [initial motion audit](motion.md), [installed training corrections](repair.md), [new held-out glass sequences](../results/facets.csv) and [separate test archive audit](archives.md). The measurements below describe the original archive.

All commands run from the project root on the 3090. The source checkout was at c51e438. The model uses the [long01 split](../../temporal_denoiser/runs/long01/split.json), SHA-256 b9047922a8c349c5fe37b31679f036b208c3d85684ab5a3ec3d4b005470ca223. Selection is by the lowest validation loss at the scheduled checkpoints within each run. The successive designs were informed by the 16-scene stress tests. These are development comparisons, so an independent final quality claim needs fresh scenes.

## What was checked

* All 286 names are present exactly once across the split with 286 distinct scene seeds and matching version-2 metadata. There are 24 training and two validation sequences per archetype, each 32 frames at 384 × 384 with 1,024-spp references. This verifies ID separation. Asset separation relies on the existing scene generator rules.
* [The audit](../datasets/audit.py) read the actual 528 training windows and 22 evaluation windows after extraction from the server archives. It checked freshness, finite inputs, guide ranges and nonnegative radiance. Each training window spans 16 frames at 128 × 128. Each validation window is 16 frames at 192 × 192. Numerical checks cover these windows. A separate [project audit](../../temporal_denoiser/scripts/audit_training_renders.py) can check all members of every archive.
* On every second row and column of these windows, the median signed relative error between mean eight-ray radiance and mean reference was −0.021% for training. The median within-window pairwise correlation of reference-relative, clipped ray residuals was 0.00133 across windows. This is consistent with independently seeded sampling. It does not prove independence. The maximum measured pair correlation was 0.182. A shared, noisy reference can induce correlation. The generator assigns different seeds to the eight inputs for each pixel and frame.
* Nearest-neighbor backward reprojection reduced mean training-window albedo disagreement from 0.02407 to 0.01716 over in-bounds tracks. Occlusions and non-diffuse surfaces limit this check. The median 99th-percentile motion was 8.8 px/frame, with an extreme of 194 px/frame. Some fast pans move valid history outside a 96-pixel training crop.
* Only 21/264 training and 1/22 validation sequences have static cameras. 125/264 training clips are marked as having a moving light. No frosted-translucency, real-production, baffled-GI or outdoor-clutter sequence has this flag. The [generator](../../src/rendering/train_generator.py) also moves the rear emitter of the frosted pane through its moving object list. This does not set the flag. The same generator requires a flagged light for a fixed camera, so the frosted pane lacks a fully locked camera sequence. Its flat slab also lacks a bevel. The intended illumination change needs independent verification.
* After the [direct repair](repair.md), 108 of the 125 training clips with requested light motion have evidence of a stationary light. In the other 17 the light's motion could not be verified. Treat the light and motion counts here as historical generator requests.
* The earlier training runs add a localized brightness change in 35% of batches, consistently applied to both noisy draws and the target, with an explicit target delay only in Lag. The [new rendered supplement](../datasets/facets.py) uses closed beveled solids, moving front and rear lights, held cameras and independent reference checks. The original sampled colors and references remain unchanged. The training archives now contain corrected geometry and motion guides.

[Window distributions](../results/audit.json) · [Full archive outlier checks](../results/outliers.json)

### Rare HDR values

Three windows with the largest absolute mean differences triggered a second pass over their entire archives. The table counts individual channel values at 65,504. All means are arithmetic over every frame, pixel and RGB channel.

| Sequence | Content | Eight-ray mean | Reference mean | Separate 4-spp QMC mean | FP16 limit, input / reference |
|---|---|---:|---:|---:|---:|
| 207 | Volumetric caustic | .22681 | .26184 | .25676 | 20 / 0 |
| 163 | Volumetric caustic | .23599 | .27075 | .28077 | 18 / 0 |
| 046 | Volumetric SSS | 2.11978 | 2.14871 | 2.11705 | 0 / 6 |

The 13% mean deficits on the two caustic sequences deserve attention when judging absolute energy. Rare fireflies, clipping and finite sampling can all affect these estimates. The audit cannot apportion the causes. Sequence 046 also illustrates how a bright reference outlier can dominate a small crop. No outlier rays or reference pixels were edited or excluded. The subsequent archive migration only changed geometry guides and metadata. The main losses use normalized log radiance and absolute errors. The model preserves linear HDR in memory and averages before applying the logarithm on its coarse path.

## Experiments and reproduction

Activate the project environment. On this server PyTorch already supplies BF16 training. The optional fixed-size engine uses the existing TensorRT 10.16.1.11 installation. The export package directory was populated with the offline cached onnx 1.23.2 and onnxruntime 1.32.0. No vendor library is needed for ordinary Rill inference.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export RUN=results/cache/lumen
mkdir -p "$RUN" rill/work
export PYTHONPATH="$PWD:$PWD/results/cache/fp16_speed01/runtime:$PWD/$RUN/export_runtime"
export LD_LIBRARY_PATH="$PWD/results/cache/fp16_speed01/runtime/tensorrt_libs:$LD_LIBRARY_PATH"
python -m temporal_denoiser.scripts.prepare_paired_clips
python -m rill.datasets.audit "$RUN/audit.json"
python -m rill.datasets.outliers "$RUN/audit.json" "$RUN/outliers.json"
```

Preparation uses about 12 GiB of server disk for derived windows. Use a fresh output directory for each run. The paired loader packs eight RGB observations, reference and ten guide channels once into GPU memory. It samples 96 × 96 crops, six clips per update with two disjoint 1-spp observations each. Whole-frame and per-pixel choices both preserve RGB triplets. The loader transforms the flow basis on flips and transposes and keeps normals in world space. Only the averaged input, guides and history enter inference. Training uses BF16 autocast on the convolutional trunk, FP32 reductions, clipped gradients, AdamW, warm-up and cosine decay. Graph replay accelerates only training. The scripts use the first 120 training IDs for the two initial pilots. Those cover five archetypes, so use the later full-corpus runs for conclusions.

```bash
python -m rill.train --out "$RUN/pilot" --limit 120 --steps 1200 --interval 300
python -m rill.train --out "$RUN/guided" --limit 120 --steps 1200 --interval 300 --native-guides
python -m rill.training.validation "$RUN/pilot/best.pt" "$RUN/guided/best.pt" --compact --out "$RUN/pilots.csv"
python -m rill.train --out "$RUN/full" --resume "$RUN/guided/best.pt" --length 16 --steps 6000 --seed 509 --lr .001 --stable --interval 600
python -m rill.train --out "$RUN/feedback" --resume "$RUN/full/best.pt" --length 16 --steps 3000 --seed 3181 --lr .00055 --feedback --quiet --interval 500
python -m rill.training.calibrate "$RUN/feedback/best.pt" "$RUN/steady.pt" "$RUN/calibration.csv"
python -m rill.train --out "$RUN/reveal" --resume "$RUN/steady.pt" --length 16 --steps 3000 --seed 5151 --lr .00065 --reveal --interval 500
python -m rill.training.validation "$RUN/reveal/best.pt" --compact --ablate --out "$RUN/validation.csv"
```

Each continuation starts from the specified weights with a fresh optimizer. The five original terms are log-RGB absolute error, signed gradient error, paired-ray disagreement, flat-region band error and motion-compensated temporal error. The first full run increases the weight of the last three. The second adds quiet-patch change and high-contrast gradient losses. The third adds a one-sided penalty on output errors pointing toward the color of a structure that occupied the pixel two frames earlier. All masks that depend on the target are training or measurement tools. The inference model requires no disocclusion mask or clean image.

The [validation sweep](../results/feedback/calibration.csv) varied the filtered-color gate bias. Relative to the unadjusted checkpoint, a bias of +1.5 reduced the 95th percentile of quiet-patch changes from .02402 to .02056, reduced edge contrast from .653 to .627 and increased flat mottle from .01964 to .02247. Larger values lost too much structure. The sweep weights and limits are in [calibrate.py](../training/calibrate.py). The stress suite exposed how this calibration could hide trails. The last run starts from this model and trains a separate learned adjustment for each reuse gate.

[Initial pilots](../results/pilots.csv) · [First full run](../results/training.jsonl) · [Feedback run](../results/feedback/training.jsonl) · [Reveal run](../results/reveal/training.jsonl)

## Timing and quality commands

The two short bring-up renders use the existing server renderer and isolated cache directories. Each contains 12 native 1920 × 1080 frames. They are used for timing only. Each is about 1.2 GB. Reuse an existing file when present. Comparison inputs and predictions for all 16 full test clips need about 24 GiB of temporary space. We used server shared memory. The render archives, diagnostic masks and vendor predictions never enter model fitting.

```bash
export DRJIT_CACHE_DIR=/tmp/rill_drjit OPTIX_CACHE_PATH=/tmp/rill_optix
for scene in 13_kinetic_mirror_gallery 14_chromatic_lightwell; do
  test -f "$RUN/$scene.npz" || python -m temporal_denoiser.runs.hybrid2ms01.native_clip "$RUN/$scene.npz" --scene "$scene"
done
weights=rill/work/reveal.pt
python -m rill.benchmark "$weights" --clips "$RUN"/1*.npz --out "$RUN" --repeat 40
export EV=$(mktemp -d /dev/shm/rill.XXXXXX)
python -m rill.controls "$EV"
python -m rill.evaluate "$weights" "$EV" "$RUN/test.csv"
python -m rill.reports.summarize "$RUN/test.csv" "$RUN/means.csv"
python -m rill.studies.step "$weights" "$RUN/step.csv"
python -m rill.reports.preview "$weights" "$EV" results/videos/rill/replay
```

Use a new empty EV for a new reference revision. The control script runs both NGX and NRD directly on a fresh capture. Rill records the source signature in each new cache entry and rejects stale entries when the scene is replaced. Historical unsigned entries can only be used with the original capture version. Run the scripts with the working server integrations. The 1-spp tests use stored ray zero and all 120 frames with empty history at each scene start. The results store all three outputs at matched FP16 precision before scoring in FP32.

## Additional native-detail comparison

The full-frame stills showed thin features and paving detail disappearing even when patch stability was competitive. **Fine** expanded the overlapping stride-three encoder from 8 to 32 channels. The original eight channels continue to the recurrent backbone. The extra 24 and the 16 decoded features go directly to a pointwise 32-channel hidden layer and nine residuals. The last projection starts at zero, preserving the parent at initialization. The additional loss compares unblurred gradients weighted by nearby edge support in the reference. All layers are fine-tuned jointly.

```bash
python -m rill.train --out "$RUN/fine" --resume "$RUN/reveal/best.pt" --length 16 --steps 2500 --seed 1603 --lr .001 --fine --interval 500
python -m rill.training.validation "$RUN/fine/best.pt" --compact --ablate --out "$RUN/fine_validation.csv"
```

[Training trace](../results/fine/training.jsonl) · [Per-window validation](../results/fine/validation.csv) · [Test scores](../results/fine/test.csv) · [GPU measurements](../results/fine/latency.json)

**Pixel** replaces Fine's wide skip with two native 3 × 3 stride-one convolutions and a pointwise projection. These process 8 → 16 → 8 → 1 channels at every pixel. The final projection starts at zero. The brightness correction is added to the upsampled log gain before bounding it. The main 5 × 5 stride-three encoder remains. Native features see the current 1-spp sample without consulting the temporal estimate.

**Dense** uses Pixel's native branch with a 4 × 4 stride-two encoder. The history is now 960 × 540 at 1080p. The transfer from Reveal resamples its analysis filters, adjusts their area and interpolates its nine subpixel phases to four. It preserves all other parameters, including the lighting gate at the end of the head. All three continuations use the same parent checkpoint, number of updates, loss, batch size, seed and schedule. Changed parameter counts also change the random draws after initialization. This experiment compares practical recipes and cannot attribute every difference solely to the stride.

**Trace** starts from Pixel. The native head sees eight extra features containing the full-resolution diffuse guide, a log-compressed temporal RGB estimate, the subpixel residual and the direct sample weight. We initialize only the added input weights to zero. A new loss measures missing contrast by projecting signed gradient errors onto the reference gradient in 8 × 8 patches. It uses both native and lightly smoothed gradients with an edge-support weight. Paired, temporal and quiet-patch penalties remain active. This trial changes both the conditioning and objective.

```bash
python -m rill.train --out "$RUN/pixel" --resume "$RUN/reveal/best.pt" --length 16 --steps 2500 --seed 1603 --lr .001 --pixel --interval 500
python -m rill.train --out "$RUN/dense" --resume "$RUN/reveal/best.pt" --length 16 --steps 2500 --seed 1603 --lr .001 --pixel --denser --interval 500
python -m rill.train --out "$RUN/trace" --resume "$RUN/pixel/best.pt" --length 16 --steps 3000 --seed 3715 --lr .00085 --context --interval 500
for name in reveal fine pixel dense trace; do
  cp "$RUN/$name/best.pt" "$RUN/$name.pt"
  python -m rill.training.validation "$RUN/$name/best.pt" --compact --ablate --out "$RUN/${name}_validation.csv"
done
python -m rill.studies.resolution "$EV" "$RUN/detail" "$RUN"/{reveal,fine,pixel,dense,trace}.pt
for scene in 15_lantern_alley 16_midnight_medusae; do
  DRJIT_CACHE_DIR="/tmp/rill_drjit_$scene" OPTIX_CACHE_PATH="/tmp/rill_optix_$scene" \
    python -m rill.studies.widescreen "$scene" "$RUN/detail" "$RUN"/{reveal,dense,trace}.pt
done
```

The optional [widescreen check](../studies/widescreen.py) generates 12 native frames in RAM per invocation, preserving vertical field of view. All methods use the first independent ray at each pixel and start with empty history at frame 68. Only the crop of frame 79 is saved. Its separate 128-spp reference uses 32 independent four-sample multijitter renders combined in FP32. That image is useful for locating structures. Its remaining noise and short warm-up make it unsuitable for ranking temporal quality. The 16-scene benchmark continues to use the 1,024-spp archives.
