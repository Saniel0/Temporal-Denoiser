# Animation integrity and the rendered glass experiments

[Training audit](training.md) · [Earlier edge and lighting results](optics.md) · [Per-object evidence](../results/flow_audit.csv) · [Full repair manifest](../results/flow_manifest.json) · [New glass archives](../results/facets.csv)

**Update** · The [archive repair](repair.md) supersedes the hold-only overlay. The counts here describe the original training files and models trained with the sparse patch. The full audit found off-ray positions even on surfaces whose stored points agreed with their intended translation.

## Motion bug in the existing training data

The extra glass pilot exposed an animation error. A rotating solid kept the same silhouette even as analytical flow predicted large motion. For a six-frame center-of-shot check after the fix, the center of the solid moved from column 70.7 to 62.9. Of current glass pixels, 3.34% fell outside the preceding glass silhouette at the same pixel, versus .81% when using flow. Five rejected pilot archives never entered training or validation.

The scene builder and the sequence renderer created separate Mitsuba parameter traversals. The animator changed transforms on the builder's traversal. Committing only the renderer's traversal could leave intersections and lighting at an older pose. The motion calculation still used the new matrices. A moving rear emitter declared in scene code does not establish that the emitted light moved in the archived images. The metadata flag alone also misses emitters listed as moving objects.

The [reproduction](../datasets/replay_motion.py) uses training clip 226, a fixed camera and geometry passes only. On frames 0–11, the old code matched archived depths within tolerance at every pixel. Between frames 0 and 11, zero pixels changed their nearest object. With a single shared traversal, 19,363 pixels changed depth and 12,247 changed object. [Replay measurements](../results/replay.json)

The [generator](../../src/rendering/train_generator.py) now defaults to motion version 2 for procedural training. The albedo and high-sample replay paths use version 1 for legacy files without a version. This keeps old rays paired with their own poses. Do not mix a fresh moving reference with old static low-sample frames.

### What can safely be recovered

The [audit](../datasets/flow_audit.py) opened the 264 training archives only. It inspected all intervals with **identical camera matrices**. At least 64 in-bounds pixels on an object must move by more than half a pixel. In 75 clips at least one object met that threshold. In 58 clips there were objects with the exact same complete silhouette and depth in both frames, yet at least eight motion tracks left the object. This affected 1,233 object-frame pairs, with 406,384 of 5,021,548 inspected tracks crossing the wrong boundary. Nineteen of the 21 entirely fixed-camera clips contributed. This test cannot establish which moving-camera frames need correction. Symmetry and tangential motion can hide real movement, so the results use a strict criterion and remain reversible.

The [repair](../datasets/flow_repair.py) verifies the hold, full object mask and all its depth values again. It sets flow to zero on that object for that interval. At the same pixel the depth and instance tests pass. The original normal agreement threshold still determines disocclusion. There are 5,063,396 locations in the full correction, including slower pixels on the same objects. 489,203 disocclusion flags change. The 6.7 MiB correction files on the server are under `data/rill_motion_v1`. Their source fingerprints cover member names, uncompressed sizes and ZIP CRC values for the six affected or supporting arrays. The [manifest](../results/flow_manifest.json) is sufficient to check the counts. At this stage the overlay left all source archives untouched. This corrects inconsistent labels. It cannot restore a missing shadow or a moving emitter.

Use `rill.datasets.flow_repair.corrected_guides(name)` to read the corrected full-frame training flow and disocclusion. This loader rejects validation and test names. Before the direct migration the NPZ loader returned the uncorrected guides. After migration both loaders use the installed guides. For the long-window training bank, the corresponding sparse overlay changes just the two motion channels on a private copy of each affected window. There are 52 affected windows and 1,526,878 of 276,824,064 pixel-frames, or .55%. The mapped source bank remains unchanged.

## Independent glass supplement

[Scene generator](../datasets/facets.py) · [Archive checks](../datasets/facet_audit.py) · [All geometry and file hashes](../results/facets.csv)

The new server dataset in `data/rill_facets_v2` uses 16 training sequences (343 MiB) and four validation sequences (86 MiB). Each has 32 frames at 128 × 128, eight independently seeded 1-spp observations, the renderer's standard primary guides and a 1,024-spp multijitter reference. References accumulate four chunks of 256 in FP32 before storage. Frame 31 has a separate 1,024-spp replicate. No test assets, scene constructors, ray arrays, targets or baseline outputs enter the supplement. Its seed ranges are separate from the archived test and original training base seeds.

Each solid uses a unique, closed mesh with five beveled cross-sections. All shared edges have opposite winding. Training uses 9, 15, 27 or 42 vertices per section. Validation uses 12 or 33. Two lights sweep separately across the front and rear while colored slivers behind the solid provide refracted detail. The four modes are fixed camera and object, camera slide, object motion and both moving. The fixed camera still sees changes in illumination. The material has zero diffuse albedo. The archive loader regenerates and checks the expected mesh digest, split, identifier and seeds. Each split has equal numbers per mode. Each render process handles at most four scenes and parallel jobs use separate JIT and OptiX cache directories.

| Mean per clip | Train | Validation |
|---|---:|---:|
| Glass coverage | 37.12% | 30.08% |
| Mean eight-ray energy relative to target | −.020% | −.088% |
| Wrong glass membership without flow | 1.53% | 1.77% |
| Wrong glass membership after flow | .43% | .45% |
| Last-frame reference replicate log MAE | .00468 | .00343 |

The measured clips passed finite-value, guide, coverage, duplicate-ray, range and reference checks. The independent targets retain some residual noise. Motion was assessed against the observed silhouette. The temporary training bank grew from 14.65 GB to 15.27 GB of peak PyTorch allocation including the model and training graph. Validation examples were withheld from optimization. The four extra validation clips were scored only after model selection. [Held-out evaluation](../datasets/facet_validation.py) warms up on frames 0–7 and reports frames 8–31 for stored path indices 0 and 4 separately. The preview (local `rill/results/motion/held.png`) shows frame 23 from path zero.

## Controlled training runs

All three trials start from Veil with Glaze's seed 14933, 2,400 updates, batch size four paired crops, 20-frame unroll and the same objective. The lowest objective on the original 22 validation IDs at steps 600, 1,200, 1,800 and 2,400 selects the saved weights.

* **GlazeFlow** changes only the held-camera flow in the original training crops. The loss and procedural examples are unchanged.
* **Lustre** changes the second crop on 75% of updates to come from the rendered training supplement. This uses a separate random stream so the other draws and augmentations stay paired with Glaze. It uses the original flow on all other clips to isolate the data change.
* **Rim** adds a second recurrent signal to Lustre. A 3 × 3 convolution reads the eight full-resolution activations and predicts a signed log gain and an independent temporal gate. Bilinear reprojection transports this extra scalar alongside the six existing channels. Its gain affects the displayed RGB only. The RGB kept for the next frame retains its original update rule. The 146 new parameters start at zero, preserving the initial prediction exactly. This gives the model the option of tracking the front surface separately from changing transmitted light. It supplies no semantic label saying what the scalar should learn.

The training wrapper for Lustre was edited while that run was active and reported an extra shell command after Python exited. The recorded arguments matched the recipe. All four validation records, the final step and the selected checkpoint were verified before evaluation. Keep the launcher unchanged during a run.


## What improved

[Native Lightwell](../compare.html#study14/veil/lustre) · [Pan](../compare.html#pan/lustre/dlss-rr) · [Hold](../compare.html#hold/lustre/glaze) · [Medusae](../compare.html#crop16/lustre/veil) · [Ring still](../compare.html#crop13/lustre/veil)

**Use Lustre to inspect the glass and reflective motion. Keep Veil as the general comparison.** The rendered examples improve edge transfer inside and outside the new glass set. The additional recurrent feature buys little in this trial. Veil retains more fine structure on the bell and higher overall contrast across scenes 13–16.

| Model | Validation fine ↑ | Validation jitter ↓ | Lightwell hold medium ↑ | Pan medium ↑ | Pan jitter ↓ | Native fine ↑ | Native medium ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Veil | .419 | .1091 | .561 | .486 | .1091 | .493 | .590 |
| Silk | .346 | .1033 | .535 | .438 | .1088 | .414 | .527 |
| Glaze | .362 | .1046 | .590 | .529 | .1081 | .461 | .583 |
| GlazeFlow | .363 | .1045 | .591 | .531 | .1081 | .466 | .588 |
| Lustre | .468 | .1052 | .636 | .599 | .1079 | .510 | .656 |
| Rim | .472 | .1052 | .639 | .597 | .1079 | .510 | .656 |
| ReLAX | — | — | .665 | .852 | .1142 | .803 | .887 |
| DLSS RR | — | — | .682 | .952 | .0952 | .815 | .925 |

[Held-out glass](../results/motion/held.csv) · [Lightwell sequence](../results/motion/glass.csv) · [Native reference cross-power](../results/motion/native14.csv) · Uncropped panel sheet (local `rill/results/motion/study14.png`)

The measurements follow the [original glass protocol](optics.md#frosted-glass-in-chromatic-lightwell). The 1080p test uses a fresh 12-frame render, so compare only within this set. Compared with Glaze, Lustre restores about 29% more fine contrast in the four extra validation clips and 13% more medium contrast during the 512 pan. Jitter hardly changes. The native medium gain is 13% over Glaze and 11% over Veil. Visually, Lustre draws the right edge more clearly and strengthens the crown, but a broken pink highlight remains near the left shoulder and the second ridge is still diffuse. The reference itself is noisy. The native still cannot establish native motion stability. This is a one-seed comparison.

### Transfer to the other scenes

| Model | Moving ring contrast ↑ | Jitter ↓ | Random RMS ↓ | Mirror residue ↓ | Bell bias | Bell fine ↑ | Blue patches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Veil | .293 | .0975 | .0829 | .316 | +.211 | .152 | 22 |
| Silk | .251 | .0921 | .0541 | .434 | +.255 | .128 | 21 |
| Glaze | .266 | .0942 | .0637 | .342 | +.218 | .143 | 22 |
| GlazeFlow | .267 | .0943 | .0641 | .341 | +.214 | .143 | 22 |
| Lustre | .300 | .0955 | .0702 | .235 | +.150 | .136 | 21 |
| Rim | .300 | .0955 | .0702 | .227 | +.144 | .137 | 21 |
| ReLAX | .435 | .0981 | .0533 | .484 | +.041 | .286 | 0 |
| DLSS RR | .567 | .0768 | .0468 | .285 | +.087 | .388 | 0 |

All these checks use 512 × 512 and 1 spp. [Moving ring scores](../results/motion/rings_pan.csv) recover slightly more contrast with Lustre than Veil and less random shimmer. The shared RMS barely moves (.117 to .118). The four-frame [mirror projection](../results/lustre/mirror.csv) falls below RR, but its reverse control remains .112 against RR's .054. A weaker reflected feature can itself reduce residue. This does not establish that Lustre ghosts less than RR.

[Regional scores](../results/motion/regions.csv) show less excess light on the bell. Its bright area falls from 55.6% to 50.8% with Lustre, compared with 29.6% for RR. The loss of fine contrast makes this a partial improvement. On [paving](../results/motion/pavement_frames.csv) at frame 79 the reference is blue in 26 of 48 tiles. The [pan color error](../results/motion/pavement.csv) changes from .329 stops with Veil to .324 with Lustre. Paving medium contrast falls from .122 to .117.

Across the four unaffected focus scenes, mean full-frame contrast transfer is .609 for Veil, .575 for Lustre and .577 for Rim. RR reaches .713 and ReLAX .614. Increasing the frequency of one material helped the intended edges but lost contrast elsewhere. The next controlled comparison should use the repaired motion, a smaller fraction of rendered glass and more diversity in the backgrounds. Preserve the full-resolution RGB state. Test an independently supervised surface feature only if it improves over the same examples and losses without it.

### Cost at 1920 × 1080

The RTX 3090 medians for GlazeFlow were 3.33–3.39 ms and for Lustre 3.36–3.42 ms. Both used the same FP16 TensorRT path as Veil. Their eager PyTorch medians spanned 7.13–7.31 ms. Each clip has 480 timed frames with resident inputs, including the recurrent update. [GlazeFlow timing](../results/glazeflow/latency.json) · [Lustre timing](../results/lustre/latency.json)

[Rim timing](../results/rim/latency.json) was 4.37–4.38 ms compiled and 8.38–8.47 ms eager. TensorRT 10.16 failed to build the strongly typed graph with an FP16 auxiliary readout. A weakly typed trial yielded nonfinite values on Lightwell and was rejected. Both paths in the final timing keep the optional readout in FP32, with FP16 for the main convolutions. On 24 recurrent frames the largest per-frame mean absolute log difference between those two paths was .000100. The quality tables use the original eager half-weight model. Given the small change in quality and the extra millisecond, prefer Lustre's six-channel state.

The package passed its CPU unit tests. The new weights passed separate CPU, CUDA and 1080p FP32 ONNX checks on the server. The three new variants were not run on MPS, ROCm or Blender. The working weights stay on the server. The seven affected test archives are discussed in the [test audit](archives.md). Results on those original archives are historical until the corrected captures have been measured.

## Reproduction

Use the [environment and long-window setup](optics.md#reproduction-and-limits). The following commands run from the project root on the server. Use fresh output locations for an independent rebuild. The published full-frame overlay already exists. Omit the full option to regenerate just the memory-bank corrections.

```bash
python -m rill.datasets.flow_audit "$RUN/flow_audit.csv"
python -m rill.datasets.flow_repair "$RUN/flow_audit.csv" "$RUN/flow_repairs.npz"
python -m rill.datasets.replay_motion
export DRJIT_CACHE_DIR=$(mktemp -d /tmp/drjit_facets.XXXXXX)
export OPTIX_CACHE_PATH=$(mktemp -d /tmp/optix_facets.XXXXXX)
for start in 0 4 8 12; do
    python -m rill.datasets.facets train "$start" 4
done
python -m rill.datasets.facets validation 0 4
python -m rill.datasets.facet_audit "$RUN/facets.csv" --both
bash rill/refine.sh glazeflow lustre rim
```

The next commands refer to the validation-selected copies in `rill/work`. For new training results replace these paths with the corresponding checkpoints. Keep the listed order for the viewer.

```bash
dst="$RUN/motion"
models=(rill/work/{veil,silk,glaze,glazeflow,lustre,rim}.pt)
python -m rill.datasets.facet_validation "$dst" "${models[@]}"
python -m rill.studies.glass "$EV" "$dst" "${models[@]}"
python -m rill.studies.glass "$EV" "$dst" "${models[@]}" --native
python -m rill.studies.pavement "$EV" "$dst" "${models[@]}"
python -m rill.studies.regions "$dst/regions.csv" "${models[@]}"
python -m rill.studies.rings "$dst/rings_pan.csv" "${models[@]}" --pan
python -m rill.reports.check_viewer
```
