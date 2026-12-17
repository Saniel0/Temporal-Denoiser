# Rill comparison release · 17 December 2026

[Results by budget](shortlist.md) · [Experiment register](experiments.md) · [Negative results](lessons.md) · [Dataset inventory](results/dataset_manifest.json) · [Screening room](screening.html)

## View the results

[Watch all 52 DaND and Rill comparisons](../results/videos/README.md) directly on GitHub. The 32 experimental Compact 792 clips remain on the compute host.

The [20-second DaND comparison](../docs/media/dand-comparison.mp4) shows Kinetic Mirror Gallery at 0:00, Chromatic Lightwell at 0:05, Lantern Alley at 0:10 and Midnight Medusae at 0:15. At each instant, the upper row shows 1 spp and the lower row shows 4 spp. The columns are NPPD-Small, OptiX Temporal, DaND, DLSS 4.5 Ray Reconstruction and the 1,024-spp reference.

**DLSS 4.5 RR** denotes the default NGX path that matched preset F (RR2) on this machine. The captures use native-resolution DLAA, driver `620.85.02` and Linux DLSSD build `310.9.0`. [Version and preset verification](docs/rr_study.md#version-used-in-the-comparison-videos)

The [metric guide](../docs/metrics/README.md) contains the summary table and links to the individual clips. The [OIDN-High comparison](../README.md#from-oidn-high-to-dand) pairs frame 33 of the 1-spp fog sequence with the [two-panel video](../docs/media/oidn.mp4). The original [three-scene comparison](../docs/media/dand.mp4) and its [single-row version](../docs/media/comparison.webp) remain available for the Moving Hair shot at 0:10.

[DaND-fast comparison](../docs/media/fast.mp4) · [Measurements from the original ten-panel videos](docs/playback.md#where-dand-fast-loses-detail)

The [GitHub gallery](../README.md) also includes [Mirror Gallery](../docs/media/rings.mp4), [Lightwell](../docs/media/lightwell.mp4), [Lantern Alley](../docs/media/alley.mp4) and [Midnight Medusae](../docs/media/medusae.mp4). Each 1-spp clip lasts five seconds at 24 fps and preserves eight 512 × 512 panels. The [builder](reports/showcase.py) checks matching source archive signatures and movie hashes, removes the original headers, then labels and combines corresponding frames. The DaND panel comes from the standard collection. The other seven come from the multi-model Rill grids retained for the gallery. These H.264 copies use CRF 17. The four native detail shots below show all six Rill models.

On the project Mac, open `rill/Watch.command`. The launcher uses the existing SSH setup and a local-only, untracked host setting. Elsewhere run `bash rill/Watch.command <ssh-alias>` from the checkout. The remote project path is `~/Temporal-Denoiser`. The terminal prints the loopback URL and stays open until Return. SSH authentication and a known host key must already work. No shared server or public listener is required. On the compute machine itself use `python -m rill.playback`. If port 8765 is busy use `python -m rill.playback --ssh <ssh-alias> --port 8766`.

The player starts with Mirror Gallery. Choose all methods, a pair, or a movable divider. Space toggles playback and arrows move one frame when the canvas area has focus. Each movie is a single synchronized grid. The pair and divider cut two rectangles out of that very same decoded frame. Use quarter speed for flicker, normal speed for trails and the uncompressed local stills for fine color detail. The Mac copy of [screening.html](screening.html) opens directly at still 79 without SSH. The separate [research viewer](compare.html) needs the untracked diagnostic PNGs already present on the two research machines. A source-only checkout contains the report tables and the [interactive numerical lighting study](lighting.html).

| Set | Content | On the compute host |
|---|---|---|
| 16 full scenes | 120 frames, 24 fps, 1 spp, five 512 × 512 panels in one row | `results/videos/rill_final/full_<scene>/` |
| Four native details | 120 frames, 24 fps, 1 spp, eight 448 × 448 windows extracted after 1920 × 1080 inference | `results/videos/rill_final/detail_<scene>/` |
| 32 standard grids | Ten panels including DaND, DaND-fast, both vendor controls and the reference at 1 and 4 spp | `results/videos/dand/<scene>_<spp>spp.mp4` |
| 32 Compact 792 grids | ReLAX, Compact 792, DaND and the reference at 1 and 4 spp | `results/videos/hybrid2ms01/memory_comparison/` |

The server video root now contains only subdirectories. Pre-existing partial local previews were filed separately under `results/videos/dand/legacy/` on the Mac. Those legacy clips predate the repair. Use the streaming viewer for the current DaND videos. Previous Git history may still include the old benchmark movies at their original paths.

**Full scenes.** Each 2560 × 616 video shows the noisy 1-spp input, NRD ReLAX, Glint, DLSS RR and the 1,024-spp reference from left to right. The December 17 update reused the three denoised panels from the previous H.264 grids. Their source hashes are in `denoised_source_sha256`. The two outer panels come from the matching test archive, using the first independent ray and the reference with the original exposure. CPU encoding with libx264 leaves the GPU available for rendering. The four native detail clips retain their original eight panels.

The Rill folders contain `grid.mp4`, `frame79.png` and `info.json`. Both full-scene and native views use the same fixed reference-derived exposure per scene across all methods. The 512 reference is 1,024 spp. The 1080p comparisons use freshly sampled widescreen cameras and omit a high-spp reference. Each model sees the complete frame starting at frame zero. No warm history is imported from the short probes. Coordinates are upper left in pixels, fixed throughout the shot.

| Shot | Window origin | Inspect |
|---|---|---|
| 13 Kinetic Mirror Gallery | 728, 312 | Front brass and turquoise profiles, fine cuts across the rear hoop, persistence inside the mirror |
| 14 Chromatic Lightwell | 552, 94 | Contrast of the frosted outline during the pan and noise inside the translucent material |
| 15 Lantern Alley | 1080, 180 | Blue stroke gaps and stability of the wall behind them. Use the full shot for the moving blue reflection |
| 16 Midnight Medusae | 880, 398 | Light around filaments, separation from glowing lace, suppression of structure in the bell |

The [Rill index](results/screening.js) contains panel order, source archive signatures, crop coordinates, byte counts, exposure, checksums and worst decoded panel error. The source signature on native clips identifies the square exposure anchor. The camera, base seed, viewport and crop are defined by [screening.py](screening.py) and [widescreen_scene](../temporal_denoiser/runs/fp16_speed01/compare_videos.py). The encoder uses H.264, CRF 12, 4:2:0 and a 24-frame keyframe interval. It decodes through the end, checks count, size and rate, and compares label masks and every panel against the source at frames 0, 40, 79 and 119. For the noisy panel the checks include full-resolution luma and RGB averaged over 2 × 2 pixels to account for shared chroma. A completed directory is published by rename. Monochrome charts and numerical errors should be computed on renderer output before encoding.

The [DaND index](results/dand.js) identifies the seven changed scenes, 03, 04, 08, 09, 10, 11 and 12. Both sample counts were regenerated in **both** collections, 28 replacements. The other 36 movies were checked and retained. The [standard generator](../scripts/generate_visuals.py) applies the original weights and pass order. Archive, binary and model checks prevent reuse of predictions from the old geometry. Both outputs are verified before either replaces its previous version. The original published benchmark scores remain historical. The new movies show corrected captures and must not be used to interpret old scores as measured on those captures.

## Which weights to use

[Six inference records](../results/weights/rill/selection.json) and [two parent records](../results/weights/rill/initializers/selection.json) give hashes, parameter counts and validation selections. These are configuration and model tensors only. Each tensor matched the selected server checkpoint exactly. For inference load `results/weights/rill/<name>.pt` with [the example](README.md#run-a-model). The following RTX 3090 FP16 TensorRT timings use the slower median and p95 of the two measured native clips. They exclude transfer and application overhead. The movies use eager FP16 PyTorch. Engine speed and eager speed differ substantially.

| Name | Update | p50 / p95 ms | Why include it |
|---|---:|---:|---|
| glint | 1,200 | 3.927 / 3.995 | Fast teacher-trained baseline for stable motion |
| lattice | 1,200 | 5.067 / 5.111 | Sharper tracked edges and better glass, more random shimmer |
| gauze | 1,600 | 8.867 / 9.013 | Quieter walls and delayed lighting |
| wick | 1,600 | 8.879 / 9.033 | More sign and filament detail at the same budget, more noise |
| atrium | 1,200 | 12.033 / 12.243 | Native outer layers, over the deployment limit |
| fresco | 1,600 | 25.878 / 26.859 | Full-grid motion reference and training teacher, over the limit |

## Reproduce the release

Use the repository root and the locked environment. The capture machine ran Python 3.13.18, PyTorch 2.15.0 with CUDA 13.2, Mitsuba 3.9.1, Dr.Jit 1.5.0, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0 and imageio-ffmpeg 0.8.2. Use a matching PyTorch build for the backend. [Baseline setup](../docs/02_sota_survey.md) covers external SDKs and [training notes](docs/training.md) cover the optional ONNX and TensorRT tools. PyTorch inference alone needs none of the comparison runtimes. From a new checkout first verify the published tensors.

```bash
uv sync --frozen
source .venv/bin/activate
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m rill.corpus --weights
python -m rill.check results/weights/rill/glint.pt --device cpu
python -m unittest rill.test_rill rill.test_release
```

**Source assets.** The [inventory](results/dataset_manifest.json) records 187 input files. Place the six Poly Haven EXRs in `assets/hdris`, Spot in `assets/train_meshes/spot.obj` and the car2, spaceship, volumetric-caustic and veach-ajar Mitsuba packages in `assets/scenes`. The latter is test-only. Test scenes 08, 11 and 12 build their own geometry on first use. See the [asset cleanup and provenance](../docs/05_asset_cleanup.md).

**Rebuild data only when missing.** Existing installed captures have already been repaired. Do not run a historical migration on newly generated v2 data. Allow ample disk for the main training set, tests and derived windows. Keep the training and test jobs sequential. Start each heavy render group with an idle GPU. Use independent cache directories when running multiple renderer processes.

```bash
python -m rill.corpus --assets
bash scripts/rtx3090_generate_train.sh
for i in {0..5}; do python -m rill.datasets.luminous --render "$i"; done
for part in train validation; do
    count=16
    if [[ $part == validation ]]; then count=4; fi
    for ((i=0;i<count;i+=4)); do
        python -m rill.datasets.facets "$part" "$i" 4
    done
done
for i in {0..12}; do python -m rill.datasets.rigid_clips train "$i"; done
python -m rill.datasets.rigid_clips validation 0 1 2
bash scripts/rtx3090_render_test_suite.sh
python -m rill.corpus --record results/local_inventory.json
```

The [main generator](../src/rendering/train_generator.py) preserves the 286 original seed slots, starting at 70000 with stride 173. It skips 67 [retired IDs](../src/rendering/training_exclusions.json). The [active split](../temporal_denoiser/data/active_split.json) keeps 204 training and 15 validation IDs in their original order. [Six luminous clips](datasets/luminous.py) occupy slots 286–291 and extend training only. The [extended split](luminous_split.json) has 210 training IDs. The 16+4 [glass](datasets/facets.py) and 13+3 [rigid](datasets/rigid_clips.py) supplements are separate. The original weights and historical reports predate the filter. Replaying a released checkpoint's training schedule on the filtered inputs changes the experiment. See the [test scenarios](../src/rendering/scenarios.py) and [lighting scenes](../src/rendering/lighting_scenes.py).

`python -m rill.corpus` compares the installed corpus with the recorded inventory. Fresh renders can legitimately differ. The original 286 sidecars did not identify their reference sampler. The original script inherited the sensor default. The project recipe calls for multijitter and the fresh generator now makes it explicit. For historical replay the generator exposes `--reference-sampler sensor` and `--motion-version 1`. The corrected original archives retain their sampled radiance, including any [legacy shading discrepancy](docs/repair.md). A fresh v2 capture animates corrected geometry physically. The exact published weights are reproducible by checksum. Training on new rays, different renderer versions or a different GPU is not expected to reproduce identical weights.

**Replay the selected training stages.** The long-window recipes need only the short validation extraction and the six new paired windows on disk, about 1.5 GiB combined. Allow about 20 GiB of shared RAM for the long training windows. Earlier short-window recipes require the full paired extraction in [training.md](docs/training.md). Training does not consume any test output, DaND output or vendor prediction.

```bash
python -m temporal_denoiser.scripts.prepare_paired_clips --validation-only
export BANK=$(mktemp -d /dev/shm/rill-train.XXXXXX)
python -m rill.datasets.long_windows "$BANK"
python -m rill.datasets.luminous --pack "$BANK"
export RUN=results/cache/replay-$(date +%s)
bash rill/retrain.sh
```

[Replay](retrain.sh) uses the frozen Crest initializer from before the guide repair for Fresco, Atrium, Lattice, Glint and Linen. Keeping the initializer avoids rebuilding defective geometry. Glint sees the frozen Fresco teacher. Gauze and Wick start from the frozen Linen selection with Fresco supervision. Only Wick uses the new luminous windows. Replaying a parent does not silently substitute that new result for its published weights. Every stage resets the optimizer and records validation every 400 updates through 1,600. Read the selected `best.pt` in the new run directory. [Shared schedule](schedule.sh), [architecture switches](full_grid.sh), [width switches](thin.sh), [motion inputs](motion_inputs.sh) and [lighting and fine lines](clarity.sh) give exact flags. Earlier parent training, controls and failed branches are linked from the [experiment register](experiments.md).

**Regenerate movies without training.** On a machine with the vendor baselines installed, use an empty output directory for new movies. The commands below run fresh inference, so they avoid the additional compression of the three reused panels in the December 17 release. Move existing movie folders aside before regenerating them. The generator verifies existing folders and skips completed renders. The Rill cache below needs about 25 GiB of free space. Run on a separate schedule from training. To reproduce the two legacy collections from scratch, also run the last four commands. In a checkout already containing the two old collections, start that part at `rill.refresh_videos`.

```bash
export CACHE=$(mktemp -d /dev/shm/rill.XXXXXX)
python -m rill.controls "$CACHE"
python -m rill.screening --cache "$CACHE" --full {1..16}
for i in 13 14 15 16; do
    python -m rill.screening --cache "$CACHE" --detail "$i"
done
python -m rill.playback --index
python scripts/generate_visuals.py --videos-only
python -m rill.refresh_videos
python -m temporal_denoiser.runs.hybrid2ms01.comparison_videos
python -m rill.dand_index
```

**Rebuild the GitHub gallery and display measurements.** The eight-panel gallery also needs Lattice, Wick and Fresco. The server keeps their four source grids under `results/videos/rill/gallery/`. To recreate them from the same cache, run `python -m rill.screening --gallery --cache "$CACHE" --full 13 14 15 16`. After indexing the complete collections, run the following from the root. The first command writes the four eight-panel movies and the Rill Mirror Gallery preview under `docs/media/`. The [second](reports/spotlight.py) builds the paired DaND reel, the OIDN comparison, the earlier DaND and DaND-fast reels, and their previews. The paired preview uses FFmpeg with SVT-AV1 and a Pillow build that decodes animated AVIF. The last recomputes [quiet regions and Lightwell response](docs/playback.md) from the 32 standard movies in `results/videos/dand/`.

```bash
python -m rill.reports.showcase
python -m rill.reports.spotlight
python -m rill.reports.playback_metrics
```

**Opening comparison.** The builder verifies the eight original movie hashes and checks that the two sample counts share a capture signature for each scene. It crops ten 512 × 512 panels directly from the original grids, adds labels and stacks both rows before encoding. The 2560 × 1112 MP4 uses H.264 at CRF 18 with the slow preset and forced keyframes at the scene boundaries. All 480 frames run at 24 fps. Each row keeps its own 1,024-spp reference panel to avoid mixing the two source encodes. The [inline AVIF](../docs/media/dand-comparison.avif) runs at 1280 × 556, SVT-AV1 CRF 28 and 24 fps, with all 480 frames in 8.20 MB. The [WebP fallback](../docs/media/dand-comparison.webp) uses the full resolution of frame 101. The full-size MP4 loads on demand.

**Encoding and color fidelity.** The first 19 Mbit/s trial reached a worst sampled panel mean absolute RGB error of 8.964 in 8-bit display units, above the builder’s limit of 6. The uncapped CRF 21 trial reached 5.226. CRF 18 reduced that to 4.062 across 160 sampled panels. Before adding the DLSS version to the labels, we compared the two uncapped encodes to the original video panels across every frame, excluding labels. Mean luma SSIM improved on all eight scene and sample-count pairs, from 0.971–0.979 to 0.983–0.987. In the final encode with the DLSS 4.5 RR labels, the worst sampled panel error was **4.057** and the largest mean absolute error after averaging RGB differences within 8 × 8 pixel blocks was **1.017**. These checks measure encoding fidelity independently of denoiser performance.

We also tried including the noisy input in a sixth column. At 39.5 Mbit/s with two-pass H.264 the worst sampled pixel error reached 26.59 on the input and 6.70 on the reference. The released five-column version keeps the reference, omits the noisy input and applies identical encoding settings to all panels. At frames 0, 40, 79 and 119 of each shot, the builder checks panel labels, mean absolute pixel error and the mean color error over 8 × 8 blocks to detect color shifts.

**Earlier DaND reel and screenshots.** The 1024 × 1112 H.264 reel uses CRF 18 and all 360 frames from three standard ten-panel movies. The builder checks source hashes, decodes the complete reel and checks label presence and panel error at frames 0, 40, 79 and 119 of each shot. The maximum observed panel MAE was 2.688 display units out of 255. The alternate WebP scales each panel to 256 × 278 including its label. It runs at the same speed as the MP4.

The five-panel stability animations pair 1 and 4 spp from the same source archive. They show NPPD-Small, OptiX Temporal, DaND, DLSS 4.5 RR and the 1,024-spp reference. For scenes 13–16, each loop covers the initial fixed-camera interval at half speed. The zero-based frame ranges are 0–39, 0–58, 0–40 and 0–45 respectively. Both five-panel fog previews use every other frame of the full five-second shot at normal speed.

**OIDN-High and DaND.** The [still](../docs/media/oidn.png) includes the noisy input alongside both denoisers at frame 33. The video uses only the two denoised panels, each at the native 512 × 512 resolution. All 120 frames play at 24 fps. Each version comes directly from the original capture. The linked MP4 uses H.264 CRF 12, the [animated AVIF](../docs/media/oidn.avif) uses SVT-AV1 CRF 12 and the [WebP fallback](../docs/media/oidn.webp) uses quality 91. The previous inline WebP showed 368 × 368 panels at 12 fps. A trial with three native panels at 24 fps reached 18.82 MB in AVIF at CRF 24. Removing the independently noisy input from the video made room for higher fidelity at 0.75 MB.

**Supplementary shots.** The separate four-way Medusae animation covers frames 36–107 at 12 fps. The hair screenshot uses frame 70, and the four Rill crops show frame 79 from the native 1080p Medusae detail comparison. No sharpening or per-method color changes are applied.

**DaND-fast reel.** The ten-second H.264 encode joins two complete 120-frame clips at 24 fps. Each row contains DaND, DaND-fast and the 1,024-spp reference from one verified capture. The 1536 × 556 MP4 uses the same label and panel checks as the main reel, with maximum observed panel MAE 2.758. Its 1104 × 400 inline version shows alternate frames at 12 fps.

**Eight-panel videos.** All four demos decoded as 120 frames at 2048 × 1112. The builder checks labels and compares panels at frames 0, 40, 79 and 119. In the released copies, maximum per-panel mean absolute RGB error against the decoded inputs was 3.76 on a 0–255 scale. The reference panels from the two input collections differed by at most 2.98 on that measure. The 48-frame Mirror Gallery preview skips alternate frames at normal speed.

`--freeze` is a maintainer operation on a research workspace with the original selected checkpoints. It is unnecessary in a fresh checkout. The recovered uncompressed images, prediction caches, temporary timing engines, working checkpoints, visual diagnostic sheets and the experimental Compact 792 videos stay outside Git. The Mac viewer uses local stills and streams the full movies over SSH. The installed models and results can be checked without starting any persistent service.
