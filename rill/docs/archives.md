# Which test animations are trustworthy?

[Installed test projections](../results/repaired/projections.csv) · [Capture differences](../results/repaired/changes.csv) · [Original per-archive audit](../results/archives.csv) · [Animation replays](../results/bench_replay.csv) · [Training correction](motion.md) · [Rebuild and compare](../datasets/rebuild_tests.py)

## Installed test set

On December 12 the corrected 16-scene set passed installation and a second independent read from `data/test` on the compute server. All 32 files at that path are regular files. Scenes 03, 04, 08, 09, 10, 11 and 12 use newly matched inputs and references. The other nine retain their original bytes. The old suite remains available under `data/test_legacy_v1`. Retaining the originals uses about 10 GiB of extra storage. [SHA-256 pairs](../results/repaired/installation.json) list the original then corrected digests for every replacement.

The [camera check](../datasets/verify_test_rays.py) read **501,173,199 first hits** across all 1,920 frames at the installed paths. No hit missed its pixel center by over .01 pixels in either axis. The maximum was .0004991 pixels. Reprojected camera depth agreed with the stored FP32 depth everywhere on a hit. This check is independent of temporal alignment, which can fail even on correctly projected points. On a direct reread the unsigned comparison cache was rejected for exactly the seven replaced scenes.

## Scope of the problem

The audit read all 16 original 120-frame sequences at 512 × 512. The 1,920 frames passed the shape, finite-value, primary depth, normal length, guide range, first-flow and miss-albedo checks. There were no repeated 1-spp images within a frame, no identical consecutive references and no saturated reference channels. Lantern Alley had 16 individual input channel values at the FP16 limit. The largest whole-sequence discrepancy between the eight-ray average and reference was .37% in Lightwell. These checks do not prove that the correct scene was rendered. An animation can freeze in both the noisy samples and the reference while their averages still agree.

[The archive check](../datasets/check_archives.py) projects stored world positions into the previous camera. At pixels where the supplied flow differs from camera-only motion by more than .5 pixels, compare nearest previous object membership under both mappings. Restrict both to the image. Occlusion, interpolation and subpixel geometry affect these numbers. The counts measure membership, not pixel-accurate flow.

| Scene | Compared pixels | Misses with flow | Misses with camera only |
|---|---:|---:|---:|
| 04 glossy reflections | 3,234,246 | 53,501 | 10,797 |
| 08 subsurface | 549,898 | 24,324 | 3,212 |
| 09 layered glass | 238,616 | 3,949 | 7,908 |
| 10 fog | 95,392 | 10,966 | 1,254 |
| 11 hair | 7,221,873 | 306,038 | 318,215 |
| 13 Mirror Gallery | 2,041,555 | 45,680 | 115,639 |
| 16 Medusae | 5,418,695 | 816,373 | 1,982,774 |

The high absolute miss count on Medusae deserves attention when interpreting strand jitter. Mask changes at partial coverage are common there. Both Mirror Gallery and Medusae explicitly commit motion on the animator's traversal. Their flow reduces missed membership. Lightwell writes camera and lighting to the renderer's own parameter map. It had 68 held intervals, no visible primary hits moving independently from the camera by more than .5 px, and clear lighting changes. Lantern Alley similarly has moving illumination on static geometry. No evidence of this particular update bug was found in 13–16.

## Replaying the affected callbacks

Seven older callbacks edited a traversal other than the one the renderer committed. A moving area light can affect the entire scene even if the light itself is invisible in primary rays. For scene 03 the mean absolute change in log block brightness from the first to last reference was only .0005. The moving-light challenge was effectively lost.

[The replay](../datasets/replay_bench.py) evaluates frame 94 with the old and corrected callbacks, 128 × 128, 32 spp and the same fresh seed for both versions. Compare with the archived 512 × 512 reference after averaging linear radiance on a 16 × 16 grid and applying log(1 + RGB). Lower error means a closer match to the archive. Depth counts compare the two replay poses at 128 × 128, using a tolerance of .0001.

| Scene | Legacy error | Updated error | Depth pixels changed |
|---|---:|---:|---:|
| 03 moving shadows | .00390 | .25194 | 336 |
| 04 glossy reflections | .01019 | .19159 | 3,193 |
| 08 subsurface | .01022 | .31571 | 661 |
| 09 layered glass | .01108 | .18549 | 283 |
| 10 volumetric fog | .01473 | .22826 | 36 |
| 11 moving hair | .00315 | .00500 | 0 |
| 12 face | .00591 | .00785 | 0 |

The first five differences are large. The legacy pose matches the archived targets closely. In 11 and 12, the rim lights use the same faulty path. Neither light changes the primary depth at this pose. The small radiance differences at 32 spp make this a weaker test. Hair deformation writes directly to the renderer's parameters, so the strands themselves can move while the light is wrong. Both clips are included in the targeted rebuild because the lamp update is independent of the primary geometry.

## Capture and evaluation policy

The [scene factory](../../src/rendering/scenarios.py) now defaults to motion version 2 for those seven callbacks and records the version. The albedo and reference refresh tools read the recorded version and use legacy motion for unversioned archives. The prior base seeds are retained. The test set remains entirely separate from training and checkpoint selection. The original seed policy reuses some seeds across test scenes. Those test comparisons are paired, not independent samples of new scenes.

The build reads the original captures from `data/test` until the replacement suite is complete. Correcting a vector cannot recover a shadow, a transmitted pattern or light from a different pose. For each of the seven affected clips, both the noisy rays and the reference must come from the corrected geometry. The [rebuild](../datasets/rebuild_tests.py) uses a separate staging folder, reuses all nine unaffected clips by relative links and generates new 120-frame captures at 512 × 512 with 1,024-spp multijitter references. Each render uses a fresh process. The minimum free space before starting another render is 12 GiB. If interrupted, the launcher reuses completed archives and rechecks them. A separate [installation step](../datasets/publish_tests.py) handles the default paths.

The corrected suite becomes available as `data/test_motion_v2` only after all seven new clips pass the audit and comparison. The installer checks the 37-method results for each clip, verifies the full ZIP contents of the new files, records both SHA-256 digests and uses a Linux directory exchange to publish all 16 scenes together. After installation, `data/test` is the corrected default and `data/test_legacy_v1` preserves the old captures. Hard links avoid a second copy of the large files. Treat the linked files as immutable and use atomic replacement for future edits. Per-scene audits and fresh RR, ReLAX and Rill scores go to `rill/results/repaired` on the compute server. ReLAX is rerun directly. Its old prediction cache is inapplicable. The comparison uses the first stored independent 1-spp input and matches the original FP16 storage precision. The main [comparison CSV](../results/comparison.csv) and [viewer](../compare.html) describe the original captures. Do not mix historical scores for an affected scene with corrected scores. The detailed viewer uses scenes 13–16, which were unaffected.

Run on the server from the repository root with the [existing environment](training.md#experiments-and-reproduction). The audit and replay commands are independent of the background rebuild. Omit the final command if a rebuild is already active or the corrected directory exists.

```bash
python -m rill.datasets.check_archives "$RUN/archive_check.csv"
python -m rill.datasets.replay_bench "$RUN/rigid_a.csv" 3 4 9 10
python -m rill.datasets.replay_bench "$RUN/rigid_b.csv" 8 11 12
export DRJIT_CACHE_DIR=$(mktemp -d /tmp/drjit_test.XXXXXX)
export OPTIX_CACHE_PATH=$(mktemp -d /tmp/optix_test.XXXXXX)
python -u -m rill.datasets.rebuild_tests
```

To replay the historical audit after installation add `--root data/test_legacy_v1` to the archive and replay commands. Use `python -m rill.datasets.publish_tests audit` to check the installation. Use `python -m rill.datasets.verify_test_rays` for the additional per-pixel camera check. The installer also supports `restore` and `install`. The two names exchange roles after rollback. The standard prediction cache now checks source archive signatures as well as diffuse guide versions. Previously encoded comparison videos and historical score files remain tied to their capture, even if the filename is unchanged.

The first launch was interrupted before any archive was saved. The resumed log is `results/cache/prism/restore-ether.log` and the success marker is `results/cache/prism/restore_complete`. Check the published directory and the seven reports before using corrected scores.

The [new scene 03 audit](../results/repaired/03_moving_light_shadows.json) gives first-to-last change .1415 against .000456 in the old reference. The noisy signal changes by .1416 and mean eight-ray energy agrees to .003%. The first [fresh comparison](../results/repaired/03_moving_light_shadows.csv) includes the two vendor methods and 35 models. All of these measurements stay outside training.

The [new glossy reflection audit](../results/repaired/04_glossy_specular_reflections.json) reverses the anomalous membership result on scene 04. With the new animation, 29,948 of 3,314,675 motion projections miss the previous object versus 95,649 with camera-only motion. The previous figures were 53,501 and 10,797 over a different set of pixels. The two renders show different motion, so use the [new comparison](../results/repaired/04_glossy_specular_reflections.csv) as a separate benchmark.

### Why the glass membership count went the wrong way

On [the new layered-glass clip](../results/repaired/09_translucent_frosted_layered.json), motion gives 32,230 wrong nearest IDs against 31,184 using the camera alone. That comparison discards short tracks. I [checked the transformations independently](../studies/layered_motion.py) on **all** 574,353 visible cube, sphere and panel samples, including shorter tracks. Maximum surface residual was below 4.3 × 10⁻⁷ scene units. Maximum backward projection error was below .000030 pixels. Of 37,548 wrong nearest IDs over that wider population, 36,238 landed on a previous first hit more than .01 scene units closer than the reprojected point. Occlusion at the previous sample explains most of the apparent conflict. Nearest ID agreement alone is unsafe as a trigger to replace flow. [Per-object evidence](../results/repaired/layered_geometry.csv)

The fog recapture changes the count from 10,966 missed memberships with flow versus 1,254 using camera motion to [6,287 versus 6,492](../results/repaired/10_volumetric_fog_godrays.json). The latter comparison covers 100,674 samples. The previous comparison covered 95,392. The improvement in the relative ordering is small here. Keep this clip in the corrected suite because the lighting and geometry themselves changed.

The [subsurface recapture](../results/repaired/08_subsurface_scattering.json) has 25,802 misses with flow against 32,987 with camera motion across 918,013 moving samples. The archived version had 24,324 versus 3,212 across 549,898 samples. First-to-last absolute log brightness change now measures .30883 on the reference and .30946 on the independent noisy paths. There were no duplicate input draws, repeated reference frames or saturated channels in the new capture.

### Older albedo markers

Scenes 01 and 02 have version-1 albedo markers. I replayed their first hits using the material classifier in [refresh_test_albedo.py](../../scripts/refresh_test_albedo.py) without rewriting either file. The replay matched all ten contributing surface IDs per scene using depth and normals and found zero nonzero guide pixels on materials without diffuse reflection. The original arrays and their metadata stay in place.

### Preventing stale comparison frames

[Temporary comparison data](../controls.py) now carries a fingerprint of all source member names, uncompressed sizes and CRCs. A new comparison computes both vendor controls from the source sequence. When reading older caches without a signature, the reader rejects every motion-v2 recapture. Use a fresh directory for `python -m rill.controls "$EV"`. The [publisher test](../test_rill.py) runs on a private 16-scene fixture under Linux. It exercises failed preparation with duplicated controls, repeated installation, restoration, audit and refusal to switch to a damaged backup.

### Distinguishing a lighting change from a geometry change

[Capture comparison](../datasets/capture_delta.py) · [All seven reports](../results/repaired/changes.csv) · [Hair](../results/repaired/11_moving_hair_strands.json) · [Face](../results/repaired/12_realistic_face_sss.json)

Average each frame in 16 × 16 pixel blocks in linear HDR, then apply log(1 + RGB). Subtract the original from the corrected version separately for the reference and the eight-ray average. The final column is the dot product of the noisy and reference differences divided by the squared norm of the reference difference. A gain close to one means the change is also present in the lower-sample captures. It does not bound the residual noise.

| Scene | Mean absolute change | Final frame | Noisy gain |
|---|---:|---:|---:|
| 03 moving shadows | .15315 | .14149 | 1.00001 |
| 04 glossy | .16013 | .17693 | .99981 |
| 08 subsurface | .20932 | .22288 | 1.00014 |
| 09 layered glass | .15427 | .24397 | 1.00011 |
| 10 fog | .18878 | .23188 | .99936 |
| 11 hair | .00193 | .00316 | .99577 |
| 12 face | .00355 | .00592 | .98182 |

In hair and face the archived positions, motion, depth, normals and albedo have unchanged member sizes and CRCs. The noisy streams and the references changed. The 99th percentile of the absolute block change was .05002 in hair and .07266 in face. The rim light has a small average effect that is concentrated in some regions. In the first five scenes geometry and lighting changed together.

```bash
python -m rill.datasets.publish_tests audit
python -m rill.datasets.verify_test_rays
python -m rill.datasets.capture_delta
```

## Matched corrected benchmark

[All 992 rows](../results/repaired/expanded.csv) · [Per-method means, counts and timings](../results/repaired/expanded_means.csv) · [Merge checks](../reports/repaired_scores.py)

There are 60 trained variants and two vendor controls on 16 scenes. Each measurement starts with empty history and uses the first 1-spp path over 120 frames at 512 × 512. Seven scenes have freshly computed controls and model scores. The other nine are byte-identical to their original captures. The merge verifies the exact scene-method inventory and matching historical control rows. Each valid scene contributes equally. The old-contrast projection after disocclusion is signed. It has adequate support on nine scenes in the corrected set and eight in the historical set. Positive and negative errors can cancel. Use scene-level measurements too.

| Model | Native contrast ↑ | Medium contrast ↑ | Flat grain ↓ | Flat mottling ↓ | Warp error ↓ | Quiet pulse p95 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| RR | .339 | .699 | .0348 | .0164 | .0195 | .0129 |
| ReLAX | .450 | .649 | .0374 | .0190 | .0220 | .0214 |
| Veil | .298 | .606 | .0376 | .0210 | .0210 | .0188 |
| Calm | .283 | .585 | .0375 | .0209 | .0209 | .0191 |
| Still | .264 | .564 | .0378 | .0237 | .0206 | .0137 |
| Amber | .272 | .576 | .0372 | .0206 | .0207 | .0176 |
| Ochre | .313 | .584 | .0372 | .0206 | .0207 | .0175 |
| Topaz | .313 | .583 | .0372 | .0206 | .0207 | .0175 |

The higher one-pixel contrast in Ochre and Topaz coexists with lower medium-scale transfer than Veil. Still approaches RR on the quiet-change statistic but loses detail and color under motion. Neither of these metrics captures how clean a tracked contour looks. The [moving profile measurements](edges.md) address a different question. Rebuild the 62-method summary after its source tables are present using `python -m rill.reports.repaired_scores --extended`.

## Luminous curves

The six extra [Mitsuba renders](../datasets/luminous.py) are installed alongside the repaired archives in `data/train_rtx3090`. The [split](../luminous_split.json) includes 270 training sequences and the same 22 validation sequences. The separate short rigid and glass supplements remain outside those counts. The [audit](../datasets/audit.py) recognizes both the original and expanded corpus, and rejects unexpected filenames. The [manifest](../results/luminous.csv) records a SHA-256 digest and a guide fingerprint for each new file.

| ID suffix | Camera profile | Nominal px/frame | Number of layers | Emitting layers |
|---|---|---:|---:|---:|
| 286 | Hold then pan | .45 | 3 | 1 |
| 287 | Continuous | 1.1 | 2 | 2 |
| 288 | Hold then pan | 2.1 | 3 | 1 |
| 289 | Continuous | 3.6 | 2 | 1 |
| 290 | Hold then pan | 1.6 | 3 | 2 |
| 291 | Continuous | 4.7 | 2 | 1 |

Nominal speed refers to the plane through the origin. The actual speed depends on depth. Each clip has 32 frames at 384 × 384, eight independently seeded paths, the 4-spp QMC image and a 1,024-spp QMC reference. Together they use 1,522 MiB. All 28,311,552 first hits passed projection checks. Peak current-position error was .000159 px and the maximum error in motion was below .000001 px. The eight-ray mean energy divided by reference energy ranged from .999522 to .999973. This check is global and cannot rule out a local shading issue.

The paired cache writer expects its train directory to exist. The first pack attempt stopped there after the six archives passed validation. Creating the directory in the packer fixed fresh installations. Repacking required no rerender. The loaded tensor contains two disjoint 128 × 128 windows at all 32 times per training addition, for 12 windows with 37 stored channels each. [Wick](../clarity.sh) draws these using a separate random stream. The original 264 training IDs and the validation IDs stay in their original order so older recipes and the matched control are reproducible.

```bash
# From the repository root on the renderer. Existing captures are checked and retained.
python -m rill.datasets.luminous --split
for i in 0 1 2 3 4 5
do
    python -m rill.datasets.luminous --render "$i"
done
python -m rill.datasets.luminous --pack "$BANK"
```
