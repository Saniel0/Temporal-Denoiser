# Correcting existing renders without replacing their sampled colors

[Research log](../../docs/04_rill_research_log.md) · [Per-object evidence](../results/surface_poses.csv) · [Test captures](archives.md) · [Earlier camera-hold correction](motion.md)

## Installed training data

The server's default `data/train_rtx3090` contains the repaired geometry. The migration and reread passed on all 286 archives. The [per-archive audit](../results/train_migration.csv) includes original and installed guide fingerprints. A total of 234 NPZ files changed. The other 52 retained their original members. Every sidecar records the guide and replay versions. The rollback material takes 1.6 GiB.

| Split | Repaired archives | Vectors changed | Positions changed | Visibility flags changed |
|---|---:|---:|---:|---:|
| Training | 216 / 264 | 73,833,405 | 36,067,374 | 19,625,108 |
| Validation | 18 / 22 | 6,921,191 | 3,730,919 | 2,172,151 |
| Total | 234 / 286 | 80,754,596 | 39,798,293 | 21,797,259 |

Counts overlap across fields. There were 80,755,050 distinct changed pixel-frames. The position repair includes all translated points on a proven fixed silhouette, including those displaced by less than .01 pixel. That explains why the position count slightly exceeds the count above the projection threshold. The 5,063,396 sites in the historical sparse training patch all agree with the new motion and disocclusion values. The audit reread each changed member and compared SHA-256 digests with the preflight plan. For copied members, including all radiance and reference arrays, it checked archive member sizes and ZIP CRCs.

The derived-cache pass checked 70 windows, changed 36 and found zero changes on a second pass. These include the validation crops and the cached higher-sample probes. The training RAM bank was refreshed with both 32-frame crop locations for all 264 IDs. The historical in-memory bank is no longer active. Repeating the archive reread produced matching per-field counts, input and output fingerprints and projection statistics for every clip.

## Why the first repair was insufficient

The training generator could write a transform into one parameter map while the renderer committed another. The old paths do not fail uniformly. An object can retain its original intersections, report a translated shading point and claim motion all at once. Silhouette and depth checks on fixed cameras found some of the damage. They missed changing cameras, hidden lights and translated positions. A single projection of an archived point into the previous camera is also insufficient if the point already disagrees with its own camera.

I used three independent checks on the 264 training and 22 validation archives. The split in `temporal_denoiser/runs/long01/split.json` is unchanged. No test assets, test labels or vendor predictions enter any of these checks.

1. [Reproject and trace](../datasets/inspect_train.py) the primary points against the initial scene on the CPU. Compare the archived vector to the camera-only prediction. Trace from the saved camera through the saved position for candidates. Occlusion and the possibility that the point itself is wrong make this a diagnostic only.
2. [Recover each shape](../datasets/verify_poses.py) by projecting the generator's relative translations and matching the observed backward vectors. Use the actual per-archive IDs. CPU and CUDA enumeration can differ. Check the entire observed point cloud against both stationary and translated geometry. The sphere test uses a unit radius, the box uses its supporting planes, and the rectangle uses plane distance and both finite extents. A translated in-plane rectangle can fit both poses over most of its interior. In clip 190 the translated version misses by .000362 in normalized coordinates. The stationary pose fits within .00000029 and all 3,008 probed first hits match. That case needs the extra evidence in [the migration](../datasets/migrate_train.py).
3. [Project every hit back into its own frame](../datasets/check_rays.py). This last test changed the interpretation of cube motion. In clip 015, translated points match the cube surface yet miss the actual pixels by up to 62.75 pixels on one cube. The silhouette stays fixed as the shading points move. Undoing the reported translation restores those points to their originating camera rays. For a truly moving cube the original positions already project correctly.

| Observed rigid or deforming track | Train | Validation | Treatment |
|---|---:|---:|---|
| Stationary sphere or finite panel with phantom flow | 280 | 24 | Use camera motion |
| Displaced cube positions on fixed intersections | 142 | 13 | Recover the intersections, depth and camera motion |
| Genuinely moving cube | 15 | 3 | Retain original data |
| Deforming hair | 16 | 2 | Retain original data |

Of **1,309,809,271** primary hits, **39,605,567** missed the originating pixel by over .01 px in at least one coordinate. The largest error was 243.406 px. After subtracting the recorded vertex translation only where the corrected pose passed the camera check, the maximum across the corpus was **.001837 px**. All 18 genuine cube tracks occurred in the animated hair scenes. Updating hair on the committed traversal is consistent with a geometry rebuild, though these tests do not trace the renderer's internal acceleration structure.

## Repair boundaries

The goal is to make the guides describe the **visible surfaces** actually sampled. Keep the original eight independent rays, 4-spp QMC image, 1,024-spp reference, normals, albedo, roughness, camera, field of view and IDs. At a corrected position the depth is the reprojected camera Z. Reproject into the previous camera at its recorded precision and use exact zero on camera holds. Recompute the renderer's disocclusion tests on the corrected tracks from the saved normals and corrected depths. The archived normals have half precision. Pixels outside the affected objects retain their original masks. A valid vector need not point to a visible previous surface.

Geometry edits cannot recover shadows or lighting that were never rendered. Shading evaluated at translated vertices may change even if the silhouette stays still. Those clips retain the original radiance and are flagged with `legacy_shading_may_move`. The JSON sidecars distinguish `motion_version=1` for the callback needed to replay the original paths from `motion_guide_version=2` for the repaired labels. A requested moving light with observed fixed intersections is recorded as stationary. An invisible or unverifiable light gets a null motion flag and retains its requested flag. Do not use the historical generator flag as an observed dynamic-light label.

## Recovery and integrity

The migration backs up original metadata and exact sparse values for every changed member in `data/train_geometry_legacy_v1` on the server. It verifies a reconstruction of the original arrays against SHA-256 before applying changes. Each source NPZ is checked against its plan. The project's [raw ZIP member copier](../../scripts/copy_npz_members.go) streams untouched members, checks file sizes and CRC records, reloads the replacement arrays for strict equality, then replaces one archive atomically. The JSON sidecar is replaced separately. Run the audit after any interruption. A scratch-copy round trip for clip 015 covered 766,072 sites, including 143,961 changed mask values. All original ZIP member sizes, CRCs and the metadata matched after restoration.

The original hold patch remains useful to reproduce earlier experiments. `rill.datasets.flow_repair.corrected_guides` verifies and uses the installed guides directly on migrated training IDs. Do not apply a second historical overlay. Existing in-memory windows and previous model results describe their own input versions. Validation measurements from different guide versions should be kept separate.

## A small set of real rigid motion

[The supplement](../datasets/rigid_clips.py) recaptures 16 training and four validation camera sequences at 128 × 128 for 32 frames with the fixed callback. Each keeps its original split and uses new paths, eight 1-spp observations, the 4-spp QMC input and a 1,024-spp QMC reference in 256-spp chunks. Its geometry comes from the original training and validation families. These are additional motion examples, not independent new scenes. The selector favors visible objects, glossy surfaces, painted materials and glass. Each new clip must pass the surface, current projection and backward projection checks before publication. The 512 × 512 test archive is handled independently.

## Operating notes for the render host

Run the following from the project root using the existing Python environment. The plans, sparse backups, training archives, derived windows and weights stay on the compute server. The first two geometry passes are deliberately conservative and must be followed by the camera check. Never classify or write an object from the first two passes alone. Process independent groups in separate JIT cache directories. Each process exits after at most eight scenes.

The initial plan was produced from original inputs. On a migrated host use the saved plans to audit the active data. The inspection commands here are for reproducing the plan from unmigrated sources.

```bash
export RUN=results/cache/prism
export DRJIT_CACHE_DIR=$(mktemp -d /tmp/drjit_check.XXXXXX)
export OPTIX_CACHE_PATH=$(mktemp -d /tmp/optix_check.XXXXXX)
go build -o "$RUN/copy_npz_members" scripts/copy_npz_members.go
for i in $(seq 0 8 285); do
    end=$(( i + 7 < 285 ? i + 7 : 285 ))
    ids=$(seq "$i" "$end")
    python -m rill.datasets.inspect_train "$RUN/geometry" $ids
    python -m rill.datasets.verify_poses "$RUN/geometry" "$RUN/poses" $ids
    python -m rill.datasets.check_rays "$RUN/poses" "$RUN/rays" $ids
done
mkdir -p data/train_geometry_legacy_v1
cp -R "$RUN/rays" data/train_geometry_legacy_v1/plans
```

The migration command accepts `stage`, `apply`, `audit`, `cache` and `restore`. Use the saved plans from the same original archives throughout. Stage all undo files before applying. The audit checks the new digests and member lists. The cache refresh should run with idle validation and training readers. Rebuild any stale RAM banks before training. The repair step for existing RAM windows only replaces the depth and motion channels after checking the matching normals.

```bash
plans=data/train_geometry_legacy_v1/plans
copier=results/cache/prism/copy_npz_members
python -m rill.datasets.migrate_train stage "$plans" "$copier"
python -m rill.datasets.migrate_train apply "$plans" "$copier"
python -m rill.datasets.migrate_train audit "$plans" "$copier" --report rill/results/train_migration.csv
python -m rill.datasets.migrate_train cache "$plans" "$copier"
python -m rill.datasets.long_windows --repair "$BANK"
```

For a new RAM bank instead use `BANK=$(mktemp -d /dev/shm/rill-train.XXXXXX)` and `python -m rill.datasets.long_windows "$BANK"`. The bank must contain 264 training IDs. Archival validation windows stay separate. A rollback of one source, for example `python -m rill.datasets.migrate_train restore "$plans" "$copier" --ids 15`, also requires rebuilding any downstream windows before use. Do not mix guide versions in a new training session.

For the motion examples, use a fresh render process per group. Existing outputs are checked before reuse.

```bash
for i in 0 4 8 12; do
    python -m rill.datasets.rigid_clips train $(seq "$i" "$((i+3))")
done
python -m rill.datasets.rigid_clips validation 0 1 2 3
python -m rill.datasets.rigid_clips report
```

### Supplement measurements

All [20 new sequences](../results/rigid.csv) passed the analytical checks. Together they occupy 705 MiB. The maximum absolute first-hit projection error is .000370 pixels. The largest error in backward projection over the moving shapes is .000083 pixels. Across clips the eight-ray average differs from reference energy by at most .114%.

For visible cubes and spheres whose relative motion exceeds a quarter pixel, the check compares previous nearest instance IDs under the actual motion and camera-only motion. Require both locations in bounds. In training the supplied motion misses 14,433 of 928,997 matches compared with 27,728 using camera motion. In validation it misses 3,576 of 162,547 compared with 9,627. Some individual clips go the other way. The independent geometry checks establish correctness more reliably than the nearest-ID test at an occlusion.

[The validation-only comparison](../datasets/rigid_validation.py) uses the first two independent draws after checkpoint selection. It examines neighbor pairs across different IDs with at least one independently moving surface after the first eight frames. Retain reference steps greater than .15 in mean log color. Transfer is signed least-squares gain. Lost steps have less than one quarter of their reference signed response. Temporal error uses visible motion tracks within two pixels of an object edge. The independent component is the RMS difference of the two error changes divided by √2.

## Reading metadata after installation

The original training sidecars requested a moving light in 125 training and 10 validation clips. Direct hits established a fixed surface for 108 and six, respectively. We marked the remaining 17 and four requests as unverified. A null value means unknown. Scenes may contain additional emissive surfaces outside this flag. The warning about potentially displaced shading is set for 102 training and 11 validation clips. Those counts describe whole clips containing at least one corrected vertex position, not the fraction of all samples affected.

The [updated coverage counts](edges.md#moving-edges-after-the-archive-correction) include full camera movement as well as exact holds. The training archive fixes reduced the number of qualifying moving edges by 8.6%. The new motion clips more than double the density of these edges within the added windows.

### Original hold detector after repair

Running `python -m rill.datasets.flow_audit rill/results/transport/hold_check.csv` against all 264 training IDs produced [183 moving object-frame pairs](../results/transport/hold_check.csv) in four clips during exact camera holds. None retained an identical mask and depth. The contradictory subset went from 1,233 to **zero**. Genuine motion remained. Across the 1,397,775 qualifying pixels, flow reduced missed previous object memberships from 113,515 with no warp to 48,571. This check is independent of the sparse rollback indices. It only covers fixed-camera intervals.

### Held-out motion results

[Fresh rigid validation](../results/transport/rigid_validation.csv) uses the four motion-v2 validation clips. The table gives equal weight to each clip. Metrics are measured after the scheduled checkpoint selection on the 22 base validation windows.

| Model | Moving step gain ↑ | Lost ↓ | Error on tracks ↓ | Independent RMS ↓ |
|---|---:|---:|---:|---:|
| Veil | .547 | .300 | .050 | .065 |
| Crest | .559 | .279 | .049 | .063 |
| Mesa | .564 | .265 | .047 | .057 |
| Amber | .547 | .270 | .045 | .053 |
| Ochre | .579 | .265 | .045 | .050 |
| Topaz | .596 | .270 | .045 | .050 |

The higher contrast of the new material responses is also visible outside the four named stress scenes. Its size depends on the scene. The gap between Ochre and Topaz is small and the slightly higher response of Topaz comes with more lost steps. These 128 × 128 recaptures use four validation-family seeds. They do not measure performance on new productions.
