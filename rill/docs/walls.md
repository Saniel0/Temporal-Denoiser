# Lantern Alley beyond the paving

[Left wall](../compare.html#wall_left/fresco/dlss-rr) · [Right wall](../compare.html#wall_right/fresco/ochre) · [Near sign](../compare.html#wall_near/fresco/dlss-rr) · [Middle sign](../compare.html#wall_middle/fresco/nrd-relax) · [Distant sign](../compare.html#wall_far/atrium/fresco)

## What changes during the pan?

The shopfronts and the blue signs need separate measurements. The [wall test](../studies/walls.py) selects timber, lacquer and plaster on both sides by the world positions and diffuse colors of the [scene](../../src/rendering/lighting_scenes.py). This includes narrow dark posts, rails and luminous paper screens. The camera moves past them during changing illumination. Signs, stone paving, lanterns and curtains stay outside the wall mask. World positions and material labels are evaluation data. They are never supplied to a model.

The 512 comparison uses two independent paths at 1 spp, warmed up separately from frame zero. The first draw supplies the images. Position and exposure are identical across methods. A fixed 192 × 192 crop on each side maximizes the number of wall pixels over frames 73–85. The tables use all selected pixels on each side. The [raw results](../results/wall_signs/walls.csv) report each side and camera period separately. The following numbers give the two walls equal weight.

| During the pan | Fine | Medium | Tracked jitter ↓ | Random RMS ↓ | During hold, random RMS ↓ |
|---|---:|---:|---:|---:|---:|
| RR | 1.404 | 1.009 | .0601 | .0092 | .0043 |
| ReLAX | .820 | 1.132 | .0743 | .0349 | .0393 |
| Veil | 1.067 | .826 | .0705 | .0620 | .0394 |
| Ochre | .999 | .832 | .0694 | .0431 | .0263 |
| Fresco | 1.162 | .784 | .0675 | .0338 | .0258 |
| Atrium | 1.166 | .778 | .0683 | .0412 | .0314 |
| Sieve | 1.041 | .848 | .0696 | .0423 | .0250 |

- Fine and medium are signed transfer of the corresponding log-intensity reference bands. Fine uses the residual of a 3 × 3 average, medium the difference of 3 × 3 and 9 × 9 averages. A value of one matches the reference gain. Higher numbers can indicate overshoot. They do not measure registration or noise.
- For jitter, subtract the changing reference before applying a 5 × 5 high-pass filter. Compare the residual to the preceding frame using backward motion. Require valid reprojection, a visible prior wall and a matching instance. This gives 693,392 tracks during the pan and 1,315,800 in the hold (frames 16–39). Raster sampling and residual noise in the common reference affect this measurement.
- Random RMS takes the difference between the tracked residual changes of the two independent draws, then divides the RMS by √2. This removes any shared reference error. It cannot detect stable blur or artifacts repeated across both draws. Fresco improves on Ochre by 22% during the pan, roughly matching ReLAX on this axis. RR still has about 3.7 times less random variation than Fresco.

## The roughness approximation

The renderer deliberately assigns a [default roughness by BSDF family](../../src/rendering/renderer.py) when no override is present. Timber, lacquer and plaster all receive 0.30 on these walls. The scene uses .38, .26 and .68, respectively. As an [input sensitivity test](../results/wall_material/walls.csv), I replaced that pass only on identified shopfront materials in memory and reran both draws with the same weights. Fresco's random RMS changed from .0338 to .0334, Ochre's from .0431 to .0435 and RR's from .0092 to .0091. Fresco's medium response rose from .784 to .803. This approximation explains little of the stability gap in this test. The benchmark archive keeps the original convention for all methods. An experiment with models trained on exact roughness would answer a different question.

## Light outside the luminous strokes

The [sign diagnostic](../studies/signs.py) separates the three enamel meshes by world depth and their common finish. The near sign begins to leave the frame during the pan, so only visible strokes count. For each shape, a center pixel hits an emitting tube. Its immediate neighbors outside the stroke form the first band. Pixels two to three pixels outside the stroke form a second band. Measure linear (G + B) / 2 and divide by the reference difference between the center and the second band. This yields a contrast ratio and a signed excess in the first band. The [raw measurements](../results/wall_signs/signs/signs.csv) include two independent 1-spp paths from frame zero, measured during frames 16–39 and 48–83. The viewer shows every third frame from 40 to 76.

| Pan | Near contrast / excess | Middle contrast / excess | Far contrast / excess |
|---|---:|---:|---:|
| RR | .984 / −.033 | .931 / −.051 | .819 / −.058 |
| ReLAX | 1.153 / −.118 | 1.220 / −.117 | 1.133 / −.104 |
| Veil | 1.122 / +.095 | 1.195 / +.222 | .887 / +.176 |
| Ochre | .975 / +.128 | .750 / +.212 | .618 / +.172 |
| Fresco | .950 / +.119 | .787 / +.144 | .641 / +.124 |
| Atrium | .851 / +.086 | .620 / +.081 | .577 / +.062 |
| Sieve | 1.044 / +.010 | .857 / +.054 | .746 / +.084 |
| Kiln | .902 / +.031 | .695 / +.062 | .604 / +.089 |

Fresco retains most of the near tube contrast, but overlights its immediate surroundings. Two frames after the same tube vacates a screen location, the excess beyond the first band is .013 compared with .003 ahead of the tube. A short directional trail is plausible. Most of the visible excess occurs right at the stroke. There are too few clean vacated and approaching samples on the two small signs for the same test. Sieve better preserves separation but produces greater noise on the small signs. ReLAX strengthens contrast and darkens the shoulder. These results explain why a wall sharpness score alone can be misleading.

The follow-up uses full path-traced training captures of unrelated, procedurally generated luminous curves. [Training generator](../datasets/luminous.py) · [Training split](../luminous_split.json). No sign, shop geometry or color pattern from this test is used in those renders.

```bash
python -m rill.studies.walls rill/results/wall_signs rill/work/{veil,ochre,fresco,atrium,sieve,kiln}.pt
python -m rill.studies.walls rill/results/wall_material rill/work/{veil,ochre,fresco,atrium,sieve}.pt --material
```

## What changed when the training archive grew?

[Fish sign, same training recipe](../compare.html#wall_middle/wick/gauze) · [Distant sign](../compare.html#wall_far/wick/dlss-rr) · [Moving wall](../compare.html#wall_left/wick/gauze) · [All signs](../results/wall_final/signs/signs.csv) · [All walls](../results/wall_final/walls.csv)

Gauze and Wick are two refinements of Linen using the same teacher, random seed, revised losses and update count. The only intentional change for Wick was sampling the [six new renders](archives.md#luminous-curves) in place of part of the fourth training slot. This slot could previously contain a procedural surface or a base training window. All 12 windows were used. The [training log](../results/wick/training.jsonl) records 771 selections including setup. The comparison measures this change in sampling as a whole.

| Method | Wall medium | Wall random RMS ↓ | Fish sign contrast | Fish excess | Fish noise ↓ | Far contrast | Far excess | Far noise ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RR | 1.009 | .0092 | .931 | −.051 | .096 | .819 | −.058 | .103 |
| ReLAX | 1.132 | .0349 | 1.220 | −.117 | .381 | 1.133 | −.104 | .306 |
| Fresco | .784 | .0338 | .787 | +.144 | .150 | .641 | +.124 | .102 |
| Lattice | .844 | .0438 | .853 | +.085 | .232 | .683 | +.113 | .119 |
| Glint | .825 | .0394 | .739 | +.204 | .150 | .608 | +.162 | .097 |
| Linen | .916 | .0298 | .781 | +.195 | .102 | .626 | +.129 | .095 |
| Gauze | .889 | .0268 | .757 | +.225 | .085 | .628 | +.124 | .091 |
| Wick | .875 | .0469 | .954 | +.037 | .224 | .924 | +.039 | .220 |

Wick recovers the small tubes, with 84% less excess immediately outside the fish sign than Gauze. This costs a factor of 2.6 in noise on that sign. On the two walls together, the random component rises 75% even though the average tracked jitter is nearly unchanged (.0677 to .0673). The training addition has clear value for separating bright lines from dark gaps. It does not solve stability. A useful next test would vary how frequently those clips are drawn while holding the set of ordinary training samples fixed.

```bash
python -m rill.studies.walls rill/results/wall_final \
  rill/work/{surf,recall,veil,ochre,fresco,atrium,sieve,forge,vault,kiln,mosaic,lattice,glint,pace,orbit,shear,linen,gauze,wick}.pt
```
