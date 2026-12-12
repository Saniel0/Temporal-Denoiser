# What informed Rill

[Follow-up experiments on Recall, color and moving edges](optics.md) · [Interactive comparison](../compare.html)

## What the public architecture clues predict

The most useful additional primary source was NVIDIA's July 2026 application [Denoising path-traced images using transformer networks](https://patents.google.com/patent/US20260203868A1/en), especially figures 2A–2D and 3–5. It describes a possible pipeline in which previous reconstructed color and internal features can be warped together. A local embedding can mix inputs at each pixel before pooling. In the illustrated hierarchy, features pass between matching encoder and decoder levels. Attention regions can move across patch boundaries between layers. Spatial filtering, material demodulation, per-pixel temporal weights and recurrent features are also discussed. These are possible designs. The document does not identify a particular retail DLSS model or confirm its precise layers.

This makes three interventions worth separating. Keep RGB at native coordinates even when context is compressed. Test a nonlinear fusion of local and contextual features where Recall originally added linear logits. Test communication between shifted windows on the small feature map where a portable implementation can afford it. [NVIDIA's DLSS 4 report](https://research.nvidia.com/labs/adlr/DLSS4/) also emphasizes training across sampling patterns. The data experiments vary the probability and energy of a hit while preserving the expected RGB of each synthetic observation.

### Measurements of the installed models

I ran the project's benchmark-only NGX adapter with default, D, E and F preset hints on Lantern Alley and Midnight Medusae. Each run restarts at frame 56 with identical camera, motion and guide inputs, and uses the first 1-spp realization through frame 79. Default and F matched exactly on the last eight frames of both clips. D and E differed. A hint cannot confirm the selected internal graph. The older CNN remained unavailable on this installation.

| Hint | Bell medium contrast | Bell interior medium contrast | Excess near strands | Paving fine contrast |
|---|---:|---:|---:|---:|
| Default | .634 | .568 | −.0013 | .091 |
| D | .538 | .430 | −.0020 | .115 |
| E | .568 | .467 | +.0216 | .086 |
| F | .634 | .568 | −.0013 | .091 |

[Probe](../studies/regions.py) · [Region measurements](../results/optics/probe.csv) · [Measurement definitions](optics.md#how-the-probes-work)

The largest advantage of the default configuration over D here is inside the translucent bell. E has high thread contrast but also more excess light around it. The high-contrast appearance of a strand says little about whether nearby detail has survived. The motion and color tests in the [follow-up report](optics.md) use the default model.

The application also discusses temporally varying the offsets of attention windows. I tested a simple consequence by freezing scene 15 or 16 at frame 79 for 80 calls, including the noisy pixels and camera pose, with motion set to zero. I repeated this with every image-aligned input shifted horizontally by one pixel. In the central 384 × 384 area over the last 32 outputs, mean absolute log-brightness differences at offsets 1, 2, 3, 4 and 8 increased monotonically for all four hints in both alignments. For example, on Alley at the original origin, default gave .000272 at one frame and .000429 at two. There is no clear odd/even reversal in this test. Slow drift can conceal smaller periodic effects. Span uses a fixed offset between two layers, with no external frame index. [Probe](../studies/cadence.py) · [Time differences](../results/optics/cadence.csv)

## What the public sources establish

[NVIDIA's DLSS 3.5 introduction](https://developer.nvidia.com/blog/generate-groundbreaking-ray-traced-images-with-next-generation-nvidia-dlss/) describes a unified learned reconstruction task with spatial and temporal evidence and examples covering different ray-traced effects. [NVIDIA's DLSS 4 FAQ](https://forums.developer.nvidia.com/t/dlss-4-faq/321939) identifies the earlier family as CNNs and the later models as transformers. [The DLSS 4 announcement](https://www.nvidia.com/en-us/geforce/news/gfecnt/20251/dlss4-multi-frame-generation-ai-innovations/) describes attention over a wider context and multiple frames. [The second-generation RR announcement](https://www.nvidia.com/en-us/geforce/news/gfecnt/20266/dlss-4-5-ray-reconstruction-1000-rtx-games-apps-out-now/) reports improved motion and lighting response. Those disclosures leave the exact token layout, learned internal state, layer counts, supervision and parameter counts open.

The [RTXPT path tracer](https://github.com/NVIDIA-RTX/RTXPT/blob/main/Docs/Design.md) can generate specular motion from reflected-path information. Our archives have first-hit motion and lack that additional correspondence. The [existing RR integration](../../src/baselines/dlss_rr.py) approximates specular reflectance. The project calls NGX at native resolution with zero jitter. The [ReLAX integration](../../src/baselines/nrd_relax.py) uses RELAX_DIFFUSE on Combined. These are comparable project configurations. They cannot establish the ceiling of a production renderer with multiple lighting signals and true specular guides.

[AMD FSR Ray Regeneration](https://gpuopen.com/manuals/fsr_sdk/techniques/denoising/) learns filtering weights and runs separately from subsequent upscaling. Its interface supports distinct radiance signals with first-bounce albedo supplied separately. Rill uses only the available Combined pass and estimates the importance of the native diffuse color. A zero albedo guide is common on glass, pure conductors and misses. Dividing Combined directly by it would lose meaning.

## Measurements on the server

The 3090's Linux driver 620.85.02 supplies libnvidia-ngx-builtin-dlssd.so.310.9.0. SHA-256 is c220c87263770cd732e4f391d70d37e9a7a3d51de4ed6ee940dafa79cfa5a559. The available [DLSSD header](https://github.com/NVIDIA/DLSS/blob/main/include/nvsdk_ngx_defs_dlssd.h) marks A–C removed, D and E as transformers and F as RR2. No standalone CNN graph was available. The project’s [previous upload profile](../../docs/03_dataset_and_benchmark_design.md) gives a rough parameter-equivalent size. GPU transfers cannot reliably identify layer topology.

I ran the installed implementation through a scratch build of the existing benchmark adapter, setting the documented RayReconstruction DLAA preset hint before creating the feature. The scratch probe and source live in results/cache/rr_profile on the server. These files stay outside the denoiser. The hints select observed behavior and do not guarantee which internal model ran. Default and F matched exactly on the tested clip. D and E returned distinct outputs.

Lightwell frames 0–47, 512 × 512, 1 spp. I multiplied left and right radiance by 1.7 and 0.45 for frames 16–31 and left every guide and camera pose intact. Each response projects the difference between two independent runs with identical noise onto the requested change in log(1 + RGB), using the unperturbed output to define the change. A score of 1 is the full change. After removal the target is 0. Each GPU median uses 60 resident calls after warm-up over 16-frame passes with the first four frames omitted.

| Hint | GPU ms | First on | Fourth on | Sixteenth on | Fourth off | Sixteenth off |
|---|---:|---:|---:|---:|---:|---:|
| Default | 1.464 | .252 | .549 | .874 | .407 | .096 |
| D | 1.491 | .257 | .575 | .864 | .569 | .211 |
| E | 1.498 | .052 | .237 | .679 | .602 | .384 |
| F | 1.492 | .252 | .549 | .874 | .407 | .096 |

These are small-image measurements. The project's [earlier native 1080p benchmarks](../../temporal_denoiser/runs/fast02/native_comparison.md) recorded 9.32–9.74 ms median for the default RR integration on 1-spp windows. The preset behavior and lag figures motivated separate tests for lighting response and stale edges.

## Papers and architectural choices

* [Chaitanya et al., Interactive Reconstruction of Monte Carlo Image Sequences](https://research.nvidia.com/publication/2017-07_interactive-reconstruction-monte-carlo-image-sequences-using-recurrent) demonstrate the value of recurrent features and auxiliary inputs for very sparse renders. Rill transports a small feature tensor in addition to RGB.
* [Hasselgren et al., Neural Temporal Adaptive Sampling and Denoising](https://research.nvidia.com/labs/rtr/publication/hasselgren2020neuraltemp/) use reprojected feedback, multiscale kernels and joint training across frames. Rill predicts mixture weights for a small pyramid of spatial supports to cap memory traffic.
* [Bálint et al., Neural Partitioning Pyramids](https://balint.io/nppd/) motivate protecting image structure across scales. We keep the linear energy path separate from compressed features. The model never reads per-path samples. Training draws two ordinary 1-spp input images for consistency supervision.
* The project's [hybrid report](../../temporal_denoiser/runs/hybrid2ms01/final_report.md) shows that long reuse alone reduced seed sensitivity but left mottling, while per-cell decoding could produce periodic artifacts. Rill learns recurrent updates from paired rays and uses overlapping native windows, bilinearly interpolated color coefficients and a per-pixel residual. A small multiscale CNN leaves room for this decoder and recurrent state in the measured latency budget. No claim is made about matching a transformer at equal cost.

The previous [precision study](../../temporal_denoiser/docs/precision01/README.md) found that storing INT8 weights while expanding to FP16 did little for latency. The present deployment uses actual FP16 convolutions. Quantization would need a separate calibrated engine and a long-sequence validation pass.

## What happens when evidence disagrees

[NVIDIA's detailed DLSS 4 report, sections 3 and 5](https://research.nvidia.com/labs/adlr/DLSS4/) describes an architecture and implementation developed together. They report twice the parameter count and four times the compute of the prior CNN, FP8 training and inference, and fusion of successive layers and data conversion to keep activations on chip. They describe attention as aggregating information across distant samples. Their discussion of training covers varying sample correlations, including those introduced by reuse in the renderer. The report does not publish an executable graph or infer how much of a particular card's latency comes from precision. Assigning the whole 3090 timing gap to FP8 would require a controlled comparison.

[Thomas et al., Temporally Stable Real-Time Joint Neural Denoising and Supersampling](https://momentsingraphics.de/Media/HPG2022/thomas2022-temporally_stable_real_time_joint_neural_denoising_and_supersampling.pdf) separate diffuse and specular, using hierarchical filter prediction with native spatial and temporal kernels. [Interactive Monte Carlo Denoising using Affinity of Neural Features](https://techmatt.github.io/pdfs/interactiveMonteCarloDenoising.pdf) provides another way to reason about which pixels belong together. Neither paper documents the shipping RR network. For our Combined-only renderer, an important distinction is between downsampling the context used to make decisions and downsampling the observations before making those decisions.

I tested that distinction through the installed default RR model. [Probe code](../studies/rr_signals.py) · [Measurements](../results/guide_shifts.csv)

```bash
python -m rill.studies.rr_signals results/cache/lumen/guide_shifts.csv
```

For each scene I used frames 56–79 with empty history at 56. The final eight frames contributed to the scores. Each perturbation rolled one already-prepared input by two pixels along both axes throughout the window. All other fields, including the separately computed specular guide, remained aligned. The combined guide shift moved normal, depth, roughness, diffuse and specular together. The motion test instead zeroed both vector components. The reset test independently ran each of the last eight frames. To limit wrap-around I discarded eight border pixels before scoring. Delta is mean absolute deviation from the unmodified model in mean log RGB with a fixed reference scale. The table shows signed reference-oriented one-pixel contrast ratios. Each cell has the same mask as the corresponding scene control. Gallery had 80 line profiles, Alley 13,898 and Medusae 7,364.

| Condition | Gallery | Alley | Medusae |
|---|---:|---:|---:|
| Aligned | .320 | .671 | .742 |
| Shift color | −.029 | −.341 | .416 |
| Shift diffuse | .342 | .651 | .209 |
| Shift all guides | .235 | .620 | −.005 |
| Zero motion | .169 | .641 | .555 |
| Reset each frame | .208 | .639 | .456 |

Alley retains most of its line contrast on a fresh frame, and the sign reverses when the ray samples move away from the lines. Medusae relies much more heavily on the aligned diffuse guide. Its normal shift alone even increases this particular score, which illustrates why sensitivity should not be equated with quality. A single gate for a whole 3 × 3 cell cannot express these different dependencies at a boundary. This experiment supports separate access to current radiance, material and motion-aligned evidence at each pixel. Perturbations are deliberately inconsistent with physical rendering. The measurements constrain model behavior without revealing its layers.

## Why the camera hold is revealing

[NVIDIA's integration guide, sections 4.1.8 and 4.1.9](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md) explains two inputs for tracking reflections. A renderer can supply specular motion directly, or provide specular hit distance together with camera transforms. The [project adapter](../../src/baselines/dlss_rr_native.cpp) supplies first-hit motion and estimated specular albedo and does not supply these extra reflection correspondences. The measured RR response on our archive is therefore especially interesting. The [mirror measurements](overnight.md#ghosts-inside-stationary-mirrors) show a slower response to change and less old structure than Hybrid, even without that guidance. A color change connected to a moving edge calls for a different update than a smooth illumination change. Our first approach to this distinction changes training supervision while keeping the six render inputs.

## RR distinguishes weak and broad lighting evidence

[Pulse probe](../studies/support.py) · [Raw response measurements](../results/support.csv)

I replayed 32 Gallery frames with identical ray samples. On frames 12 through 19 I doubled the noisy radiance in sixteen squares on a 128-pixel grid. No guide or motion field changed. For each model the projection divides the observed change inside the squares by the least-squares unit for doubling its own unperturbed output. Inputs to the projection use log(1 + RGB / reference scale). The controls were separate runs starting with empty histories. All outputs had to match before the perturbation.

| Square side | RR first / eighth | ReLAX first / eighth | Surf first / eighth | Hybrid first / eighth |
|---|---:|---:|---:|---:|
| 2 px | .008 / .005 | .007 / .011 | .024 / .046 | .013 / .031 |
| 8 px | .022 / .143 | .026 / .105 | .066 / .191 | .058 / .171 |
| 32 px | .171 / .521 | .061 / .349 | .257 / .542 | .331 / .547 |
| 64 px | .508 / .757 | .079 / .448 | .449 / .704 | .610 / .728 |

RR largely suppressed a tiny unsupported change. The 64-pixel squares induced an immediate response about 23 times larger than the 8-pixel squares. Hybrid caught up closely by the eighth frame on broad changes but responded too readily to smaller evidence. This suggests comparing evidence at multiple scales before deciding to refresh a pixel. We cannot infer an attention window size from this result. Larger squares also change the total energy, scene-wide normalization and the mix of affected surfaces. The outside and far response fractions in the CSV measure changes in the rest of the output. They can include global exposure effects and numerical variation, especially when the response is tiny.

```bash
python -m rill.studies.support "$RUN/support.csv" rill/work/{surf,hybrid}.pt
```

## Connected strokes and memory

[Experiment](../studies/strokes.py) · [Per-frame responses](../results/strokes.csv) · [Follow-up architectures](overnight.md#follow-up-tests)

The square probe leaves shape and signal energy confounded. For a second test I added the same amount of light to 1,536 pixels per active frame over the stationary-camera segment of Mirror Gallery. In each of 64 tiles a vertical 24-pixel line is one pixel wide. A shuffled control independently shifts each pixel horizontally by up to 11 pixels, keeping the energy and affected rows identical. Both patterns persist from frame 12 through 19. A moving line translates by one pixel per frame, reaching exactly the stationary position on frame 19. A flash adds the same line only on frame 19. The steady, moving and flash inputs are identical at 19 and every input is unmodified from 20 onward. Only the noisy RGB changes. All guides, first-hit motion and camera transforms remain untouched.

Each method runs twice for each comparison, with a shared unperturbed baseline. Subtract the baseline in log intensity and project the difference onto the known change in clean RGB at frame 19. Subtract the mean response two pixels either side to discount spatial blur. One would indicate full recovery of the injected log contrast. For the first frame after removal, measure at the last active locations using the same denominator.

| Model | Steady | Shuffled | Moving | Flash | Steady after removal | Moving after removal | Flash after removal |
|---|---:|---:|---:|---:|---:|---:|---:|
| DLSS RR | .4883 | .0048 | .3239 | .2293 | .4253 | .0187 | .0040 |
| ReLAX | .0079 | .0026 | .0018 | .0010 | .0071 | .0018 | .0008 |
| Surf | .1011 | .0271 | .0241 | .0312 | .0790 | .0170 | .0239 |
| Hybrid | .0920 | .0151 | .0214 | .0302 | .0758 | .0168 | .0249 |
| Compact | .0875 | .0307 | .0229 | .0260 | .0691 | .0170 | .0191 |

Two differences stand out. First, RR reconstructs a connected steady line about 100 times as strongly as the scrambled pattern. Compact's ratio is under three. Second, RR carries 87% of the stationary response into the next frame, 6% of the moving response and 2% of the flash. Compact carries 79%, 74% and 73% respectively. The tiny RR response to the scattered pattern is sensitive to small absolute changes. The test covers one background, orientation and light level. It does not show how the internal state is represented.

This helps explain why increasing a global history gate is a poor match for the goal. The same current evidence should sometimes be shown promptly, then quickly forgotten. A long-established feature in the same location may reasonably fade more slowly. Split tests independent learned display and memory paths. The original boundary and pulse metrics remain necessary to catch the reverse failure where a rapid response causes unstable detail.

```bash
python -m rill.studies.strokes "$RUN/strokes.csv" rill/work/{surf,hybrid,compact}.pt
```
