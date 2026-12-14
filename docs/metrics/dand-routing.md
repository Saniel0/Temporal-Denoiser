# How DaND blends a frame

The released FP16 model combines two current estimates with a reprojected previous output. Both current estimates start from the same **accumulated radiance**, a running blend of noisy HDR observations. A low weight for direct output reuse can still mean substantial reliance on earlier observations.

The temporal U-Net predicts four sets of local filters plus controls for albedo demodulation, scale mixing and color correction. A narrow bypass lets accumulated color through this branch unchanged. The fine-tuned OIDN network instead predicts an image from accumulated color, albedo and normals. Fusion compares OIDN against both the kernel result and the old output in log space. It also adjusts OIDN brightness. Neither spatial estimate is a clean reference.

## Measurements

For each pixel, let *w* be the fusion gate favoring corrected OIDN, and *r* the final reuse gate after the geometric validity check. The effective coefficients are (1 − r)w for OIDN, (1 − r)(1 − w) for the kernel branch and r for the previous denoised RGB. The kernel number includes its small identity bypass. These coefficients sum to one. They measure direct blending, not energy, importance or parameter count.

The following means use all pixels of frames 16–119 after 16 frames of warm-up. Edges are pixels whose 3 × 3 neighborhood contains multiple first-hit instance IDs. This includes stationary geometry and does not detect reflected outlines inside a mirror.

|Scene|SPP|Region|OIDN|Kernel|Previous output|
|---|---:|---|---:|---:|---:|
|Mirror Gallery|1|Full frame|28.02%|4.65%|67.34%|
|Mirror Gallery|1|Edges|40.50%|3.90%|55.60%|
|Lightwell|1|Full frame|20.56%|2.37%|77.06%|
|Lightwell|1|Edges|29.51%|2.83%|67.66%|
|Mirror Gallery|4|Full frame|33.92%|6.91%|59.16%|
|Mirror Gallery|4|Edges|43.95%|5.61%|50.44%|
|Lightwell|4|Full frame|24.79%|3.70%|71.51%|
|Lightwell|4|Edges|32.57%|3.96%|63.47%|

## What the interventions measure

Each control starts from empty history, processes the same 120 frames and feeds its own predictions back into subsequent frames. The first three controls change only a single blend operation. Removing a candidate's color leaves its disagreement features available to fusion. The last control also zeros the three OIDN-minus-kernel log differences, keeping the OIDN brightness adjustment and OIDN-minus-history comparison. Direct reuse off still allows input accumulation and access to history in the network. All tests reuse the trained weights. These are inference interventions, not comparisons with newly trained smaller architectures.

|Scene|SPP|Control|Image error|Edge error|Quiet error|Light change error|
|---|---:|---|---:|---:|---:|---:|
|Mirror Gallery|1|DaND|6.5385|15.1131|1.5196|—|
|Mirror Gallery|1|No kernel color|6.5966|15.1285|1.5273|—|
|Mirror Gallery|1|No OIDN color|9.1927|22.6874|2.6270|—|
|Mirror Gallery|1|No output reuse|6.5995|15.4872|2.8552|—|
|Mirror Gallery|1|No kernel color or comparison|6.6035|15.1662|1.5243|—|
|Lightwell|1|DaND|13.3344|15.4389|2.3976|6.5129|
|Lightwell|1|No kernel color|13.3503|15.4653|2.3945|6.5689|
|Lightwell|1|No OIDN color|14.7786|17.9364|3.6937|7.2348|
|Lightwell|1|No output reuse|12.0800|15.1658|3.7787|5.1319|
|Lightwell|1|No kernel color or comparison|13.3342|15.4730|2.3810|6.5436|
|Mirror Gallery|4|DaND|5.1882|11.7150|1.1521|—|
|Mirror Gallery|4|No kernel color|5.1764|11.6932|1.1584|—|
|Mirror Gallery|4|No OIDN color|7.2032|18.5016|1.8264|—|
|Mirror Gallery|4|No output reuse|5.1153|11.7896|1.7797|—|
|Lightwell|4|DaND|11.8179|13.6992|2.0538|5.3147|
|Lightwell|4|No kernel color|11.8607|13.7944|2.0591|5.3387|
|Lightwell|4|No OIDN color|12.5206|15.6999|2.8863|5.8866|
|Lightwell|4|No output reuse|10.8151|13.4019|2.7270|3.7235|

Values are absolute RGB errors in display units from 0 to 255 against the corresponding 1,024-spp reference. Each frame uses the same scene exposure and ACES and sRGB transforms before any video compression. Quiet error averages 8 × 8 blocks where no reference channel changes by more than three units over four frames. It measures the absolute mismatch between predicted and reference changes, pooling all accepted blocks in frames 16–119. Lightwell change error measures eight-frame changes in all 8 × 8 blocks on frames 18–58 during the fixed-camera lighting transition. The two diagnostics measure different behavior. The [playback scores](../../rill/docs/playback.md) use encoded video and different sampling for the lighting mask.

## Reproduce

From the repository root on the rendering host with the current test archives and [FP16 pack](../../temporal_denoiser/runs/precision01/fp16.pt), run the [measurement script](../../temporal_denoiser/scripts/measure_routing.py) in its own process.

```sh
python -m temporal_denoiser.scripts.measure_routing
python -m temporal_denoiser.scripts.measure_routing --without-kernel
```

Per-frame CSV files and preview PNGs go under `results/cache/dand_routing`. The second run writes a separate `without_kernel` directory whose “full” output is the modified model. The probe checks the weighted reconstruction on every normal frame, and checks bitwise identity with uninstrumented inference on frames 0, 32 and 79. Its six blend calls are specific to [this implementation](../../temporal_denoiser/model/temporal_filter.py). The PNG's left half shows the denoised frame. The right half stores the OIDN, kernel and previous-output weights as RGB. Previews average 2 × 2 pixels before conversion to bytes. Statistics use full-resolution tensors.

## Findings

At 1 spp, the kernel branch accounts for 4.65% of the final Mirror Gallery blend and 2.37% of Lightwell. Its direct bypass contributes just 0.045 and 0.005 percentage points respectively. Before the previous-output blend the mean kernel weights are 13.67% and 10.67%. Local exceptions matter. The 2 × 2 area starting at (316, 100) on Mirror Gallery frame 32 gets approximately 61% kernel weight on a clipped highlight. A large weight there does not establish a visible benefit.

Removing both kernel pathways increases 1-spp Mirror Gallery image error by 1.0%. Lightwell image error is essentially unchanged, and its quiet-region error improves slightly. At 4 spp only the color intervention was tested, with mixed results. Neither the direct blend nor the extra disagreement cue explains most of DaND's stability here. A retrained control without the kernel branch would be needed to test whether that branch is necessary. A timing comparison requires actually skipping its computation.

The larger effect comes from reusing the denoised image. Disabling that reuse increases 1-spp quiet error by 88% in Mirror Gallery and 58% in Lightwell, even though radiance still accumulates. Lightwell responds more accurately to moving light without reuse. This is the trade-off between stable areas and fast lighting response.

## Video diagnostic

After running both controls, run `python -m temporal_denoiser.scripts.kernel_comparison` to produce `results/videos/dand_diagnostics/kernel_control.mp4` on the server. The [video script](../../temporal_denoiser/scripts/kernel_comparison.py) checks per-frame image errors against both CSVs. The control forces the OIDN spatial weight to one and sets the OIDN-versus-kernel evidence to zero. This removes the kernel result's influence while still computing it. Each model starts cold, then carries its own state. The first ten seconds show the two full 1-spp sequences. The next ten replay fixed 2× crops. Teal means that enabling the kernel reduced mean absolute RGB error at the pixel. Orange means it increased error. The map saturates at a difference of six display units. It measures closeness to the reference, not flicker.
