# License scope and third-party notices

## Original work

Effective 12 December 2026, Daniel Švehla makes the original work in this project available under the [MIT License](LICENSE), including earlier revisions. This grant covers the rights the author holds in the software, training and rendering scripts, documentation, original diagrams, dataset definitions, model architectures, trained parameters, checkpoints and exports. For purposes of the MIT grant, the Software includes these original model artifacts in any format, including PT, CKPT and ONNX.

You may use, modify, distribute and sell the covered work, including DaND, DaND-fast and Rill, and integrate it into commercial or closed-source products. Include the MIT copyright and permission notice in copies or substantial portions. Earlier grants and third-party rights remain in effect. The date above records when this grant was made, including for files in earlier commits.

This inventory covers the project across revisions. Each entry applies where the corresponding material is present. Independently licensed materials retain their own terms. The grant does not cover third-party datasets, SDKs, models, scene assets, trademarks or rights in those materials depicted in the renders.

## Redistributing models

- **Original Stage 4 work.** Retain the MIT notice for the Stage 4 denoiser contributors in `temporal_denoiser/model/LICENSE` wherever their work is included.
- **DaND and DaND-fast.** The spatial prior adapts [Intel Open Image Denoise](https://github.com/RenderKit/oidn/blob/master/training/model.py), Copyright 2018 Intel Corporation, and uses [Intel's pretrained HDR weights](https://github.com/RenderKit/oidn-weights/tree/28883d1769d5930e13cf7f1676dd852bd81ed9e7). Intel's work is licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Changes include the PyTorch adaptation, per-frame exposure, temporal integration, fine-tuning and reduced-resolution variants. For hybrid distributions, including standalone checkpoints and exports, ship the applicable MIT notices and the Apache license text in `temporal_denoiser/model/licenses/OIDN-Apache-2.0.txt`. Preserve the applicable upstream notices and identify subsequent changes.
- **Rill.** The project's original network code and weights are covered by the root MIT grant. The proprietary comparison models are separate from the released Rill models.

## Evaluation tools and dependencies

Dependencies have their own licenses. Check the actual packages and binaries included in any redistribution.

- [FovVideoVDP](https://github.com/gfxdisp/FovVideoVDP/blob/main/LICENSE) (`pyfvvdp` 1.2.2) is licensed under CC BY-NC 4.0. It is an evaluation dependency. Commercial users should omit it or obtain separate permission for commercial use. The denoising networks do not require it for inference.
- NPPD and NoiseBase source distributions used for comparison include Apache-2.0 licenses. Obtain baseline checkpoints separately under their applicable terms.
- [DLSS](https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt), [NRD](https://github.com/NVIDIA-RTX/NRD/blob/master/LICENSE.txt), [OptiX](https://github.com/NVIDIA/optix-dev/blob/main/LICENSE.txt), TensorRT, the GPU driver and vendor sampling assets remain subject to the applicable supplier agreements. No rights in NVIDIA SDKs or model weights are granted here.

## Scene credits and limits on reuse

The following inventory also describes historical inputs to existing weights and earlier measurements. The [active dataset](docs/05_asset_cleanup.md) excludes Coffee Maker, Stanford Bunny, Armadillo, Max Planck and Nefertiti. Original procedural geometry replaces Dragon, Straight Hair and the Infinite scan in current test captures.

The project uses separately obtained assets. The raw assets are external. Comparison videos, screenshots and measurements may incorporate or depict third-party material. Check the relevant permissions before reusing them. The MIT grant alone cannot establish commercial clearance for training data or every downstream use of a trained model.

| Source | Use and terms |
|---|---|
| [Benedikt Bitterli's rendering resources](https://benedikt-bitterli.me/resources/) | The Mitsuba packages for Veach, Ajar and Volumetric Caustic by Benedikt Bitterli, and Pontiac GTO 67 and 4060.b Spaceship by thecali, identify these scenes as [CC0](https://creativecommons.org/publicdomain/zero/1.0/). |
| [Coffee Maker by cekuhnen and Dragon by Delatronic](https://benedikt-bitterli.me/resources/) | The supplied scene packages specify [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The project adapted scene setup, materials, lighting and camera motion for path-traced sequences. Dragon appeared in the earlier subsurface-scattering test. Check any underlying scan permissions separately. |
| [Straight Hair by Cem Yuksel](https://www.cemyuksel.com/research/hairmodels/) | The hair model is offered for personal and research projects. The earlier moving-hair test used animated strands derived from this asset. Include the source link with published results, including images, videos and numerical results. Seek permission for additional uses. |
| [Infinite, 3D Head Scan by Lee Perry-Smith](https://github.com/mrdoob/three.js/blob/dev/examples/models/gltf/LeePerrySmith/LeePerrySmith_License.txt) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The earlier face test used a converted mesh, textures, a subsurface material and animated illumination. |
| [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/) | Stanford Bunny and Armadillo were used in training. The repository restricts commercial uses of its models and images. Confirm the scope of any planned commercial use with the rights holder. |
| [Common 3D Test Models](https://github.com/alecjacobson/common-3d-test-models) | Source collection for the training meshes, including [Spot by Keenan Crane](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/#spot), Max Planck and [Nefertiti](https://www.thingiverse.com/thing:3974391). The collection identifies upstream sources. Commercial clearance for the specific Max Planck and Nefertiti meshes has not been verified. |
| [Poly Haven](https://polyhaven.com/license) | Six HDR environments under CC0. |
