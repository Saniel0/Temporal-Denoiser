"""Check the actual camera and path draws of the Mitsuba samplers used in the STBN experiment."""
from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image

from scripts.render_stbn_tests import SDK
from src.rendering.renderer import camera_with_sampler
from src.rendering.scenarios import build_scenario


def read_source_masks():
    """Read the published PNGs independently of the sampler's packed atlas."""
    masks = np.empty((64, 128, 128, 3), dtype=np.uint8)
    with ZipFile(SDK / "STBN.zip") as bundle:
        for t in range(64):
            scalar = f"STBN/stbn_scalar_2Dx1Dx1D_128x128x64x1_{t}.png"
            pair = f"STBN/stbn_vec2_2Dx1D_128x128x64_{t}.png"
            masks[t, :, :, 0] = np.asarray(Image.open(BytesIO(bundle.read(scalar))))
            masks[t, :, :, 1:] = np.asarray(Image.open(BytesIO(bundle.read(pair))))[:, :, :2]
    return masks


def mask_draw(masks, pixels, frame, path, dimension, channel):
    key = (4 * dimension + path) ^ ((frame // 64) * 0x9e3779b9)
    key = ((key ^ (key >> 16)) * 0x7feb352d) & 0xffffffff
    key = ((key ^ (key >> 15)) * 0x846ca68b) & 0xffffffff
    key ^= key >> 16
    y, x = pixels
    x = (x + key) % 128
    y = (y + (key >> 7)) % 128
    z = (frame + (key >> 14)) % 64
    hi = masks[z, y, x, channel].astype(np.float32)
    lo = masks[(z + 37) % 64, (y + 47) % 128, (x + 71) % 128, channel]
    return mi.Float(((256 * hi + lo + 0.5) / 65536).ravel())


def main():
    mi.set_variant("cuda_ad_rgb")
    mi.file_resolver().prepend(str(SDK.resolve()))
    masks = read_source_masks()
    width = 512
    pixels = np.indices((width, width))
    index = dr.arange(mi.UInt32, width * width)
    film_xy = mi.Point2f(mi.Float(index % width), mi.Float(index // width))

    class SampleProbe(mi.SamplingIntegrator):
        def sample(self, scene, sampler, ray, medium=None, active=True):
            direction_error = dr.max(dr.abs(ray.d - self.expected_direction))
            scalar_error = dr.abs(sampler.next_1d(active) - self.expected_scalar)

            def draw_pair(i, state, total):
                pair = state.next_2d()
                return i + 1, state, total + pair.x + 0.5 * pair.y

            _, _, loop_sum = dr.while_loop(
                state=(mi.UInt32(0), sampler, mi.Float(0)),
                cond=lambda i, state, total: i < self.loop_lengths,
                body=draw_pair, mode="symbolic",
            )
            errors = mi.Color3f(direction_error, scalar_error, dr.abs(loop_sum - self.expected_loop))
            return errors, mi.Bool(True), []

    mi.register_integrator("stbn_sample_probe", lambda props: SampleProbe(props))
    probe = mi.load_dict({"type": "stbn_sample_probe"})
    probe.loop_lengths = mi.UInt32((2 + (pixels[0] + pixels[1]) % 3).astype(np.uint32).ravel())
    scene, update, _, _ = build_scenario("14_chromatic_lightwell", width, width, 120)
    scene_params = mi.traverse(scene)
    original = scene.sensors()[0]
    assert original.sampler().class_name() == "IndependentSampler"
    stbn = camera_with_sampler(original, {
        "type": "stbn", "sample_count": 1, "width": width, "atlas": str((SDK / "atlas.bin").resolve())
    })
    stbn_params = mi.traverse(stbn)
    worst = {kind: np.zeros(3) for kind in ("independent", "stbn")}
    for frame in (0, 1, 63, 64, 119):
        update(scene, scene_params, frame)
        scene_params.update()
        stbn_params["to_world"] = mi.ScalarTransform4f(
            np.asarray(original.world_transform().matrix).reshape(4, 4)
        )
        stbn_params.update()
        for path in range(4):
            for kind, sensor in (("independent", original), ("stbn", stbn)):
                if kind == "independent":
                    seed = 16042 + 1000 * frame + path
                    state, stream = mi.sample_tea_32(mi.UInt32(seed), index)
                    pcg = mi.PCG32()
                    pcg.seed(mi.UInt64(state), mi.UInt64(stream))
                    camera_offset = mi.Point2f(pcg.next_float32(), pcg.next_float32())
                    probe.expected_scalar = pcg.next_float32()
                    pairs = [mi.Point2f(pcg.next_float32(), pcg.next_float32()) for _ in range(4)]
                else:
                    seed = 4 * frame + path

                    def pair(d):
                        u = mask_draw(masks, pixels, frame, path, d, 1)
                        v = mask_draw(masks, pixels, frame, path, d, 2)
                        return mi.Point2f(u, v)

                    camera_offset = pair(0)
                    probe.expected_scalar = mask_draw(masks, pixels, frame, path, 1, 0)
                    pairs = [pair(d) for d in range(2, 6)]

                uv = (film_xy + camera_offset) / width
                expected, _ = sensor.sample_ray_differential(0, 0, uv, mi.Point2f(0.5))
                probe.expected_direction = expected.d
                total = mi.Float(0)
                for i, p in enumerate(pairs):
                    total = dr.select(i < probe.loop_lengths, total + p.x + 0.5 * p.y, total)
                probe.expected_loop = total
                errors = np.asarray(probe.render(scene, sensor, seed=seed, spp=1)).max(axis=(0, 1))
                np.testing.assert_allclose(errors, 0, rtol=0, atol=2e-6,
                                           err_msg=f"{kind}, frame {frame}, path {path}")
                worst[kind] = np.maximum(worst[kind], errors)
    for kind, errors in worst.items():
        print(f"{kind}: max camera direction, post-camera scalar and path-loop errors = {errors}")


if __name__ == "__main__":
    main()
