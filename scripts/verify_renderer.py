"""Verify Mitsuba 3 Metal sequence renderer: analytical motion vectors, disocclusion, and render speed."""
from __future__ import annotations

import time
import mitsuba as mi
import numpy as np
import torch
import torch.nn.functional as F

from src.rendering.renderer import RigidAnimator, SequenceRenderer, ensure_mitsuba_variant
from src.rendering.scenarios import build_scenario


def build_mv_test_scene(width: int = 256, height: int = 256) -> mi.Scene:
    ensure_mitsuba_variant()
    scene_dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6},
        "sensor": {
            "type": "perspective",
            "fov": 50.0,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=[0.0, 2.0, -5.0], target=[0.0, 0.7, 0.0], up=[0.0, 1.0, 0.0]
            ),
            "sampler": {"type": "independent", "sample_count": 4},
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": height,
                "rfilter": {"type": "box"},
            },
        },
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().rotate([1, 0, 0], -90).scale(6.0),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {
                    "type": "checkerboard",
                    "color0": {"type": "rgb", "value": [0.75, 0.72, 0.68]},
                    "color1": {"type": "rgb", "value": [0.22, 0.25, 0.30]},
                    "to_uv": mi.ScalarTransform4f().scale(8.0),
                },
            },
        },
        "back_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 2.5, 3.5]).scale([6.0, 3.0, 1.0]),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {
                    "type": "checkerboard",
                    "color0": {"type": "rgb", "value": [0.8, 0.35, 0.25]},
                    "color1": {"type": "rgb", "value": [0.25, 0.45, 0.75]},
                    "to_uv": mi.ScalarTransform4f().scale(5.0),
                },
            },
        },
        "moving_cube": {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([-0.8, 0.6, 0.0]).scale(0.5),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {
                    "type": "checkerboard",
                    "color0": {"type": "rgb", "value": [0.9, 0.85, 0.2]},
                    "color1": {"type": "rgb", "value": [0.15, 0.65, 0.35]},
                    "to_uv": mi.ScalarTransform4f().scale(3.0),
                },
            },
        },
        "moving_sphere": {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f().translate([1.0, 0.6, -0.5]).scale(0.55),
            "bsdf": {
                "type": "roughplastic",
                "alpha": 0.12,
                "diffuse_reflectance": {"type": "rgb", "value": [0.2, 0.55, 0.85]},
            },
        },
        "light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 4.5, -1.0]).rotate([1, 0, 0], 90).scale(1.5),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [12.0, 11.5, 10.5]}},
        },
    }
    return mi.load_dict(scene_dict)


def warp_prev_to_curr(prev_img: np.ndarray, mv_xy: np.ndarray) -> np.ndarray:
    """Warp prev_img [H, W, C] using backward pixel-space motion vectors [H, W, 2] (dx, dy)."""
    H, W = mv_xy.shape[:2]
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32) + 0.5,
        np.arange(W, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    x_prev = xx + mv_xy[..., 0]
    y_prev = yy + mv_xy[..., 1]
    gx = 2.0 * (x_prev / W) - 1.0
    gy = 2.0 * (y_prev / H) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy], axis=-1))[None, ...]  # [1, H, W, 2]
    src = torch.from_numpy(prev_img.astype(np.float32)).permute(2, 0, 1)[None, ...]
    warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return warped[0].permute(1, 2, 0).numpy()


def main():
    variant = ensure_mitsuba_variant()
    print(f"Mitsuba variant: {variant}")

    # A rough metal can return a large view-dependent reflectance estimate despite
    # having no diffuse lobe. The mirror gradient must never enter the diffuse guide.
    mirror_scene, update, rough, _ = build_scenario("04_glossy_specular_reflections", 96, 96, 2)
    test_renderer = SequenceRenderer(mirror_scene, 96, 96, rough)
    update(mirror_scene, test_renderer.params, 0)
    test_renderer.params.update()
    gb = test_renderer._extract_gbuffers({})
    sphere = gb["instance_id"] == test_renderer.name_to_compact["glossy_sphere_0"]
    assert sphere.any() and not gb["albedo"][sphere].any()
    assert not gb["has_diffuse_reflection"][sphere].any()
    assert gb["albedo"][gb["has_diffuse_reflection"]].max() > 0.1

    # 1. Verify analytical motion vectors + disocclusion on 5-frame camera+object motion test
    W, H = 256, 256
    scene = build_mv_test_scene(W, H)
    renderer = SequenceRenderer(scene, W, H)
    anim = RigidAnimator(renderer.params)

    def update_fn(sc, params, t: int):
        cam_x = -0.8 + 0.4 * t
        cam_z = -5.0 + 0.25 * t
        anim.set_camera(
            origin=[cam_x, 2.0, cam_z], target=[0.1 * t, 0.7, 0.0], up=[0.0, 1.0, 0.0]
        )
        cube_delta = (
            mi.ScalarTransform4f()
            .translate([0.35 * t, 0.0, 0.1 * t])
            .rotate([0, 1, 0], 12.0 * t)
        )
        sphere_delta = mi.ScalarTransform4f().translate([-0.25 * t, 0.1 * t, 0.0])

        return {
            "moving_cube": anim.apply_delta("moving_cube", cube_delta),
            "moving_sphere": anim.apply_delta("moving_sphere", sphere_delta),
        }

    seq = renderer.render_sequence(num_frames=5, reference_spp=32, update_fn=update_fn, verbose=False)
    albedo = seq["albedo"].astype(np.float32)
    depth = seq["depth"].astype(np.float32)
    mv = seq["motion_vectors"]
    disocc = seq["disocclusion"]

    albedo_maes = []
    depth_rel_maes = []
    for t in range(1, 5):
        warped_alb = warp_prev_to_curr(albedo[t - 1], mv[t])
        warped_dep = warp_prev_to_curr(depth[t - 1, ..., None], mv[t])[..., 0]
        valid = ~disocc[t]
        mae_alb = float(np.mean(np.abs(warped_alb[valid] - albedo[t][valid])))
        rel_dep = float(np.mean(np.abs(warped_dep[valid] - depth[t][valid]) / np.maximum(depth[t][valid], 1e-3)))
        disocc_pct = 100.0 * float(np.mean(disocc[t]))
        albedo_maes.append(mae_alb)
        depth_rel_maes.append(rel_dep)
        print(
            f"  Frame {t}: non-disocc={100-disocc_pct:.1f}% | "
            f"warped albedo MAE={mae_alb:.5f} | warped depth relMAE={rel_dep:.5f}"
        )

    max_mae = max(albedo_maes)
    assert max_mae < 0.02, f"Motion vector verification FAILED: max albedo MAE={max_mae:.5f} >= 0.02"
    print(f"PASS: Motion vector verification succeeded (max MAE = {max_mae:.5f} < 0.02)")

    # 2. Benchmark 512x512 Metal render timing for 1 frame (4 spp + 4 spp + 256 spp ref)
    W_b, H_b = 512, 512
    scene_b = build_mv_test_scene(W_b, H_b)
    rend_b = SequenceRenderer(scene_b, W_b, H_b)
    # Warm up JIT
    _ = rend_b.render_sequence(num_frames=1, reference_spp=64, verbose=False)

    t0 = time.perf_counter()
    _ = rend_b.render_sequence(num_frames=2, reference_spp=256, verbose=False)
    t_256 = (time.perf_counter() - t0) / 2.0

    t0 = time.perf_counter()
    _ = rend_b.render_sequence(num_frames=2, reference_spp=512, verbose=False)
    t_512 = (time.perf_counter() - t0) / 2.0

    print(f"Benchmark @ 512x512 (8 noisy + ref + G-buffers):")
    print(f"  ref=256 spp: {t_256:.2f} s/frame -> 8x32 frames ≈ {t_256 * 256 / 60:.1f} min")
    print(f"  ref=512 spp: {t_512:.2f} s/frame -> 8x32 frames ≈ {t_512 * 256 / 60:.1f} min")


if __name__ == "__main__":
    main()
