"""Monte Carlo stress-test scenarios for temporal denoiser benchmarking."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import mitsuba as mi
import numpy as np

from .renderer import RigidAnimator, ensure_mitsuba_variant


def _make_sensor(width: int, height: int, fov: float, origin, target, up=(0.0, 1.0, 0.0)):
    return {
        "type": "perspective",
        "fov": float(fov),
        "to_world": mi.ScalarTransform4f().look_at(
            origin=list(origin), target=list(target), up=list(up)
        ),
        "sampler": {"type": "independent", "sample_count": 4},
        "film": {
            "type": "hdrfilm",
            "width": int(width),
            "height": int(height),
            "rfilter": {"type": "box"},
        },
    }


def _box_room_dict(
    width: int,
    height: int,
    fov: float = 52.0,
    cam_origin=(0.0, 2.0, -4.6),
    cam_target=(0.0, 1.4, 0.5),
    max_depth: int = 8,
    floor_bsdf: dict | None = None,
    back_bsdf: dict | None = None,
    left_color=(0.76, 0.24, 0.16),
    right_color=(0.16, 0.52, 0.62),
    ceil_color=(0.78, 0.77, 0.74),
) -> dict:
    """Build an enclosed 6x4x6 room dictionary centered around x=0, y in [0,4], z in [-5.5, 3.0]."""
    floor_bsdf = floor_bsdf or {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.68, 0.66, 0.62]}}
    back_bsdf = back_bsdf or {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.72, 0.70, 0.66]}}
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": int(max_depth)},
        "sensor": _make_sensor(width, height, fov, cam_origin, cam_target),
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, -1.0]).rotate([1, 0, 0], -90).scale([4.5, 5.0, 1.0]),
            "bsdf": floor_bsdf,
        },
        "ceiling": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 4.0, -1.0]).rotate([1, 0, 0], 90).scale([4.5, 5.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(ceil_color)}},
        },
        "back_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 2.0, 3.2]).rotate([0, 1, 0], 180).scale([4.5, 2.2, 1.0]),
            "bsdf": back_bsdf,
        },
        "front_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 2.0, -5.8]).scale([4.5, 2.2, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.55, 0.55, 0.55]}},
        },
        "left_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-3.6, 2.0, -1.0]).rotate([0, 1, 0], 90).scale([5.0, 2.2, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(left_color)}},
        },
        "right_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([3.6, 2.0, -1.0]).rotate([0, 1, 0], -90).scale([5.0, 2.2, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(right_color)}},
        },
    }


def _scenario_01_indirect_gi(width: int, height: int, num_frames: int):
    """Enclosed room lit primarily via ceiling/wall indirect bounces + smooth camera pan."""
    sc = _box_room_dict(
        width,
        height,
        fov=54.0,
        cam_origin=(-0.9, 1.7, -4.5),
        cam_target=(0.0, 1.35, 1.0),
        max_depth=10,
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.66, 0.62, 0.56]},
                "color1": {"type": "rgb", "value": [0.46, 0.43, 0.39]},
                "to_uv": mi.ScalarTransform4f().scale(6.0),
            },
        },
    )
    # Upward-facing recessed light + baffle plate so light bounces off ceiling/walls (heavy GI)
    sc["baffle"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.05, 0.4]).scale([1.4, 0.06, 1.2]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.65, 0.63, 0.60]}},
    }
    sc["indirect_emitter"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.16, 0.4]).rotate([1, 0, 0], -90).scale([0.9, 0.8, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [42.0, 38.0, 32.0]}},
    }
    # Side slit emitter for subtle warm key bounce
    sc["side_emitter"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-3.55, 2.2, 1.6]).rotate([0, 1, 0], 90).scale([0.5, 0.9, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [8.0, 7.0, 5.5]}},
    }
    sc["tall_box"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-1.1, 1.0, 1.2]).rotate([0, 1, 0], 22).scale([0.55, 1.0, 0.55]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.76, 0.72, 0.65]}},
    }
    sc["short_box"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([0.9, 0.55, 0.6]).rotate([0, 1, 0], -18).scale([0.6, 0.55, 0.6]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.72, 0.68, 0.60]}},
    }
    sc["matte_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([0.9, 1.5, 0.6]).scale(0.42),
        "bsdf": {"type": "roughplastic", "alpha": 0.25, "diffuse_reflectance": {"type": "rgb", "value": [0.78, 0.74, 0.68]}},
    }
    sc["arch_pillar"] = {
        "type": "cylinder",
        "p0": [-0.1, 0.0, 2.1],
        "p1": [-0.1, 3.0, 2.1],
        "radius": 0.35,
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.68, 0.65, 0.60]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        ox = -1.6 + 3.25 * u
        oy = 2.25 - 0.15 * u - 0.82 * np.sin(np.pi * u)
        oz = -4.7 + 0.30 * u + 1.05 * np.sin(np.pi * u)
        anim.set_camera(
            origin=[ox, oy, oz],
            target=[-0.35 + 0.70 * u, 1.25 + 0.20 * u, 1.1 - 0.30 * u],
        )
        return {}

    return scene, update_fn, {"matte_sphere": 0.25}, {
        "description": "Indirect GI enclosed room with baffled upward emitter and slow camera pan",
        "challenge": "Multi-bounce indirect GI blotchiness & temporal boiling",
    }


def _scenario_02_fast_disocclusion(width: int, height: int, num_frames: int):
    """Foreground occluder pillars with rapid lateral camera strafe causing continuous disocclusions."""
    sc = _box_room_dict(
        width,
        height,
        fov=56.0,
        cam_origin=(-2.0, 1.7, -4.3),
        cam_target=(0.0, 1.4, 1.2),
        max_depth=8,
        back_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.82, 0.78, 0.72]},
                "color1": {"type": "rgb", "value": [0.22, 0.34, 0.48]},
                "to_uv": mi.ScalarTransform4f().scale(10.0),
            },
        },
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.62, 0.60, 0.58]},
                "color1": {"type": "rgb", "value": [0.28, 0.28, 0.30]},
                "to_uv": mi.ScalarTransform4f().scale(8.0),
            },
        },
    )
    sc["ceil_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.92, -0.5]).rotate([1, 0, 0], 90).scale([2.2, 2.2, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [14.0, 13.5, 12.8]}},
    }
    for idx, (px, pz, col) in enumerate([(-1.15, -1.6, [0.75, 0.25, 0.22]), (0.05, -0.9, [0.22, 0.65, 0.42]), (1.15, -1.5, [0.26, 0.42, 0.78])]):
        sc[f"pillar_{idx}"] = {
            "type": "cylinder",
            "p0": [px, 0.0, pz],
            "p1": [px, 4.0, pz],
            "radius": 0.32,
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": col}},
        }
    sc["bg_cube1"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-1.3, 0.8, 1.9]).rotate([0, 1, 0], 30).scale([0.55, 0.8, 0.55]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.85, 0.68, 0.22]}},
    }
    sc["bg_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([0.9, 0.75, 1.6]).scale(0.65),
        "bsdf": {"type": "roughplastic", "alpha": 0.15, "diffuse_reflectance": {"type": "rgb", "value": [0.85, 0.3, 0.5]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[-2.55 + 5.10 * u, 1.35 + 0.80 * u + 0.15 * np.sin(np.pi * u), -4.6 + 1.05 * u],
            target=[-0.60 + 1.20 * u, 1.35, 1.2],
        )
        return {}

    return scene, update_fn, {"bg_sphere": 0.15}, {
        "description": "Foreground pillars with rapid lateral camera strafe",
        "challenge": "Heavy disocclusion rejection, ghosting trails, and 1-frame fallback",
    }


def _scenario_03_moving_light_shadows(width: int, height: int, num_frames: int):
    """Static camera & geometry with small sweeping area light -> MV=0 moving shadows."""
    sc = _box_room_dict(
        width,
        height,
        fov=50.0,
        cam_origin=(0.0, 2.35, -4.7),
        cam_target=(0.0, 1.0, 0.4),
        max_depth=8,
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.76, 0.73, 0.68]},
                "color1": {"type": "rgb", "value": [0.34, 0.36, 0.40]},
                "to_uv": mi.ScalarTransform4f().scale(9.0),
            },
        },
    )
    # Soft dim ambient fill so shadows aren't pitch black, plus bright moving small area light
    sc["fill_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.92, -3.5]).rotate([1, 0, 0], 90).scale([1.8, 1.2, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [1.8, 1.9, 2.2]}},
    }
    sc["moving_light"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([-2.3, 3.0, -0.8]).scale(0.28),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [68.0, 62.0, 50.0]}},
    }
    sc["blocker_tall"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-0.75, 0.95, 0.1]).rotate([0, 1, 0], 25).scale([0.32, 0.95, 0.32]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.75, 0.35, 0.25]}},
    }
    sc["blocker_cyl"] = {
        "type": "cylinder",
        "p0": [0.7, 0.0, -0.3],
        "p1": [0.7, 1.9, -0.3],
        "radius": 0.28,
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.25, 0.55, 0.72]}},
    }
    sc["blocker_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([0.0, 0.5, 1.1]).scale(0.5),
        "bsdf": {"type": "roughplastic", "alpha": 0.12, "diffuse_reflectance": {"type": "rgb", "value": [0.85, 0.78, 0.35]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("moving_light")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        lx = 4.6 * u  # monotonic sweep from -2.3 to +2.3 relative to initial -2.3
        ly = -0.55 * u
        lz = -0.6 * u + 1.1 * np.sin(np.pi * u)
        delta = mi.ScalarTransform4f().translate([lx, ly, lz])
        mat = anim.apply_delta("moving_light", delta)
        return {"moving_light": mat}

    return scene, update_fn, {"blocker_sphere": 0.12, "moving_sphere": 0.12}, {
        "description": "Static camera & geometry with sweeping area light casting moving shadows",
        "challenge": "Zero-MV temporal shadow ghosting/lag (SVGF) vs flicker (A-SVGF)",
    }


def _scenario_04_glossy_reflections(width: int, height: int, num_frames: int):
    """Mirror/glossy floor and roughness-sweep spheres with moving camera and moving emitters."""
    sc = _box_room_dict(
        width,
        height,
        fov=52.0,
        cam_origin=(-0.9, 1.55, -4.3),
        cam_target=(0.0, 0.85, 0.5),
        max_depth=10,
        floor_bsdf={
            "type": "roughconductor",
            "distribution": "ggx",
            "alpha": 0.04,
            "specular_reflectance": {"type": "rgb", "value": [0.85, 0.86, 0.88]},
        },
        back_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.75, 0.72, 0.68]},
                "color1": {"type": "rgb", "value": [0.18, 0.22, 0.28]},
                "to_uv": mi.ScalarTransform4f().scale(6.0),
            },
        },
    )
    sc["ceil_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.9, 0.0]).rotate([1, 0, 0], 90).scale([1.4, 1.4, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [12.0, 12.0, 12.0]}},
    }
    # Moving bright colorful emitter panels reflected in the glossy floor & spheres
    sc["neon_panel_1"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-2.0, 1.8, 1.5]).scale([0.45, 0.9, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [28.0, 6.0, 4.0]}},
    }
    sc["neon_panel_2"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([2.0, 1.8, 1.0]).scale([0.45, 0.9, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.0, 16.0, 30.0]}},
    }
    alphas = [0.02, 0.08, 0.18, 0.40]
    rough_ov = {"floor": 0.04}
    for i, alpha in enumerate(alphas):
        x = -1.65 + i * 1.1
        name = f"glossy_sphere_{i}"
        sc[name] = {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f().translate([x, 0.58, 0.3]).scale(0.52),
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "alpha": alpha,
                "specular_reflectance": {"type": "rgb", "value": [0.92, 0.88, 0.82]},
            },
        }
        rough_ov[name] = alpha

    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("neon_panel_1")
    anim.register_shape("neon_panel_2")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[
                -1.55 + 3.10 * u,
                2.05 - 0.30 * u - 0.95 * np.sin(np.pi * u),
                -4.6 + 0.20 * u + 0.70 * np.sin(np.pi * u),
            ],
            target=[0.0, 0.85, 0.5],
        )
        m1 = anim.apply_delta("neon_panel_1", mi.ScalarTransform4f().translate([2.8 * u, 0.55 * u, 0.0]))
        m2 = anim.apply_delta("neon_panel_2", mi.ScalarTransform4f().translate([-2.8 * u, -0.45 * u, 0.0]))
        return {"neon_panel_1": m1, "neon_panel_2": m2}

    return scene, update_fn, rough_ov, {
        "description": "Glossy metal floor + roughness-sweep spheres + moving camera & emitters",
        "challenge": "Specular reflection parallax mismatch (surface MV != reflection motion)",
    }


def _scenario_05_moving_objects_contact(width: int, height: int, num_frames: int):
    """Translating & rotating textured objects casting moving contact shadows onto static floor."""
    sc = _box_room_dict(
        width,
        height,
        fov=50.0,
        cam_origin=(0.0, 2.2, -4.6),
        cam_target=(0.0, 0.9, 0.3),
        max_depth=8,
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.74, 0.72, 0.68]},
                "color1": {"type": "rgb", "value": [0.38, 0.40, 0.44]},
                "to_uv": mi.ScalarTransform4f().scale(10.0),
            },
        },
    )
    sc["key_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-1.5, 3.85, -1.2]).rotate([1, 0, 0], 78).scale([1.1, 1.1, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [24.0, 22.0, 19.0]}},
    }
    sc["fill_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([2.0, 3.85, -2.0]).rotate([1, 0, 0], 85).scale([1.4, 1.4, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.0, 5.5, 6.5]}},
    }
    sc["obj_cube"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-1.5, 0.55, -0.2]).scale(0.52),
        "bsdf": {
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.90, 0.78, 0.22]},
                "color1": {"type": "rgb", "value": [0.16, 0.52, 0.32]},
                "to_uv": mi.ScalarTransform4f().scale(3.0),
            },
        },
    }
    sc["obj_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([1.4, 0.55, 0.4]).scale(0.52),
        "bsdf": {"type": "roughplastic", "alpha": 0.10, "diffuse_reflectance": {"type": "rgb", "value": [0.85, 0.25, 0.22]}},
    }
    sc["obj_tall"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([0.0, 0.9, 1.3]).scale([0.38, 0.9, 0.38]),
        "bsdf": {"type": "roughconductor", "alpha": 0.20, "specular_reflectance": {"type": "rgb", "value": [0.88, 0.85, 0.78]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    for nm in ("obj_cube", "obj_sphere", "obj_tall"):
        anim.register_shape(nm)

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[-0.85 + 1.80 * u, 2.55 - 0.90 * u, -4.8 + 0.90 * u],
            target=[0.0, 0.85, 0.3],
        )
        m_cube = anim.apply_delta(
            "obj_cube",
            mi.ScalarTransform4f().translate([2.8 * u, 0.0, 0.9 * np.sin(np.pi * u) - 0.35 * u]),
        )
        m_sphere = anim.apply_delta(
            "obj_sphere",
            mi.ScalarTransform4f().translate([-2.7 * u, abs(0.75 * (1.0 - 0.4 * u) * np.sin(2.2 * np.pi * u)), -0.65 * u]),
        )
        m_tall = anim.apply_delta(
            "obj_tall",
            mi.ScalarTransform4f().translate([1.0 * u - 0.45 * np.sin(np.pi * u), 0.0, -0.85 * u]),
        )
        return {"obj_cube": m_cube, "obj_sphere": m_sphere, "obj_tall": m_tall}

    return scene, update_fn, {"obj_sphere": 0.10, "obj_tall": 0.20}, {
        "description": "Multiple moving rigid objects with moving contact shadows on static floor",
        "challenge": "Object MV accuracy, sharp moving silhouettes, and contact shadow lag",
    }


def _scenario_06_high_freq_thin_geo(width: int, height: int, num_frames: int):
    """High-frequency checkerboard/stripe textures + thin geometric slats under slow camera pan."""
    sc = _box_room_dict(
        width,
        height,
        fov=50.0,
        cam_origin=(-0.6, 1.85, -4.5),
        cam_target=(0.0, 1.35, 1.0),
        max_depth=8,
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.82, 0.80, 0.76]},
                "color1": {"type": "rgb", "value": [0.18, 0.20, 0.24]},
                "to_uv": mi.ScalarTransform4f().scale(22.0),
            },
        },
        back_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.78, 0.72, 0.64]},
                "color1": {"type": "rgb", "value": [0.28, 0.24, 0.22]},
                "to_uv": mi.ScalarTransform4f().scale([28.0, 4.0, 1.0]),
            },
        },
    )
    sc["key_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([1.4, 3.8, -0.8]).rotate([1, 0, 0], 82).scale([0.85, 0.85, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [32.0, 30.0, 27.0]}},
    }
    # Array of thin vertical slats + thin horizontal crossbars (2.5-3.5 cm thick!)
    for i in range(9):
        x = -1.6 + i * 0.4
        sc[f"slat_v_{i}"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([x, 1.5, 0.4]).scale([0.025, 1.5, 0.06]),
            "bsdf": {"type": "roughconductor", "alpha": 0.18, "specular_reflectance": {"type": "rgb", "value": [0.86, 0.82, 0.74]}},
        }
    for j in range(4):
        y = 0.5 + j * 0.65
        sc[f"slat_h_{j}"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0.0, y, 0.42]).scale([1.75, 0.022, 0.04]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.72, 0.34, 0.24]}},
        }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[-1.15 + 2.30 * u, 2.35 - 1.00 * u, -4.8 + 1.40 * u],
            target=[0.0, 1.35, 0.8],
        )
        return {}

    return scene, update_fn, {}, {
        "description": "High-frequency checkerboard/stripe textures + thin slatted lattice geometry",
        "challenge": "Albedo demodulation, over-blurring of thin bars, sub-pixel shimmer",
    }


def _scenario_07_glass_caustics_fireflies(width: int, height: int, num_frames: int):
    """Dielectric glass spheres/cylinder + intense small area light -> caustics & HDR fireflies."""
    sc = _box_room_dict(
        width,
        height,
        fov=46.0,
        cam_origin=(-0.7, 1.7, -3.9),
        cam_target=(0.0, 0.75, 0.4),
        max_depth=12,
        floor_bsdf={
            "type": "roughplastic",
            "alpha": 0.16,
            "diffuse_reflectance": {"type": "rgb", "value": [0.58, 0.56, 0.52]},
        },
        left_color=(0.52, 0.24, 0.22),
        right_color=(0.22, 0.38, 0.52),
    )
    # Small intense caustic-generating light + soft ambient fill
    sc["caustic_light"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([1.4, 2.9, 0.5]).scale(0.18),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [190.0, 175.0, 150.0]}},
    }
    sc["soft_fill"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-1.8, 3.85, -2.0]).rotate([1, 0, 0], 90).scale([1.4, 1.4, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [3.5, 3.8, 4.2]}},
    }
    sc["glass_big"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([-0.55, 0.72, 0.3]).scale(0.70),
        "bsdf": {"type": "dielectric", "int_ior": 1.52, "ext_ior": 1.0},
    }
    sc["glass_small"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([0.85, 0.52, -0.35]).scale(0.50),
        "bsdf": {"type": "dielectric", "int_ior": 1.52, "ext_ior": 1.0},
    }
    sc["gold_cyl"] = {
        "type": "cylinder",
        "p0": [0.25, 0.0, 1.2],
        "p1": [0.25, 1.6, 1.2],
        "radius": 0.34,
        "bsdf": {
            "type": "roughconductor",
            "distribution": "ggx",
            "alpha": 0.08,
            "specular_reflectance": {"type": "rgb", "value": [0.95, 0.76, 0.42]},
        },
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        th = -0.58 + 1.16 * u
        rad = 4.30 - 0.95 * u
        cy = 2.15 - 0.80 * u
        anim.set_camera(
            origin=[rad * np.sin(th), cy, 0.4 - rad * np.cos(th)],
            target=[0.0, 0.75, 0.4],
        )
        return {}

    return scene, update_fn, {"floor": 0.16, "glass_big": 0.0, "glass_small": 0.0, "gold_cyl": 0.08}, {
        "description": "Dielectric glass spheres + gold cylinder + intense small emitter",
        "challenge": "Heavy-tailed HDR fireflies, refractive caustics, energy-preserving filtering",
    }


def _scenario_08_complex_real_scene(width: int, height: int, num_frames: int):
    """Official Mitsuba 3 Gallery 'veach-ajar' scene with smooth interior walkthrough."""
    scene_dir = Path("assets/scenes/veach-ajar/veach-ajar")
    orig_xml = scene_dir / "scene.xml"
    box_xml = scene_dir / "scene_box.xml"
    if not box_xml.exists():
        text = orig_xml.read_text()
        text = text.replace('<rfilter type="tent" />', '<rfilter type="box" />')
        box_xml.write_text(text)

    scene = mi.load_file(str(box_xml), resx=width, resy=height, spp=4, max_depth=10)
    anim = RigidAnimator(mi.traverse(scene))
    c2w0 = np.array(scene.sensors()[0].world_transform().matrix, dtype=np.float64).reshape(4, 4)
    origin0 = c2w0[:3, 3]
    left0 = c2w0[:3, 0]
    fwd0 = c2w0[:3, 2]
    target0 = origin0 + 3.2 * fwd0

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        # Continuous non-repeating inward walkthrough strictly along verified collision-free doorway path
        origin = origin0 + 0.82 * u * fwd0 + (-0.35 + 0.72 * u) * left0
        target = target0 + (-0.22 + 0.48 * u) * left0
        anim.set_camera(origin=origin, target=target)
        return {}

    return scene, update_fn, {}, {
        "description": "Real-world Mitsuba 3 Gallery scene (veach-ajar) with animated walkthrough",
        "challenge": "Combined indirect GI, glossy checkerboard floor, glass pot, and wood textures",
    }


def _scenario_09_subsurface_scattering(width: int, height: int, num_frames: int):
    """Volumetric subsurface scattering (Stanford Dragon + wax/jade spheres) with moving rim backlight."""
    dragon_models = Path("assets/scenes/dragon/dragon/models").resolve()
    sss_warm = {
        "type": "homogeneous",
        "scale": 9.0,
        "sigma_t": {"type": "rgb", "value": [0.42, 0.72, 0.98]},
        "albedo": {"type": "rgb", "value": [0.96, 0.74, 0.58]},
        "phase": {"type": "hg", "g": 0.65},
    }
    sss_jade = {
        "type": "homogeneous",
        "scale": 10.0,
        "sigma_t": {"type": "rgb", "value": [0.85, 0.45, 0.78]},
        "albedo": {"type": "rgb", "value": [0.62, 0.94, 0.72]},
        "phase": {"type": "hg", "g": 0.60},
    }
    sss_rose = {
        "type": "homogeneous",
        "scale": 8.0,
        "sigma_t": {"type": "rgb", "value": [0.38, 0.85, 0.75]},
        "albedo": {"type": "rgb", "value": [0.96, 0.62, 0.72]},
        "phase": {"type": "hg", "g": 0.65},
    }
    sc = _box_room_dict(
        width,
        height,
        fov=46.0,
        cam_origin=(-0.6, 1.55, -4.3),
        cam_target=(0.0, 0.80, 0.15),
        max_depth=16,
        floor_bsdf={
            "type": "roughplastic",
            "alpha": 0.18,
            "diffuse_reflectance": {"type": "rgb", "value": [0.22, 0.21, 0.20]},
        },
        back_bsdf={"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.16, 0.17, 0.19]}},
        left_color=(0.24, 0.22, 0.26),
        right_color=(0.22, 0.24, 0.26),
        ceil_color=(0.22, 0.22, 0.24),
    )
    sc["integrator"] = {"type": "volpath", "max_depth": 16}
    sc["cool_fill"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-1.8, 3.6, -2.5]).rotate([1, 0, 0], 70).scale([1.4, 1.2, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.5, 6.2, 7.5]}},
    }
    sc["warm_top_key"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([1.4, 3.85, -1.2]).rotate([1, 0, 0], 80).scale([1.1, 1.1, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [7.5, 6.5, 5.2]}},
    }
    sc["rim_backlight"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([-1.1, 0.95, 1.75]).rotate([0, 1, 0], 180).scale([0.45, 0.45, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [34.0, 24.0, 16.0]}},
    }
    dragon_tf = mi.ScalarTransform4f().translate([0.0, 0.02, 0.25]).rotate([0, 1, 0], 15).scale(0.088)
    dragon_bsdf = {"type": "roughdielectric", "int_ior": 1.35, "ext_ior": 1.0, "alpha": 0.12}
    rough_ov = {"floor": 0.18}
    for i, mname in enumerate(["Mesh008.obj", "Mesh013.obj", "Mesh014.obj", "Mesh015.obj"]):
        key = f"dragon_part_{i}"
        sc[key] = {
            "type": "obj",
            "filename": str(dragon_models / mname),
            "to_world": dragon_tf,
            "bsdf": dragon_bsdf,
            "interior": sss_warm,
        }
        rough_ov[key] = 0.12

    sc["jade_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([-1.10, 0.40, -0.35]).scale(0.40),
        "bsdf": {"type": "roughdielectric", "int_ior": 1.36, "ext_ior": 1.0, "alpha": 0.14},
        "interior": sss_jade,
    }
    sc["rose_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([1.10, 0.40, -0.35]).scale(0.40),
        "bsdf": {"type": "roughdielectric", "int_ior": 1.36, "ext_ior": 1.0, "alpha": 0.14},
        "interior": sss_rose,
    }
    rough_ov["jade_sphere"] = 0.14
    rough_ov["rose_sphere"] = 0.14

    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("rim_backlight")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        th = -0.52 + 1.04 * u
        rad = 4.55 - 0.70 * u
        cy = 1.85 - 0.60 * u
        anim.set_camera(origin=[rad * np.sin(th), cy, -rad * np.cos(th)], target=[0.0, 0.80, 0.15])
        m_light = anim.apply_delta("rim_backlight", mi.ScalarTransform4f().translate([2.6 * u, 0.25 * np.sin(np.pi * u), 0.0]))
        return {"rim_backlight": m_light}

    return scene, update_fn, rough_ov, {
        "description": "Volumetric subsurface scattering (Stanford Dragon + wax/jade spheres) with moving rim backlight",
        "challenge": "Multi-bounce subsurface random-walk variance, G-buffer opacity mismatch, warm backlit glow",
    }


def _scenario_10_hair_strands(width: int, height: int, num_frames: int):
    """Strand-level hair rendering (official Mitsuba 3 straight-hair) with studio backdrop & orbit."""
    hair_file = Path("assets/scenes/straight-hair/straight-hair/models/hair.m3hair").resolve()
    sc = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 10},
        "sensor": _make_sensor(
            width,
            height,
            fov=34.0,
            origin=(-4.5, 14.5, -24.0),
            target=(0.0, 10.2, -1.5),
        ),
        "hair_strands": {
            "type": "bsplinecurve",
            "filename": str(hair_file),
            "bsdf": {"type": "hair", "eumelanin": 0.55, "pheomelanin": 0.30},
        },
        "studio_backdrop": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 10.0, 9.0]).rotate([0, 1, 0], 180).scale([18.0, 14.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.32, 0.34, 0.38]}},
        },
        "studio_floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 3.6, 0.0]).rotate([1, 0, 0], -90).scale([18.0, 18.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.36, 0.33, 0.30]}},
        },
        "sun_key": {
            "type": "directional",
            "direction": [0.25, -0.65, 0.72],
            "irradiance": {"type": "rgb", "value": [4.5, 4.3, 4.0]},
        },
        "rim_light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([7.5, 15.0, 3.5]).look_at(origin=[7.5, 15.0, 3.5], target=[0.0, 10.0, -1.5], up=[0, 1, 0]).scale([3.5, 4.5, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [45.0, 36.0, 26.0]}},
        },
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("rim_light")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        th = -0.48 + 0.96 * u
        rad = 24.5 - 4.0 * u
        cx = rad * np.sin(th)
        cz = -1.5 - rad * np.cos(th)
        anim.set_camera(origin=[cx, 16.2 - 3.6 * u, cz], target=[0.0, 10.2, -1.5])
        m_rim = anim.apply_delta("rim_light", mi.ScalarTransform4f().translate([-15.5 * u, -2.0 * u, 0.0]))
        return {"rim_light": m_rim}

    return scene, update_fn, {"hair_strands": 0.20}, {
        "description": "Strand-level hair rendering (bsplinecurve + hair BSDF) with studio lighting & orbit",
        "challenge": "Sub-pixel thin strands, normal/depth aliasing, anisotropic specular glint shimmer",
    }


def _scenario_11_translucent_frosted(width: int, height: int, num_frames: int):
    """Frosted roughdielectric & principled translucent panes over moving colorful background objects."""
    sc = _box_room_dict(
        width,
        height,
        fov=50.0,
        cam_origin=(-0.75, 1.55, -4.3),
        cam_target=(0.0, 1.25, 0.3),
        max_depth=12,
        floor_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.72, 0.70, 0.66]},
                "color1": {"type": "rgb", "value": [0.30, 0.32, 0.36]},
                "to_uv": mi.ScalarTransform4f().scale(8.0),
            },
        },
        back_bsdf={
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": [0.80, 0.78, 0.74]},
                "color1": {"type": "rgb", "value": [0.22, 0.28, 0.38]},
                "to_uv": mi.ScalarTransform4f().scale(6.0),
            },
        },
    )
    sc["integrator"] = {"type": "volpath", "max_depth": 12}
    sc["ceil_light"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.9, 0.2]).rotate([1, 0, 0], 90).scale([2.2, 2.2, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [14.0, 13.5, 12.8]}},
    }
    # Front frosted panes (surface MVs belong to the static panes, while background moves!)
    sc["frosted_left"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-1.05, 1.25, -0.55]).scale([0.92, 1.10, 0.03]),
        "bsdf": {"type": "roughdielectric", "int_ior": 1.48, "ext_ior": 1.0, "alpha": 0.20},
    }
    sc["translucent_right"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([1.05, 1.25, -0.55]).scale([0.92, 1.10, 0.03]),
        "bsdf": {
            "type": "principled",
            "base_color": {"type": "rgb", "value": [0.88, 0.94, 0.98]},
            "roughness": 0.26,
            "spec_trans": 0.82,
            "eta": 1.45,
        },
    }
    # Moving vibrant shapes & glowing light panel BEHIND the frosted panes
    sc["bg_moving_cube"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-1.6, 0.9, 1.1]).scale(0.55),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.95, 0.42, 0.12]}},
    }
    sc["bg_moving_sphere"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([1.6, 1.4, 1.3]).scale(0.55),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.15, 0.78, 0.65]}},
    }
    sc["bg_glow_panel"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 1.3, 2.5]).rotate([0, 1, 0], 180).scale([0.5, 0.9, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [24.0, 8.0, 26.0]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    for nm in ("bg_moving_cube", "bg_moving_sphere", "bg_glow_panel"):
        anim.register_shape(nm)

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[-1.25 + 2.50 * u, 1.95 - 0.70 * u, -4.6 + 0.75 * u],
            target=[0.0, 1.25, 0.3],
        )
        mc = anim.apply_delta("bg_moving_cube", mi.ScalarTransform4f().translate([3.4 * u, 0.45 * np.sin(np.pi * u), 0.0]))
        ms = anim.apply_delta("bg_moving_sphere", mi.ScalarTransform4f().translate([-3.4 * u, -0.45 * np.sin(np.pi * u), 0.0]))
        mp = anim.apply_delta("bg_glow_panel", mi.ScalarTransform4f().translate([-1.4 * u + 0.6 * np.sin(np.pi * u), 0.35 * u, 0.0]))
        return {"bg_moving_cube": mc, "bg_moving_sphere": ms, "bg_glow_panel": mp}

    return scene, update_fn, {"frosted_left": 0.20, "translucent_right": 0.26}, {
        "description": "Frosted roughdielectric & translucent principled panes over moving colorful objects",
        "challenge": "Dual-layer refractive parallax (surface MV tracks pane, not transmitted motion)",
    }


def _scenario_12_volumetric_fog_godrays(width: int, height: int, num_frames: int):
    """Dark hall with participating fog medium & sweeping slatted volumetric god-rays."""
    sc = _box_room_dict(
        width,
        height,
        fov=52.0,
        cam_origin=(-0.55, 1.5, -4.2),
        cam_target=(0.15, 1.5, 1.0),
        max_depth=10,
        floor_bsdf={"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.24, 0.24, 0.26]}},
        back_bsdf={"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.18, 0.19, 0.22]}},
        left_color=(0.24, 0.22, 0.24),
        right_color=(0.22, 0.24, 0.26),
        ceil_color=(0.20, 0.20, 0.22),
    )
    sc["integrator"] = {"type": "volpath", "max_depth": 10}
    sc["fog_medium"] = {
        "type": "homogeneous",
        "scale": 0.18,
        "albedo": {"type": "rgb", "value": [0.90, 0.88, 0.84]},
        "phase": {"type": "hg", "g": 0.74},
    }
    sc["sensor"]["medium"] = {"type": "ref", "id": "fog_medium"}
    # Replace back wall with slatted window frame so sun light streams through gaps into the fog
    del sc["back_wall"]
    sc["far_back_wall"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0, 2.0, 4.6]).rotate([0, 1, 0], 180).scale([5.0, 2.5, 1.0]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.12, 0.12, 0.14]}},
    }
    sc["window_sill"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([0.0, 0.55, 2.2]).scale([3.8, 0.55, 0.15]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.22, 0.22, 0.24]}},
    }
    for i in range(5):
        x = -2.0 + i * 1.0
        sc[f"arch_pillar_{i}"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([x, 2.3, 2.2]).scale([0.24, 1.7, 0.18]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.20, 0.20, 0.22]}},
        }
    sc["foreground_crate"] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f().translate([-0.8, 0.5, -0.5]).rotate([0, 1, 0], 25).scale([0.45, 0.5, 0.45]),
        "bsdf": {"type": "roughplastic", "alpha": 0.25, "diffuse_reflectance": {"type": "rgb", "value": [0.45, 0.35, 0.28]}},
    }
    sc["sun_emitter"] = {
        "type": "sphere",
        "to_world": mi.ScalarTransform4f().translate([-1.6, 2.8, 3.7]).scale(0.32),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [220.0, 185.0, 130.0]}},
    }
    sc["ambient_fill"] = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().translate([0.0, 3.9, -2.5]).rotate([1, 0, 0], 90).scale([2.0, 1.5, 1.0]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [0.9, 1.05, 1.4]}},
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("sun_emitter")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        anim.set_camera(
            origin=[-0.95 + 1.90 * u, 1.85 - 0.50 * u, -4.5 + 1.15 * u],
            target=[0.1, 1.5, 1.0],
        )
        m_sun = anim.apply_delta("sun_emitter", mi.ScalarTransform4f().translate([3.6 * u, -0.45 * u, 0.0]))
        return {"sun_emitter": m_sun}

    return scene, update_fn, {"foreground_crate": 0.25}, {
        "description": "Participating fog medium with slatted window and sweeping volumetric god-rays",
        "challenge": "Mid-air volumetric scattering disconnected from background surface G-buffers",
    }


def _scenario_13_moving_hair_strands(width: int, height: int, num_frames: int):
    """Non-rigid wind-swaying bsplinecurve hair strands with exact analytical control-point MVs."""
    hair_file = Path("assets/scenes/straight-hair/straight-hair/models/hair.m3hair").resolve()
    sc = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 10},
        "sensor": _make_sensor(
            width,
            height,
            fov=34.0,
            origin=(-3.8, 14.2, -23.5),
            target=(0.0, 9.8, -1.0),
        ),
        "hair_strands": {
            "type": "bsplinecurve",
            "filename": str(hair_file),
            "bsdf": {"type": "hair", "eumelanin": 0.50, "pheomelanin": 0.35},
        },
        "studio_backdrop": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 10.0, 9.0]).rotate([0, 1, 0], 180).scale([18.0, 14.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.30, 0.32, 0.36]}},
        },
        "studio_floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 3.6, 0.0]).rotate([1, 0, 0], -90).scale([18.0, 18.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.34, 0.31, 0.28]}},
        },
        "sun_key": {
            "type": "directional",
            "direction": [0.25, -0.65, 0.72],
            "irradiance": {"type": "rgb", "value": [4.6, 4.3, 4.0]},
        },
        "rim_light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([7.5, 15.0, 3.5]).look_at(origin=[7.5, 15.0, 3.5], target=[0.0, 10.0, -1.5], up=[0, 1, 0]).scale([3.5, 4.5, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [48.0, 38.0, 28.0]}},
        },
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("rim_light")

    cp0 = np.array(anim.params["hair_strands.control_points"], dtype=np.float32).reshape(-1, 4).copy()
    y_top = float(cp0[:, 1].max())
    y_bot = float(cp0[:, 1].min())
    y_span = max(y_top - y_bot, 1e-4)

    def _wind_disp(y: np.ndarray, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        u = frame_idx / max(num_frames - 1, 1)
        s = np.clip((y_top - y) / y_span, 0.0, 1.0)
        amp = s ** 1.7
        env = 0.4 + 0.8 * u
        dx = amp * env * (
            1.25 * np.sin(2.0 * np.pi * 1.37 * u + 2.4 * s)
            + 0.65 * np.sin(2.0 * np.pi * 2.91 * u + 1.5 * s + 0.9)
            + 0.55 * u
        )
        dz = amp * (0.55 * (1.0 - np.cos(2.0 * np.pi * 1.13 * u + 2.1 * s)) + 0.35 * u)
        return dx, dz

    def update_fn(_sc, params, t: int):
        u = t / max(num_frames - 1, 1)
        th = -0.38 + 0.76 * u
        rad = 24.0 - 3.6 * u
        cx = rad * np.sin(th)
        cz = -1.2 - rad * np.cos(th)
        anim.set_camera(origin=[cx, 15.4 - 2.8 * u, cz], target=[0.0, 9.8, -1.0])

        dx, dz = _wind_disp(cp0[:, 1], t)
        cp_t = cp0.copy()
        cp_t[:, 0] += dx.astype(np.float32)
        cp_t[:, 2] += dz.astype(np.float32)
        params["hair_strands.control_points"] = mi.Float(cp_t.reshape(-1))

        m_rim = anim.apply_delta("rim_light", mi.ScalarTransform4f().translate([-15.0 * u, 0.0, 0.0]))
        return {"rim_light": m_rim}

    def custom_prev_pos_fn(t: int, gb: dict, _prev_gb: dict) -> dict[str, np.ndarray]:
        pos_w = gb["pos_w"].astype(np.float64)
        y = pos_w[..., 1]
        dx_t, dz_t = _wind_disp(y, t)
        dx_p, dz_p = _wind_disp(y, t - 1)
        prev_pts = pos_w.copy()
        prev_pts[..., 0] += (dx_p - dx_t)
        prev_pts[..., 2] += (dz_p - dz_t)
        return {"hair_strands": prev_pts}

    return scene, update_fn, {"hair_strands": 0.20}, {
        "description": "Non-rigid wind-swaying hair strands (bsplinecurve + hair BSDF) with exact non-rigid analytical MVs",
        "challenge": "Moving sub-pixel geometry with continuous self-occlusion & shimmering anisotropic glints",
        "custom_prev_pos_fn": custom_prev_pos_fn,
    }


def _scenario_14_realistic_face_sss(width: int, height: int, num_frames: int):
    """Realistic Lee Perry-Smith human head scan with dermal volpath SSS, normal map, and sweeping backlight."""
    lps_dir = Path("assets/scenes/lpshead").resolve()
    sss_dermal = {
        "type": "homogeneous",
        "scale": 7.5,
        "sigma_t": {"type": "rgb", "value": [0.30, 0.62, 0.90]},
        "albedo": {"type": "rgb", "value": [0.97, 0.76, 0.68]},
        "phase": {"type": "hg", "g": 0.78},
    }
    sc = {
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": 16},
        "sensor": _make_sensor(
            width,
            height,
            fov=36.0,
            origin=(-0.7, 1.48, 4.4),
            target=(0.0, 1.42, 0.0),
        ),
        "head_bust": {
            "type": "obj",
            "filename": str(lps_dir / "lpshead.obj"),
            "to_world": mi.ScalarTransform4f().translate([0.0, 1.40, 0.0]).scale(0.30),
            "bsdf": {
                "type": "normalmap",
                "normalmap": {
                    "type": "bitmap",
                    "filename": str(lps_dir / "Infinite-Level_02_Tangent_SmoothUV.jpg"),
                    "raw": True,
                },
                "nested": {
                    "type": "blendbsdf",
                    "weight": 0.55,
                    "bsdf_0": {
                        "type": "roughdielectric",
                        "int_ior": 1.38,
                        "ext_ior": 1.0,
                        "alpha": 0.24,
                        "specular_transmittance": {
                            "type": "bitmap",
                            "filename": str(lps_dir / "Map-COL.jpg"),
                        },
                    },
                    "bsdf_1": {
                        "type": "roughplastic",
                        "int_ior": 1.38,
                        "alpha": 0.28,
                        "diffuse_reflectance": {
                            "type": "bitmap",
                            "filename": str(lps_dir / "Map-COL.jpg"),
                        },
                    },
                },
            },
            "interior": sss_dermal,
        },
        "backdrop": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 1.5, -3.5]).scale([8.0, 6.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.09, 0.10, 0.12]}},
        },
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 0.2, 0.0]).rotate([1, 0, 0], -90).scale([8.0, 8.0, 1.0]),
            "bsdf": {"type": "roughplastic", "alpha": 0.35, "diffuse_reflectance": {"type": "rgb", "value": [0.14, 0.14, 0.16]}},
        },
        "key_light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-2.4, 2.8, 3.0]).look_at(origin=[-2.4, 2.8, 3.0], target=[0.0, 1.4, 0.0], up=[0, 1, 0]).scale([1.4, 1.4, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [7.5, 6.8, 5.8]}},
        },
        "fill_light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([2.8, 1.9, 2.6]).look_at(origin=[2.8, 1.9, 2.6], target=[0.0, 1.4, 0.0], up=[0, 1, 0]).scale([1.8, 1.8, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [2.2, 2.7, 3.6]}},
        },
        "ear_rim_backlight": {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f().translate([0.06, 1.82, -0.52]).scale(0.11),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [120.0, 68.0, 36.0]}},
        },
    }
    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    anim.register_shape("ear_rim_backlight")

    def update_fn(_sc, _p, t: int):
        u = t / max(num_frames - 1, 1)
        th = -0.36 + 0.72 * u
        rad = 4.55 - 0.70 * u
        cy = 1.58 - 0.20 * u
        anim.set_camera(
            origin=[rad * np.sin(th), cy, rad * np.cos(th)],
            target=[0.0, 1.42, 0.0],
        )
        m_rim = anim.apply_delta("ear_rim_backlight", mi.ScalarTransform4f().translate([-0.12 * u, 0.04 * np.sin(np.pi * u), 0.0]))
        return {"ear_rim_backlight": m_rim}

    return scene, update_fn, {"head_bust": 0.25}, {
        "description": "Realistic human head scan (LPS Head) with normal-mapped dermal SSS & sweeping backlight",
        "challenge": "Skin subsurface scattering across thin ears/nose, pore normal detail, and soft translucent shadows",
    }


def _gallery_ring(name, radius, tube_radius, color):
    """Build a smooth tube mesh in the XY plane around the sculpture's axle."""
    segments, sides = 96, 16
    u, v = np.meshgrid(np.arange(segments) * (2*np.pi/segments),
                       np.arange(sides) * (2*np.pi/sides), indexing="ij")
    radial = radius + tube_radius * np.cos(v)
    xyz = np.stack((radial*np.cos(u), radial*np.sin(u) + 1.53,
                    tube_radius*np.sin(v)), axis=-1)
    normals = np.stack((np.cos(v)*np.cos(u), np.cos(v)*np.sin(u), np.sin(v)), axis=-1)
    grid = np.arange(segments*sides, dtype=np.uint32).reshape(segments, sides)
    right, up = np.roll(grid, -1, axis=0), np.roll(grid, -1, axis=1)
    diag = np.roll(right, -1, axis=1)
    faces = np.stack((grid, right, diag, grid, diag, up), axis=-1)
    props = mi.Properties()
    props["bsdf"] = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": color},
                                  "metallic": 0.62, "roughness": 0.24})
    mesh = mi.Mesh(name, segments*sides, 2*segments*sides, props, has_vertex_normals=True)
    params = mi.traverse(mesh)
    params["vertex_positions"] = xyz.astype("f4").ravel()
    params["vertex_normals"] = normals.astype("f4").ravel()
    params["faces"] = faces.ravel()
    params.update()
    return mesh


def _scenario_15_kinetic_mirror_gallery(width: int, height: int, num_frames: int, *, load_scene=mi.load_dict):
    """A rotating armillary sculpture appears in three differently angled mirrors."""
    T = mi.ScalarTransform4f()
    sc = _box_room_dict(width, height, fov=46, cam_origin=(-1.05, 1.62, -4.85),
                        cam_target=(0, 1.45, 0.65), max_depth=10,
                        left_color=(0.22, 0.28, 0.32), right_color=(0.34, 0.27, 0.23))
    rough = {}
    for i, (x, yaw, alpha) in enumerate([(-1.91, -26, .018), (0, 0, .008), (1.91, 26, .075)]):
        pose = T.translate([x, 1.81, 2.13]).rotate([0, 1, 0], 180+yaw)
        sc[f"frame_{i}"] = {"type": "cube", "to_world": pose.scale([1.01, 1.58, .053]),
                            "bsdf": {"type": "diffuse", "reflectance": .085}}
        name = f"mirror_{i}"
        sc[name] = {"type": "rectangle",
                    "to_world": pose.translate([0, 0, .056]).scale([.968, 1.532, 1]),
                    "bsdf": {"type": "roughconductor", "material": "Al", "alpha": alpha}}
        rough[name] = alpha
    for i, x in enumerate((-2.52, -1.90, 1.45, 1.90, 2.35)):
        sc[f"light_strip_{i}"] = {
            "type": "rectangle", "to_world": T.translate([x, 1.93, -5.3]).scale([.035, 1.53, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb",
                        "value": [7, 3.2, 1.3] if x < 0 else [1.4, 4.2, 6]}}}
    sc["softbox"] = {"type": "rectangle",
                     "to_world": T.translate([-.8, 3.86, -.9]).rotate([1, 0, 0], 90).scale([1.1, .7, 1]),
                     "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [8, 7.3, 6.5]}}}
    sc["plinth"] = {"type": "cube", "to_world": T.translate([0, .27, 0]).scale([.64, .27, .61]),
                    "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.13, .18, .19]}}}
    sc["axle"] = {"type": "cylinder", "p0": [0, .54, 0], "p1": [0, 1.53, 0], "radius": .035,
                  "bsdf": {"type": "roughconductor", "material": "Cu", "alpha": .16}}
    rings = [("enamel_outer", .94, .067, [.05, .61, .68]),
             ("copper_middle", .69, .082, [.88, .25, .055]),
             ("ivory_inner", .435, .065, [.86, .77, .43])]
    for name, radius, tube, color in rings:
        sc[name] = _gallery_ring(name, radius, tube, color)
        rough[name] = .24
    scene = load_scene(sc)
    anim = RigidAnimator(mi.traverse(scene))
    for name, *_ in rings:
        anim.register_shape(name)

    def update_fn(_sc, _p, t):
        u = t / max(num_frames-1, 1)
        # The first third isolates the motion of reflections on stationary mirrors.
        pan = float(np.clip((u-.33)/.67, 0, 1))
        pan = pan*pan*(3-2*pan)
        anim.set_camera([-1.05+2.10*pan, 1.62+.23*pan, -4.85+.36*pan], [0, 1.45, .65])
        transforms = {}
        for (name, *_), yaw, tilt in zip(rings, (24+124*u, -48-170*u, 77+210*u),
                                          (12, -32, 54), strict=True):
            rot = T.translate([0, 1.53, 0]).rotate([0, 1, 0], yaw).rotate([1, 0, 0], tilt)
            transforms[name] = anim.apply_delta(name, rot.translate([0, -1.53, 0]))
        anim.params.update()
        return transforms

    return scene, update_fn, rough, {
        "description": "Kinetic armillary sculpture in a triptych of angled aluminum mirrors",
        "challenge": "Independent reflected motion during a camera hold, followed by mirror-edge disocclusions and reflection parallax",
    }


def _frosted_arch(radius, height, thickness, pose, fog, alpha):
    """Closed arch with a shallow bevel that catches grazing light along its rim."""
    angle = np.linspace(0, np.pi, 65)
    bevel = 0.022
    half = thickness / 2
    rings = []
    for z, inset in ((-half, bevel), (-half + bevel, 0), (half - bevel, 0), (half, bevel)):
        r = radius - inset
        x = np.r_[[-r, r], r * np.cos(angle)]
        y = np.r_[[inset, inset], height - radius + r * np.sin(angle)]
        rings.append(np.stack((x, y, np.full_like(x, z)), axis=1))
    vertices = np.concatenate(rings)
    world = np.asarray(pose.matrix)
    vertices = vertices @ world[:3, :3].T + world[:3, 3]
    n = len(rings[0])
    faces = []
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (3*n, 3*n + i, 3*n + i + 1)))
    for k in range(3):
        for i in range(n):
            a, b = k*n + i, k*n + (i + 1) % n
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
    props = mi.Properties()
    props["bsdf"] = mi.load_dict({"type": "roughdielectric", "distribution": "ggx",
                                  "alpha": alpha, "int_ior": 1.50, "ext_ior": 1.0})
    props["exterior"] = fog
    props["face_normals"] = True
    mesh = mi.Mesh("frosted_arch", len(vertices), len(faces), props)
    params = mi.traverse(mesh)
    params["vertex_positions"] = vertices.astype("f4").ravel()
    params["faces"] = np.asarray(faces, dtype="uint32").ravel()
    params.update()
    return mesh


def _scenario_16_chromatic_lightwell(width: int, height: int, num_frames: int, *, load_scene=mi.load_dict):
    """A chrome and glass still life with traveling colored bounce and a sweeping beam in fog."""
    T = mi.ScalarTransform4f()
    sc = _box_room_dict(
        width, height, fov=40, cam_origin=(-0.52, 1.55, -4.65), cam_target=(0, 1.02, 0.45),
        floor_bsdf={"type": "diffuse", "reflectance": 0.17},
        back_bsdf={"type": "diffuse", "reflectance": 0.68},
        left_color=(0.24, 0.25, 0.26), right_color=(0.31, 0.29, 0.27),
        ceil_color=(0.42, 0.42, 0.42),
    )
    sc["integrator"] = {"type": "volpath", "max_depth": 14}
    fog = mi.load_dict({"type": "homogeneous", "sigma_t": 0.073, "albedo": 0.93,
                        "phase": {"type": "hg", "g": 0.42}})
    sc["sensor"]["medium"] = fog

    def stone(position, half_size, reflectance):
        return {"type": "cube", "to_world": T.translate(position).scale(half_size),
                "bsdf": {"type": "diffuse", "reflectance": reflectance}}

    # This one-sided strip faces the back wall. The exhibit sits behind its emitting plane.
    sc["cove_lip"] = stone([0, 0.35, 2.45], [3.61, 0.35, 0.10], 0.34)
    washer_start = -1.32
    washer_pose = T.translate([washer_start, 0.34, 2.58]).scale([1.55, 0.26, 1])
    amber, cyan, violet = (69, 10, 1.4), (0.8, 34, 44), (38, 2.1, 49)
    sc["wall_washer"] = {
        "type": "rectangle", "to_world": washer_pose,
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": amber}},
    }
    sc["plinth"] = stone([0, 0.19, 0.31], [1.50, 0.19, 0.79], 0.23)
    sc["chrome"] = {
        "type": "sphere", "center": [-0.71, 1.00, -0.02], "radius": 0.62,
        "bsdf": {"type": "roughconductor", "material": "Al", "distribution": "ggx", "alpha": 0.018},
    }
    sc["copper"] = {
        "type": "sphere", "center": [1.01, 0.80, 0.66], "radius": 0.42,
        "bsdf": {"type": "roughconductor", "material": "Cu", "alpha": 0.14},
    }
    arch_pose = T.translate([0.58, 0.38, 0.02]).rotate([0, 1, 0], -22)
    sc["frosted_arch"] = _frosted_arch(0.54, 1.79, 0.145, arch_pose, fog, alpha=0.105)
    def shaft_pose(travel):
        return T.look_at(origin=[-1.82, 3.78, 1.65],
                         target=[-0.64 + 1.60*travel, 0.48, -0.64], up=[0, 1, 0])

    sc["shaft"] = {
        "type": "spot", "to_world": shaft_pose(0),
        "cutoff_angle": 13.0, "beam_width": 9.0,
        "intensity": {"type": "rgb", "value": [145, 84, 37]},
    }
    sc["stripbox"] = {
        "type": "rectangle",
        "to_world": T.look_at(origin=[2.92, 2.63, -1.52], target=[0, 0.90, 0.1],
                              up=[0, 1, 0]).scale([0.12, 0.95, 1]),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.8, 6.7, 7.5]}},
    }
    # A distant two-pane window is visible in the chrome and gives the glass a steady highlight.
    window = T.look_at(origin=[-2.60, 2.45, -2.35], target=[0, 1, 0.30], up=[0, 1, 0])
    for i, (offset, half_width) in enumerate(((-0.49, 0.30), (0.32, 0.44))):
        sc[f"window_{i}"] = {
            "type": "rectangle", "to_world": window.translate([offset, 0, 0]).scale([half_width, 0.84, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [1.65, 1.5, 1.32]}},
        }
    scene = load_scene(sc)
    # RGB values are emitted linear radiance. Short endpoint holds make lag observable.
    times = (0.0, 0.08, 0.39, 0.51, 0.88, 1.0)
    colors = np.array([amber, amber, cyan, cyan, violet, violet])
    warm_beam, cool_beam, rose_beam = (145, 84, 37), (61, 110, 142), (138, 59, 104)
    beam_colors = np.array([warm_beam, warm_beam, cool_beam, cool_beam, rose_beam, rose_beam])

    def smoothstep(start, stop, u):
        s = float(np.clip((u - start) / (stop - start), 0, 1))
        return s*s*(3 - 2*s)

    def update_fn(_scene, params, t):
        u = t / max(num_frames - 1, 1)
        i = min(np.searchsorted(times, u, side="right") - 1, len(times) - 2)
        s = smoothstep(times[i], times[i + 1], u)
        params["wall_washer.emitter.radiance.value"] = mi.Color3f((1 - s)*colors[i] + s*colors[i + 1])
        params["shaft.intensity.value"] = mi.Color3f((1 - s)*beam_colors[i] + s*beam_colors[i + 1])
        travel = smoothstep(0.06, 0.54, u) - 0.73*smoothstep(0.55, 0.90, u)
        translation = T.translate([2.70*travel, 0, 0])
        params["wall_washer.to_world"] = translation @ washer_pose
        params["shaft.to_world"] = shaft_pose(travel)
        pan = smoothstep(0.49, 0.91, u)
        params["sensor.to_world"] = T.look_at(
            origin=[-0.52 + 1.18*pan, 1.55 + 0.09*pan, -4.65 + 0.30*pan],
            target=[0, 1.02, 0.45], up=[0, 1, 0],
        )
        return {"wall_washer": np.asarray(translation.matrix, dtype=np.float64)}

    return scene, update_fn, {"chrome": 0.018, "copper": 0.14, "frosted_arch": 0.105}, {
        "description": "Chromatic wall bounce around polished metal, a frosted glass arch and a spotlight in fog",
        "challenge": "Zero-flow relighting followed by specular and refractive parallax in a scattering medium",
    }


SCENARIOS: dict[str, Callable[[int, int, int], tuple]] = {
    "01_indirect_gi_interior": _scenario_01_indirect_gi,
    "02_fast_camera_disocclusion": _scenario_02_fast_disocclusion,
    "03_moving_light_shadows": _scenario_03_moving_light_shadows,
    "04_glossy_specular_reflections": _scenario_04_glossy_reflections,
    "05_moving_objects_contact": _scenario_05_moving_objects_contact,
    "06_high_freq_textures_thin_geo": _scenario_06_high_freq_thin_geo,
    "07_glass_caustics_fireflies": _scenario_07_glass_caustics_fireflies,
    "08_complex_real_scene": _scenario_08_complex_real_scene,
    "09_subsurface_scattering": _scenario_09_subsurface_scattering,
    "10_hair_strands_anisotropic": _scenario_10_hair_strands,
    "11_translucent_frosted_layered": _scenario_11_translucent_frosted,
    "12_volumetric_fog_godrays": _scenario_12_volumetric_fog_godrays,
    "13_moving_hair_strands": _scenario_13_moving_hair_strands,
    "14_realistic_face_sss": _scenario_14_realistic_face_sss,
    "15_kinetic_mirror_gallery": _scenario_15_kinetic_mirror_gallery,
    "16_chromatic_lightwell": _scenario_16_chromatic_lightwell,
}


def build_scenario(name: str, width: int = 512, height: int = 512, num_frames: int = 32):
    ensure_mitsuba_variant()
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}; available: {list(SCENARIOS.keys())}")
    scene, update, roughness, meta = SCENARIOS[name](width, height, num_frames)
    return scene, update, roughness, {**meta, "reference_spp": 1024, "reference_sampler": "multijitter", "reference_chunk_spp": 256}
