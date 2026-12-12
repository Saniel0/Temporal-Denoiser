"""Scaled RTX 3090-ready procedural + real-asset training sequence generator across 11 zero-overlap archetypes."""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import numpy as np
import mitsuba as mi

from .renderer import RigidAnimator, ensure_mitsuba_variant
from .textures import ensure_procedural_textures

TRAIN_ARCHETYPES = [
    "pbr_textured",
    "baffled_gi",
    "volumetric_sss",
    "frosted_translucency",
    "hair_strands",
    "volumetric_fog",
    "caustics_fireflies",
    "glossy_parallax",
    "facial_sss_portrait",
    "real_production_scenes",
    "hdri_outdoor_clutter",
]


def _sample_speed_tier(rng: np.random.Generator) -> str:
    """Sample diverse camera speed regimes so training covers near-static to whip-pan motion."""
    return str(rng.choice(["slow", "medium", "fast", "whip_fast"], p=[0.25, 0.35, 0.25, 0.15]))


def _sample_motion_curve(rng: np.random.Generator) -> tuple[str, Callable[[float], float]]:
    """Sample a monotonic [0, 1] -> [0, 1] time-warping profile with accel/decel & zero-velocity holds."""
    profile = str(
        rng.choice(
            [
                "linear",
                "ease_in_out",
                "ease_in",
                "ease_out",
                "burst_brake",
                "hold_then_move",
                "move_then_hold",
                "move_pause_move",
            ],
            p=[0.14, 0.18, 0.12, 0.12, 0.12, 0.10, 0.10, 0.12],
        )
    )
    sm = lambda x: float(x * x * x * (10.0 - 15.0 * x + 6.0 * x * x))

    if profile == "linear":
        return profile, lambda u: float(u)
    if profile == "ease_in_out":
        return profile, sm
    p_exp = float(rng.uniform(2.0, 2.8))
    if profile == "ease_in":
        return profile, lambda u, p=p_exp: float(u**p)
    if profile == "ease_out":
        return profile, lambda u, p=p_exp: float(1.0 - (1.0 - u) ** p)
    if profile == "hold_then_move":
        u0 = float(rng.uniform(0.20, 0.42))
        return profile, lambda u, cut=u0: 0.0 if u <= cut else sm(min(max((u - cut) / (1.0 - cut), 0.0), 1.0))
    if profile == "move_then_hold":
        u1 = float(rng.uniform(0.58, 0.80))
        return profile, lambda u, cut=u1: 1.0 if u >= cut else sm(min(max(u / cut, 0.0), 1.0))
    if profile == "move_pause_move":
        u_a = float(rng.uniform(0.24, 0.40))
        dwell = float(rng.uniform(0.18, 0.32))
        u_b = min(u_a + dwell, 0.78)
        s_mid = float(rng.uniform(0.35, 0.65))

        def _pause_mid(u: float, a=u_a, b=u_b, mid=s_mid) -> float:
            if u <= a:
                return mid * sm(min(max(u / a, 0.0), 1.0))
            if u < b:
                return mid
            return mid + (1.0 - mid) * sm(min(max((u - b) / (1.0 - b), 0.0), 1.0))

        return profile, _pause_mid

    u_c = float(rng.uniform(0.30, 0.70))
    k = float(rng.uniform(10.0, 16.0))
    r0 = 1.0 / (1.0 + np.exp(k * u_c))
    r1 = 1.0 / (1.0 + np.exp(-k * (1.0 - u_c)))
    denom = max(r1 - r0, 1e-8)

    def _burst(u: float, uc=u_c, kk=k, rr0=r0, den=denom) -> float:
        sig = (1.0 / (1.0 + np.exp(-kk * (u - uc))) - rr0) / den
        return float(0.25 * u + 0.75 * sig)

    return profile, _burst


def _write_procedural_hair_m3hair(path: Path, rng: np.random.Generator, center: tuple[float, float, float], n_strands: int = 450) -> Path:
    """Write a randomized curved hair/fur tuft in Mitsuba ASCII .m3hair format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cx, cy, cz = center
    lines: list[str] = []
    for _ in range(n_strands):
        # Root on upper cap of radius ~0.55
        theta = float(rng.uniform(0, 2 * np.pi))
        phi = float(rng.uniform(0.05, 1.35))
        r0 = float(rng.uniform(0.18, 0.55))
        rx = cx + r0 * np.sin(phi) * np.cos(theta)
        ry = cy + 0.55 + r0 * np.cos(phi) * 0.45
        rz = cz + r0 * np.sin(phi) * np.sin(theta)
        curl = float(rng.uniform(0.08, 0.35))
        droop = float(rng.uniform(0.8, 1.45))
        rad = float(rng.uniform(0.0055, 0.0095))
        # 5 control points per bspline strand
        for k in range(5):
            u = k / 4.0
            px = rx + (0.28 * u + curl * np.sin(u * 3.5 + theta)) * np.cos(theta)
            py = ry - droop * (u ** 1.35)
            pz = rz + (0.28 * u + curl * np.sin(u * 3.5 + theta)) * np.sin(theta)
            lines.append(f"{px:.5f} {py:.5f} {pz:.5f} {rad * (1.0 - 0.35 * u):.5f}\n")
        lines.append("\n")
    path.write_text("".join(lines))
    return path


def _build_real_production_training_scene(
    rng: np.random.Generator, seed: int, width: int, height: int, num_frames: int
):
    """Build a randomized non-looped flythrough over an unused Mitsuba 3 Gallery production scene."""
    focus_dists = {
        "car2": 16.5,
        "coffee": 0.85,
        "spaceship": 3.8,
        "volumetric-caustic": 6.8,
    }
    candidates = [nm for nm in focus_dists if Path(f"assets/scenes/{nm}/{nm}/scene_box.xml").exists()]
    if not candidates:
        candidates = [nm for nm in focus_dists if Path(f"assets/scenes/{nm}/{nm}/scene.xml").exists()]
    scene_name = str(rng.choice(candidates))
    xml_path = Path(f"assets/scenes/{scene_name}/{scene_name}/scene_box.xml")
    if not xml_path.exists():
        xml_path = Path(f"assets/scenes/{scene_name}/{scene_name}/scene.xml")

    scene = mi.load_file(str(xml_path), resx=width, resy=height, spp=4)
    anim = RigidAnimator(mi.traverse(scene))
    c2w0 = np.array(scene.sensors()[0].world_transform().matrix, dtype=np.float64).reshape(4, 4)
    origin0 = c2w0[:3, 3]
    left0 = c2w0[:3, 0]
    up0 = c2w0[:3, 1]
    fwd0 = c2w0[:3, 2]
    dist0 = focus_dists[scene_name]
    target0 = origin0 + dist0 * fwd0
    back0 = -fwd0 / max(np.linalg.norm(fwd0), 1e-6)
    right0 = np.cross(up0, back0)
    right0 /= max(np.linalg.norm(right0), 1e-6)
    up_orth = np.cross(back0, right0)

    speed_tier = _sample_speed_tier(rng)
    cam_profile, cam_curve_fn = _sample_motion_curve(rng)
    mult_map = {"slow": 0.45, "medium": 1.0, "fast": 1.85, "whip_fast": 2.60}
    speed_mult = min(mult_map[speed_tier], 1.80) if scene_name == "volumetric-caustic" else mult_map[speed_tier]

    d_yaw_base = float(rng.uniform(0.06, 0.14) if scene_name == "volumetric-caustic" else rng.uniform(0.18, 0.40))
    yaw_span = d_yaw_base * speed_mult
    sign = float(rng.choice([-1.0, 1.0]))
    yaw_lim = 0.22 if scene_name == "volumetric-caustic" else 0.55
    yaw0 = float(np.clip(-0.5 * sign * yaw_span + rng.uniform(-0.08, 0.08), -yaw_lim, yaw_lim))
    d_yaw = sign * yaw_span
    dolly0 = float(rng.uniform(-0.04, 0.08) if scene_name == "volumetric-caustic" else rng.uniform(-0.10, 0.12)) * dist0
    d_dolly = float(rng.uniform(-0.06, 0.06) if scene_name == "volumetric-caustic" else rng.uniform(-0.14, 0.12)) * dist0 * speed_mult
    lift0 = float(rng.uniform(-0.04, 0.08)) * dist0
    d_lift = float(rng.uniform(-0.08, 0.10)) * dist0 * speed_mult
    pan_side = float(rng.uniform(-0.08, 0.08)) * dist0 * speed_mult
    min_y = 0.08 if scene_name == "coffee" else 0.35

    def update_fn(_sc, _params, t: int):
        u = t / max(num_frames - 1, 1)
        s = cam_curve_fn(u)
        arc = np.sin(np.pi * s)
        th = yaw0 + d_yaw * s
        rad = max(0.40 * dist0, dist0 + dolly0 + d_dolly * s + 0.05 * dist0 * speed_mult * arc)
        elev = lift0 + d_lift * s + 0.04 * dist0 * speed_mult * arc
        dir_vec = np.cos(th) * back0 + np.sin(th) * right0
        orig = target0 + rad * dir_vec + elev * up_orth
        orig[1] = max(min_y, orig[1])
        tgt = target0 + (pan_side * (s - 0.5)) * left0
        anim.set_camera(origin=orig, target=tgt)
        return {}

    return scene, update_fn, {}, {
        "seed": seed,
        "archetype": "real_production_scenes",
        "real_scene": scene_name,
        "static_cam": False,
        "cam_speed_tier": speed_tier,
        "cam_motion_profile": cam_profile,
        "has_moving_light": False,
        "moving_hair": False,
        "custom_prev_pos_fn": None,
    }


def build_random_training_scene(
    seed: int,
    width: int = 256,
    height: int = 256,
    num_frames: int = 16,
    archetype: str | None = None,
    *,
    motion_version: int = 2,
):
    """Create a randomized PBR/volumetric/hair/SSS/HDRI/production training sequence across 11 zero-overlap archetypes."""
    if motion_version not in (1, 2):
        raise ValueError("Unsupported training animation version")
    ensure_mitsuba_variant()
    rng = np.random.default_rng(seed)
    tex_paths = ensure_procedural_textures()

    if archetype is None:
        archetype = TRAIN_ARCHETYPES[seed % len(TRAIN_ARCHETYPES)]
    if archetype not in TRAIN_ARCHETYPES:
        raise ValueError(f"Unknown archetype {archetype!r}; choose from {TRAIN_ARCHETYPES}")

    if archetype == "real_production_scenes":
        return _build_real_production_training_scene(rng, seed, width, height, num_frames)

    def rand_rgb(lo=0.15, hi=0.85):
        return rng.uniform(lo, hi, size=3).round(3).tolist()

    def rand_bitmap_bsdf(scale_lo=2.0, scale_hi=8.0, rough: float | None = None):
        tp = str(tex_paths[int(rng.integers(0, len(tex_paths)))].resolve())
        uv_s = float(rng.uniform(scale_lo, scale_hi))
        tex = {
            "type": "bitmap",
            "filename": tp,
            "filter_type": "bilinear",
            "to_uv": mi.ScalarTransform4f().scale(uv_s),
        }
        if rough is not None:
            return {"type": "roughplastic", "alpha": rough, "diffuse_reflectance": tex}
        return {"type": "diffuse", "reflectance": tex}

    use_volpath = archetype in ("volumetric_sss", "frosted_translucency", "volumetric_fog", "facial_sss_portrait")
    integrator_type = "volpath" if use_volpath else "path"
    max_depth = 14 if archetype == "facial_sss_portrait" else (12 if use_volpath else 8)

    # Floor & walls
    floor_rough = 1.0
    if archetype == "glossy_parallax":
        floor_rough = float(rng.uniform(0.03, 0.14))
        floor_bsdf = {
            "type": "roughconductor",
            "distribution": "ggx",
            "alpha": floor_rough,
            "specular_reflectance": {"type": "rgb", "value": rand_rgb(0.75, 0.94)},
        }
    elif rng.random() < 0.55:
        if rng.random() < 0.4:
            floor_rough = float(rng.uniform(0.08, 0.35))
            floor_bsdf = rand_bitmap_bsdf(3.0, 10.0, rough=floor_rough)
        else:
            floor_bsdf = rand_bitmap_bsdf(3.0, 10.0, rough=None)
    else:
        floor_bsdf = {
            "type": "diffuse",
            "reflectance": {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": rand_rgb(0.55, 0.86)},
                "color1": {"type": "rgb", "value": rand_rgb(0.14, 0.42)},
                "to_uv": mi.ScalarTransform4f().scale(float(rng.uniform(5.0, 18.0))),
            },
        }

    back_bsdf = rand_bitmap_bsdf(2.0, 6.0) if rng.random() < 0.5 else {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.22, 0.78)}}

    fov = float(rng.uniform(44.0, 58.0))
    cam_r = float(rng.uniform(3.7, 4.9))
    cam_theta0 = float(rng.uniform(-0.55, 0.55))
    cam_y0 = float(rng.uniform(1.1, 2.3))
    cam_x0 = cam_r * np.sin(cam_theta0)
    cam_z0 = -cam_r * np.cos(cam_theta0)
    target0 = [float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.75, 1.35)), float(rng.uniform(-0.2, 0.6))]

    dark_env = archetype in ("volumetric_sss", "volumetric_fog", "caustics_fireflies", "facial_sss_portrait")
    wall_hi = 0.25 if archetype == "facial_sss_portrait" else (0.35 if dark_env else 0.80)

    sc = {
        "type": "scene",
        "integrator": {"type": integrator_type, "max_depth": max_depth},
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "to_world": mi.ScalarTransform4f().look_at(origin=[cam_x0, cam_y0, cam_z0], target=target0, up=[0, 1, 0]),
            "sampler": {"type": "multijitter", "sample_count": 4},
            "film": {"type": "hdrfilm", "width": width, "height": height, "rfilter": {"type": "box"}},
        },
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, -0.5]).rotate([1, 0, 0], -90).scale([5.0, 5.5, 1.0]),
            "bsdf": floor_bsdf,
        },
        "ceiling": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 4.2, -0.5]).rotate([1, 0, 0], 90).scale([5.0, 5.5, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.2, wall_hi)}},
        },
        "back_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 2.1, 3.3]).rotate([0, 1, 0], 180).scale([5.0, 2.3, 1.0]),
            "bsdf": back_bsdf,
        },
        "front_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 2.1, -5.8]).scale([5.0, 2.3, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.18, 0.6)}},
        },
        "left_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-3.8, 2.1, -0.5]).rotate([0, 1, 0], 90).scale([5.5, 2.3, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.15, wall_hi)}},
        },
        "right_wall": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([3.8, 2.1, -0.5]).rotate([0, 1, 0], -90).scale([5.5, 2.3, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.15, wall_hi)}},
        },
    }

    moving_objs: dict[str, np.ndarray] = {}
    rough_ov: dict[str, float] = {"floor": floor_rough}
    moving_light_name: str | None = None
    light_sweep = np.zeros(3)

    # Archetype-specific scene setup
    if archetype == "hdri_outdoor_clutter":
        exr_files = sorted(Path("assets/hdris").glob("*.exr"))
        hdri_yaw = float(rng.uniform(0.0, 360.0))
        hdri_scale = float(rng.uniform(0.75, 1.75))
        if exr_files:
            chosen_exr = str(exr_files[int(rng.integers(0, len(exr_files)))].resolve())
            sc["env"] = {
                "type": "envmap",
                "filename": chosen_exr,
                "to_world": mi.ScalarTransform4f().rotate([0, 1, 0], hdri_yaw),
                "scale": hdri_scale,
            }
        else:
            sc["env"] = {"type": "constant", "radiance": {"type": "rgb", "value": [0.7, 0.8, 0.95]}}
            sc["sun"] = {"type": "directional", "direction": [0.35, -0.75, 0.55], "irradiance": {"type": "rgb", "value": [4.0, 3.8, 3.4]}}
        for wall_k in ("ceiling", "back_wall", "front_wall", "left_wall", "right_wall"):
            sc.pop(wall_k, None)
        hdri_floor_rough = float(rng.uniform(0.18, 0.50))
        sc["floor"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, 0]).rotate([1, 0, 0], -90).scale([24.0, 24.0, 1.0]),
            "bsdf": rand_bitmap_bsdf(8.0, 18.0, rough=hdri_floor_rough),
        }
        rough_ov["floor"] = hdri_floor_rough
        n_pillars = int(rng.integers(2, 5))
        for pi in range(n_pillars):
            px = float(-2.4 + pi * (4.8 / max(n_pillars - 1, 1)) + rng.uniform(-0.25, 0.25))
            pz = float(rng.uniform(0.9, 2.8))
            ph = float(rng.uniform(1.4, 2.8))
            sc[f"clutter_pillar_{pi}"] = {
                "type": "cube",
                "to_world": mi.ScalarTransform4f().translate([px, ph * 0.5, pz]).rotate([0, 1, 0], float(rng.uniform(-20, 20))).scale([0.28, ph * 0.5, 0.28]),
                "bsdf": rand_bitmap_bsdf(2.0, 5.0),
            }
        sc["clutter_beam"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([float(rng.uniform(-0.4, 0.4)), float(rng.uniform(2.2, 2.9)), 1.6]).scale([2.8, 0.16, 0.42]),
            "bsdf": {"type": "roughplastic", "alpha": 0.30, "diffuse_reflectance": {"type": "rgb", "value": rand_rgb(0.30, 0.72)}},
        }
        mesh_dir = Path("assets/train_meshes").resolve()
        avail_meshes = [m for m in ("stanford-bunny.obj", "armadillo.obj", "spot.obj", "max-planck.obj", "nefertiti.obj") if (mesh_dir / m).exists()]
        if avail_meshes:
            hero_m = str(rng.choice(avail_meshes))
            alpha_h = float(rng.uniform(0.10, 0.35))
            sc["hdri_sculpt"] = {
                "type": "obj",
                "filename": str(mesh_dir / hero_m),
                "to_world": mi.ScalarTransform4f().translate([0.0, 0.01, 0.0]).rotate([0, 1, 0], float(rng.uniform(-45, 45))).scale(float(rng.uniform(1.25, 1.55))),
                "bsdf": {
                    "type": "principled",
                    "base_color": {"type": "rgb", "value": rand_rgb(0.25, 0.86)},
                    "roughness": alpha_h,
                    "metallic": float(rng.uniform(0.0, 0.65)),
                    "clearcoat": float(rng.uniform(0.1, 0.8)),
                },
            }
            rough_ov["hdri_sculpt"] = alpha_h
    elif archetype == "baffled_gi":
        sc["baffle"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0.0, 3.05, 0.3]).scale([1.6, 0.06, 1.3]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.5, 0.8)}},
        }
        sc["light_0"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 3.16, 0.3]).rotate([1, 0, 0], -90).scale([0.95, 0.85, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(32.0, 52.0) * rng.uniform(0.8, 1.15, 3)).round(2).tolist()}},
        }
    elif archetype == "volumetric_fog":
        sc["fog_medium"] = {
            "type": "homogeneous",
            "scale": float(rng.uniform(0.10, 0.22)),
            "albedo": {"type": "rgb", "value": rand_rgb(0.78, 0.94)},
            "phase": {"type": "hg", "g": float(rng.uniform(0.55, 0.78))},
        }
        sc["sensor"]["medium"] = {"type": "ref", "id": "fog_medium"}
        del sc["back_wall"]
        sc["far_back"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 2.1, 4.6]).rotate([0, 1, 0], 180).scale([5.0, 2.5, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.12, 0.12, 0.14]}},
        }
        for si in range(4):
            sx = -1.65 + si * 1.1
            sc[f"fog_slat_{si}"] = {
                "type": "cube",
                "to_world": mi.ScalarTransform4f().translate([sx, 2.1, 2.2]).scale([0.22, 1.9, 0.16]),
                "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.22, 0.22, 0.24]}},
            }
        sc["light_0"] = {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f().translate([-1.5, 2.6, 3.7]).scale(0.32),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [190.0, 160.0, 120.0]}},
        }
        moving_light_name = "light_0"
        light_sweep = np.array([3.0, rng.uniform(-0.3, 0.3), 0.0])
        sc["light_fill"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 4.0, -2.2]).rotate([1, 0, 0], 90).scale([1.8, 1.2, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [1.0, 1.2, 1.6]}},
        }
    elif archetype == "frosted_translucency":
        alpha_f = float(rng.uniform(0.14, 0.32))
        sc["frosted_pane"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([float(rng.uniform(-0.4, 0.4)), 1.25, -0.5]).scale([1.55, 1.05, 0.03]),
            "bsdf": (
                {"type": "roughdielectric", "int_ior": 1.46, "ext_ior": 1.0, "alpha": alpha_f}
                if rng.random() < 0.5
                else {"type": "principled", "base_color": {"type": "rgb", "value": rand_rgb(0.82, 0.96)}, "roughness": alpha_f, "spec_trans": 0.80, "eta": 1.45}
            ),
        }
        rough_ov["frosted_pane"] = alpha_f
        sc["light_0"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 3.9, 0.4]).rotate([1, 0, 0], 90).scale([2.0, 2.0, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [14.0, 13.5, 12.5]}},
        }
        sc["bg_glow"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 1.2, 2.4]).rotate([0, 1, 0], 180).scale([0.55, 0.85, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(16.0, 28.0, 3)).round(1).tolist()}},
        }
        moving_objs["bg_glow"] = np.array([float(rng.uniform(-1.5, 1.5)), 0.0, 0.0])
    elif archetype == "hair_strands":
        hair_cache = Path("assets/cache_hair") / f"hair_{seed}.m3hair"
        hx = float(rng.uniform(-0.6, 0.6))
        hz = float(rng.uniform(-0.4, 0.5))
        _write_procedural_hair_m3hair(hair_cache, rng, center=(hx, 1.15, hz), n_strands=420)
        sc["hair_tuft"] = {
            "type": "bsplinecurve",
            "filename": str(hair_cache.resolve()),
            "bsdf": {"type": "hair", "eumelanin": float(rng.uniform(0.15, 1.1)), "pheomelanin": float(rng.uniform(0.1, 0.6))},
        }
        rough_ov["hair_tuft"] = 0.20
        sc["light_0"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-1.2, 3.6, -1.5]).rotate([1, 0, 0], 72).scale([1.4, 1.4, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [16.0, 15.0, 13.5]}},
        }
        sc["light_rim"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([1.4, 2.2, 2.0]).rotate([0, 1, 0], 180).scale([0.9, 1.1, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [28.0, 22.0, 16.0]}},
        }
        moving_light_name = "light_rim"
        light_sweep = np.array([-2.6, 0.0, 0.0])
    elif archetype == "facial_sss_portrait":
        mesh_dir = Path("assets/train_meshes").resolve()
        bust_name = str(rng.choice(["max-planck.obj", "nefertiti.obj"]))
        yaw = float(rng.uniform(-25.0, 25.0))
        scale_h = float(rng.uniform(1.40, 1.75))
        pedestal_top = float(rng.uniform(0.45, 0.70))
        bust_mid_y = pedestal_top + 0.55 * scale_h
        cam_r = float(rng.uniform(3.1, 3.9))
        cam_y0 = float(np.clip(bust_mid_y + rng.uniform(-0.22, 0.22), 0.9, 2.2))
        cam_x0 = cam_r * np.sin(cam_theta0)
        cam_z0 = -cam_r * np.cos(cam_theta0)
        target0 = [0.0, float(bust_mid_y), 0.2]
        sc["sensor"]["to_world"] = mi.ScalarTransform4f().look_at(
            origin=[cam_x0, cam_y0, cam_z0], target=target0, up=[0, 1, 0]
        )

        skin_tone = rng.uniform([0.72, 0.50, 0.40], [0.96, 0.80, 0.70]).round(3).tolist()
        sc["pedestal"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0.0, pedestal_top * 0.5, 0.2]).scale([0.48, pedestal_top * 0.5, 0.48]),
            "bsdf": {"type": "roughplastic", "alpha": 0.25, "diffuse_reflectance": {"type": "rgb", "value": rand_rgb(0.14, 0.35)}},
        }
        sc["head_bust"] = {
            "type": "obj",
            "filename": str(mesh_dir / bust_name),
            "to_world": mi.ScalarTransform4f().translate([0.0, pedestal_top, 0.2]).rotate([0, 1, 0], yaw).scale(scale_h),
            "bsdf": {
                "type": "blendbsdf",
                "weight": float(rng.uniform(0.45, 0.65)),
                "bsdf_0": {
                    "type": "roughdielectric",
                    "int_ior": 1.38,
                    "ext_ior": 1.0,
                    "alpha": float(rng.uniform(0.18, 0.32)),
                    "specular_transmittance": {"type": "rgb", "value": skin_tone},
                },
                "bsdf_1": {
                    "type": "roughplastic",
                    "int_ior": 1.38,
                    "alpha": float(rng.uniform(0.20, 0.35)),
                    "diffuse_reflectance": {"type": "rgb", "value": skin_tone},
                },
            },
            "interior": {
                "type": "homogeneous",
                "scale": float(rng.uniform(5.0, 11.0)),
                "sigma_t": {"type": "rgb", "value": [float(rng.uniform(0.22, 0.38)), float(rng.uniform(0.48, 0.72)), float(rng.uniform(0.75, 0.98))]},
                "albedo": {"type": "rgb", "value": [float(rng.uniform(0.92, 0.98)), float(rng.uniform(0.68, 0.82)), float(rng.uniform(0.58, 0.74))]},
                "phase": {"type": "hg", "g": float(rng.uniform(0.68, 0.84))},
            },
        }
        rough_ov["head_bust"] = 0.25
        side = float(rng.choice([-1.0, 1.0]))
        key_orig = [side * float(rng.uniform(2.3, 3.1)), float(rng.uniform(2.3, 3.2)), float(rng.uniform(-1.9, -0.7))]
        fill_orig = [-side * float(rng.uniform(2.3, 3.1)), float(rng.uniform(1.6, 2.5)), float(rng.uniform(-1.9, -0.7))]
        sc["light_key"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().look_at(origin=key_orig, target=target0, up=[0, 1, 0]).scale([0.95, 0.95, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(10.0, 16.0) * rng.uniform(0.85, 1.15, 3)).round(2).tolist()}},
        }
        sc["light_fill"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().look_at(origin=fill_orig, target=target0, up=[0, 1, 0]).scale([1.1, 1.1, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(3.5, 6.0) * rng.uniform(0.85, 1.15, 3)).round(2).tolist()}},
        }
        sc["light_rim"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-1.2, float(bust_mid_y + 0.15), 1.65]).rotate([0, 1, 0], 180).scale([0.50, 0.60, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [38.0, 24.0, 15.0]}},
        }
        moving_light_name = "light_rim"
        light_sweep = np.array([2.4, float(rng.uniform(-0.2, 0.2)), 0.0])
    else:
        # Standard, SSS, caustics, glossy parallax lights (hdri_outdoor_clutter uses envmap)
        n_lights = 0 if archetype == "hdri_outdoor_clutter" else int(rng.integers(1, 3))
        for li in range(n_lights):
            lx = float(rng.uniform(-1.8, 1.8))
            ly = float(rng.uniform(3.1, 3.9)) if archetype == "volumetric_sss" else float(rng.uniform(2.5, 3.9))
            lz = float(rng.uniform(-1.2, 1.8))
            if archetype == "caustics_fireflies" and li == 0:
                lscale = 0.24
            elif archetype == "volumetric_sss" and li == 0:
                lscale = float(rng.uniform(0.32, 0.52))
            else:
                lscale = float(rng.uniform(0.45, 1.3))
            mult = 110.0 if archetype == "caustics_fireflies" and li == 0 else (35.0 if archetype == "volumetric_sss" and li == 0 else 22.0)
            rad = (mult / max(lscale, 0.25)) * rng.uniform(0.75, 1.2, 3)
            lname = f"light_{li}"
            sc[lname] = {
                "type": "sphere" if (archetype in ("caustics_fireflies", "volumetric_sss") and li == 0) else "rectangle",
                "to_world": mi.ScalarTransform4f().translate([lx, ly, lz]).rotate([1, 0, 0], 90).scale(lscale),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": rad.round(2).tolist()}},
            }
            if li == 0 and rng.random() < 0.55:
                moving_light_name = lname
                light_sweep = rng.uniform(-1.8, 1.8, size=3) * np.array([1.0, 0.2, 0.6])
        if archetype == "volumetric_sss":
            sc["sss_fill"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0.0, 3.7, -2.4]).rotate([1, 0, 0], 78).scale([1.4, 1.2, 1.0]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.5, 5.0, 6.2]}},
            }

    # Add 3-6 randomized objects (plus optional zero-overlap SSS sculpt mesh in volumetric_sss)
    sss_mesh_name = str(rng.choice(["stanford-bunny.obj", "armadillo.obj", "spot.obj"]))
    sss_mesh_path = Path("assets/train_meshes").resolve() / sss_mesh_name
    if archetype == "volumetric_sss" and sss_mesh_path.exists() and rng.random() < 0.85:
        alpha_m = float(rng.uniform(0.08, 0.22))
        sc["sss_sculpt"] = {
            "type": "obj",
            "filename": str(sss_mesh_path),
            "to_world": mi.ScalarTransform4f().translate([0.0, 0.02, 0.25]).rotate([0, 1, 0], float(rng.uniform(-55, 55))).scale(float(rng.uniform(1.25, 1.65))),
            "bsdf": {"type": "roughdielectric", "int_ior": 1.35, "ext_ior": 1.0, "alpha": alpha_m},
            "interior": {
                "type": "homogeneous",
                "scale": float(rng.uniform(6.0, 13.0)),
                "sigma_t": {"type": "rgb", "value": rand_rgb(0.35, 0.95)},
                "albedo": {"type": "rgb", "value": rand_rgb(0.65, 0.96)},
                "phase": {"type": "hg", "g": float(rng.uniform(0.45, 0.75))},
            },
        }
        rough_ov["sss_sculpt"] = alpha_m

    n_objs = 1 if archetype == "facial_sss_portrait" else int(rng.integers(3, 6))
    for oi in range(n_objs):
        oname = f"obj_{oi}"
        kind = rng.choice(["cube", "sphere", "cylinder"], p=[0.42, 0.42, 0.16])
        if archetype == "facial_sss_portrait":
            ox = float(rng.choice([-1.75, 1.75]))
            oz = float(rng.uniform(0.9, 1.9))
        else:
            ox = float(rng.uniform(-2.0, 2.0))
            oz = float(rng.uniform(0.4, 2.0) if archetype == "frosted_translucency" else rng.uniform(-1.3, 1.9))
            if ("sss_sculpt" in sc or "hdri_sculpt" in sc) and (ox * ox + (oz - 0.15) ** 2) < 1.35:
                ox = float(np.sign(ox if abs(ox) > 0.1 else 1.0) * rng.uniform(1.15, 2.1))
        rad = float(rng.uniform(0.28, 0.60))
        interior = None

        if archetype == "volumetric_sss":
            alpha_s = float(rng.uniform(0.08, 0.24))
            bsdf = {"type": "roughdielectric", "int_ior": 1.36, "ext_ior": 1.0, "alpha": alpha_s}
            interior = {
                "type": "homogeneous",
                "scale": float(rng.uniform(6.0, 14.0)),
                "sigma_t": {"type": "rgb", "value": rand_rgb(0.3, 0.95)},
                "albedo": {"type": "rgb", "value": rand_rgb(0.65, 0.96)},
                "phase": {"type": "hg", "g": float(rng.uniform(0.4, 0.75))},
            }
            rough_ov[oname] = alpha_s
            kind = "sphere" if rng.random() < 0.7 else "cube"
        elif archetype == "caustics_fireflies" and oi < 2:
            ior = float(round(1.46 + 0.06 * oi + rng.uniform(0.0, 0.04), 4))
            bsdf = {"type": "dielectric", "int_ior": ior, "ext_ior": 1.0}
            rough_ov[oname] = 0.0
        elif archetype == "glossy_parallax":
            a = float(rng.uniform(0.02, 0.35))
            bsdf = {"type": "roughconductor", "distribution": "ggx", "alpha": a, "specular_reflectance": {"type": "rgb", "value": rand_rgb(0.6, 0.96)}}
            rough_ov[oname] = a
        else:
            mat_choice = rng.choice(["diffuse", "bitmap", "principled", "roughplastic", "roughconductor"], p=[0.24, 0.24, 0.22, 0.16, 0.14])
            if mat_choice == "diffuse":
                bsdf = {"type": "diffuse", "reflectance": {"type": "rgb", "value": rand_rgb(0.18, 0.88)}}
                rough_ov[oname] = 1.0
            elif mat_choice == "bitmap":
                bsdf = rand_bitmap_bsdf(1.5, 5.0)
                rough_ov[oname] = 1.0
            elif mat_choice == "principled":
                a = float(rng.uniform(0.10, 0.45))
                bsdf = {
                    "type": "principled",
                    "base_color": {"type": "rgb", "value": rand_rgb(0.20, 0.88)},
                    "roughness": a,
                    "metallic": float(rng.uniform(0.0, 0.5)),
                    "clearcoat": float(rng.uniform(0.0, 0.9)),
                }
                rough_ov[oname] = a
            elif mat_choice == "roughplastic":
                a = float(rng.uniform(0.06, 0.32))
                bsdf = {"type": "roughplastic", "alpha": a, "diffuse_reflectance": {"type": "rgb", "value": rand_rgb(0.18, 0.86)}}
                rough_ov[oname] = a
            else:
                a = float(rng.uniform(0.04, 0.28))
                bsdf = {"type": "roughconductor", "distribution": "ggx", "alpha": a, "specular_reflectance": {"type": "rgb", "value": rand_rgb(0.6, 0.95)}}
                rough_ov[oname] = a

        if kind == "cylinder":
            h_cyl = float(rng.uniform(0.8, 2.0))
            sc[oname] = {"type": "cylinder", "p0": [ox, 0.0, oz], "p1": [ox, h_cyl, oz], "radius": rad * 0.6, "bsdf": bsdf}
        elif kind == "sphere":
            oy = rad if rng.random() < 0.75 else float(rng.uniform(rad, 1.5))
            entry = {"type": "sphere", "to_world": mi.ScalarTransform4f().translate([ox, oy, oz]).scale(rad), "bsdf": bsdf}
            if interior is not None:
                entry["interior"] = interior
            sc[oname] = entry
        else:
            sy = float(rng.uniform(0.3, 0.85))
            entry = {
                "type": "cube",
                "to_world": mi.ScalarTransform4f().translate([ox, sy, oz]).rotate([0, 1, 0], float(rng.uniform(0, 90))).scale([rad, sy, rad]),
                "bsdf": bsdf,
            }
            if interior is not None:
                entry["interior"] = interior
            sc[oname] = entry

        if kind != "cylinder" and rng.random() < 0.45:
            vx = float(rng.uniform(-1.05, 1.05))
            vy = float(rng.uniform(0.0, 0.45))
            vz = float(rng.uniform(-0.45, 0.45))
            moving_objs[oname] = np.array([vx, vy, vz])

    # Foreground occluder pillars / thin vertical slats (35% of pbr_textured / hdri_outdoor_clutter)
    if archetype in ("pbr_textured", "hdri_outdoor_clutter") and rng.random() < 0.35:
        if rng.random() < 0.5:
            # Foreground narrow disocclusion pillar(s)
            for pi in range(int(rng.integers(1, 3))):
                px = float(rng.uniform(-1.3, 1.3))
                pz = float(rng.uniform(-1.6, -0.9))
                sc[f"fg_pillar_{pi}"] = {
                    "type": "cube",
                    "to_world": mi.ScalarTransform4f().translate([px, 1.4, pz]).scale([0.16, 1.4, 0.16]),
                    "bsdf": rand_bitmap_bsdf(2.0, 5.0),
                }
        else:
            # Thin sub-pixel metallic lattice slats
            for si in range(5):
                sx = -0.8 + si * 0.4 + float(rng.uniform(-0.05, 0.05))
                sc[f"fg_slat_{si}"] = {
                    "type": "cube",
                    "to_world": mi.ScalarTransform4f().translate([sx, 1.35, -1.05]).scale([0.025, 1.35, 0.045]),
                    "bsdf": {"type": "roughconductor", "alpha": 0.16, "specular_reflectance": {"type": "rgb", "value": rand_rgb(0.7, 0.94)}},
                }

    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    if moving_light_name:
        anim.register_shape(moving_light_name)
    for oname in moving_objs:
        anim.register_shape(oname)

    static_cam = bool(rng.random() < 0.18 and moving_light_name is not None)
    speed_tier = "static" if static_cam else _sample_speed_tier(rng)
    cam_profile, cam_curve_fn = ("static", lambda u: 0.0) if static_cam else _sample_motion_curve(rng)
    dyn_profile, dyn_curve_fn = _sample_motion_curve(rng)

    d_theta = d_r = d_y = arc_r = arc_y = 0.0
    d_tgt = np.zeros(3)
    if not static_cam:
        is_portrait = archetype == "facial_sss_portrait"
        is_outdoor = archetype == "hdri_outdoor_clutter"
        sign = float(rng.choice([-1.0, 1.0]))
        if speed_tier == "slow":
            d_theta = sign * float(rng.uniform(0.08, 0.28))
            d_r = float(rng.uniform(-0.25, 0.25))
            d_y = float(rng.uniform(-0.15, 0.15))
            arc_r = float(rng.uniform(-0.15, 0.15))
            arc_y = float(rng.uniform(-0.08, 0.08))
            d_tgt = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)])
        elif speed_tier == "medium":
            d_theta = sign * float(rng.uniform(0.35, 0.80))
            d_r = float(rng.uniform(-0.65, 0.65))
            d_y = float(rng.uniform(-0.35, 0.35))
            arc_r = float(rng.uniform(-0.40, 0.40))
            arc_y = float(rng.uniform(-0.20, 0.20))
            d_tgt = np.array([rng.uniform(-0.18, 0.18), rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10)])
        elif speed_tier == "fast":
            cam_theta0 = -sign * float(rng.uniform(0.28, 0.58 if is_portrait else 0.72))
            d_theta = sign * float(rng.uniform(0.75, 1.15 if is_portrait else 1.45))
            if not (is_portrait or is_outdoor):
                cam_r = min(cam_r, 4.05)
            d_r = float(rng.uniform(-0.85, 0.85))
            d_y = float(rng.uniform(-0.50, 0.50))
            arc_r = float(rng.uniform(-0.45, 0.45))
            arc_y = float(rng.uniform(-0.25, 0.25))
            tx = 0.16 if is_portrait else 0.30
            d_tgt = np.array([rng.uniform(-tx, tx), rng.uniform(-0.15, 0.15), rng.uniform(-0.12, 0.12)])
        else:  # whip_fast
            max_th0 = 0.65 if is_portrait else (1.05 if is_outdoor else 0.84)
            max_dth = 1.35 if is_portrait else (2.20 if is_outdoor else 1.72)
            cam_theta0 = -sign * float(rng.uniform(0.38, max_th0))
            d_theta = sign * float(rng.uniform(1.00, max_dth))
            if not (is_portrait or is_outdoor):
                cam_r = min(cam_r, 3.95)
            d_r = float(rng.uniform(-1.05, 1.05))
            d_y = float(rng.uniform(-0.65, 0.65))
            arc_r = float(rng.uniform(-0.55, 0.55))
            arc_y = float(rng.uniform(-0.30, 0.30))
            tx = 0.18 if is_portrait else 0.42
            d_tgt = np.array([rng.uniform(-tx, tx), rng.uniform(-0.18, 0.18), rng.uniform(-0.15, 0.15)])

    moving_hair = archetype == "hair_strands" and rng.random() < 0.65
    hair_cp0 = None
    hair_y_top = 0.0
    hair_y_span = 1.0
    hair_amp_x = float(rng.uniform(0.18, 0.42))
    hair_amp_z = float(rng.uniform(0.10, 0.26))
    hair_freq1 = float(rng.uniform(0.85, 1.45))
    hair_freq2 = float(rng.uniform(1.90, 2.75))
    hair_drift = float(rng.uniform(0.30, 0.75)) * float(rng.choice([-1.0, 1.0]))
    hair_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    hair_phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
    if moving_hair:
        hair_cp0 = np.array(anim.params["hair_tuft.control_points"], dtype=np.float32).reshape(-1, 4).copy()
        hair_y_top = float(hair_cp0[:, 1].max())
        hair_y_span = max(hair_y_top - float(hair_cp0[:, 1].min()), 1e-4)

    def _hair_disp(y: np.ndarray, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        u = frame_idx / max(num_frames - 1, 1)
        s = np.clip((hair_y_top - y) / hair_y_span, 0.0, 1.0)
        amp = s ** 1.6
        env = 0.45 + 0.75 * u
        dx = hair_amp_x * amp * env * (
            np.sin(2.0 * np.pi * hair_freq1 * u + 2.2 * s + hair_phase)
            + 0.45 * np.sin(2.0 * np.pi * hair_freq2 * u + 1.4 * s + hair_phase2)
            + hair_drift * u
        )
        dz = hair_amp_z * amp * (
            (np.cos(hair_phase) - np.cos(2.0 * np.pi * hair_freq1 * 0.83 * u + 2.0 * s + hair_phase))
            + 0.35 * hair_drift * u
        )
        return dx, dz

    def update_fn(_sc, params, t: int):
        # SequenceRenderer calls update() on this traversal. Mitsuba keeps
        # pending changes per traversal, so editing another one may leave the
        # acceleration structure at its old pose while flow follows the new one.
        # Version 1 is reserved for replaying the original render archives.
        if motion_version == 2:
            anim.params = params
        u = t / max(num_frames - 1, 1)
        s_cam = 0.0 if static_cam else cam_curve_fn(u)
        s_dyn = dyn_curve_fn(u)
        arc_cam = np.sin(np.pi * s_cam)
        arc_dyn = np.sin(np.pi * s_dyn)
        th = cam_theta0 + d_theta * s_cam
        rr = cam_r + d_r * s_cam + arc_r * arc_cam
        ox = rr * np.sin(th)
        oz = -rr * np.cos(th)
        cy = cam_y0 + d_y * s_cam + arc_y * arc_cam
        if archetype != "hdri_outdoor_clutter":
            ox = float(np.clip(ox, -3.35, 3.35))
            oz = float(np.clip(oz, -5.30, -1.60))
        cy = float(np.clip(cy, 0.55, 3.30))
        tgt = [
            float(target0[0] + d_tgt[0] * (s_cam - 0.5)),
            float(target0[1] + d_tgt[1] * (s_cam - 0.5)),
            float(target0[2] + d_tgt[2] * (s_cam - 0.5)),
        ]
        anim.set_camera(origin=[ox, cy, oz], target=tgt)
        if moving_hair and hair_cp0 is not None:
            dx, dz = _hair_disp(hair_cp0[:, 1], t)
            cp_t = hair_cp0.copy()
            cp_t[:, 0] += dx.astype(np.float32)
            cp_t[:, 2] += dz.astype(np.float32)
            params["hair_tuft.control_points"] = mi.Float(cp_t.reshape(-1))
        mats: dict[str, np.ndarray] = {}
        if moving_light_name:
            mats[moving_light_name] = anim.apply_delta(
                moving_light_name, mi.ScalarTransform4f().translate((light_sweep * s_dyn).tolist())
            )
        for oname, vel in moving_objs.items():
            delta_pos = np.array([vel[0] * s_dyn, abs(vel[1]) * arc_dyn, vel[2] * s_dyn + 0.25 * vel[0] * arc_dyn])
            mats[oname] = anim.apply_delta(
                oname,
                mi.ScalarTransform4f().translate(delta_pos.tolist()),
            )
        return mats

    custom_prev_pos_fn = None
    if moving_hair:
        def custom_prev_pos_fn(t: int, gb: dict, _prev_gb: dict) -> dict[str, np.ndarray]:
            pos_w = gb["pos_w"].astype(np.float64)
            dx_t, dz_t = _hair_disp(pos_w[..., 1], t)
            dx_p, dz_p = _hair_disp(pos_w[..., 1], t - 1)
            prev_pts = pos_w.copy()
            prev_pts[..., 0] += (dx_p - dx_t)
            prev_pts[..., 2] += (dz_p - dz_t)
            return {"hair_tuft": prev_pts}

    return scene, update_fn, rough_ov, {
        "seed": seed,
        "archetype": archetype,
        "static_cam": static_cam,
        "cam_speed_tier": speed_tier,
        "cam_motion_profile": cam_profile,
        "dyn_motion_profile": dyn_profile,
        "has_moving_light": moving_light_name is not None,
        "motion_version": motion_version,
        "moving_hair": moving_hair,
        "custom_prev_pos_fn": custom_prev_pos_fn,
    }
