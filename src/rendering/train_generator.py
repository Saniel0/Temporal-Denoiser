"""Scaled RTX 3090-ready procedural + real-asset training sequence generator across 9 optical archetypes."""
from __future__ import annotations

from pathlib import Path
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
]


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


def build_random_training_scene(
    seed: int,
    width: int = 256,
    height: int = 256,
    num_frames: int = 16,
    archetype: str | None = None,
):
    """Create a randomized PBR/volumetric/hair/SSS training sequence across 8 optical archetypes."""
    ensure_mitsuba_variant()
    rng = np.random.default_rng(seed)
    tex_paths = ensure_procedural_textures()

    if archetype is None:
        archetype = TRAIN_ARCHETYPES[seed % len(TRAIN_ARCHETYPES)]
    if archetype not in TRAIN_ARCHETYPES:
        raise ValueError(f"Unknown archetype {archetype!r}; choose from {TRAIN_ARCHETYPES}")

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
    if archetype == "glossy_parallax":
        floor_bsdf = {
            "type": "roughconductor",
            "distribution": "ggx",
            "alpha": float(rng.uniform(0.03, 0.14)),
            "specular_reflectance": {"type": "rgb", "value": rand_rgb(0.75, 0.94)},
        }
    elif rng.random() < 0.55:
        floor_bsdf = rand_bitmap_bsdf(3.0, 10.0, rough=float(rng.uniform(0.08, 0.35)) if rng.random() < 0.4 else None)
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
            "sampler": {"type": "independent", "sample_count": 4},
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
    rough_ov: dict[str, float] = {}
    moving_light_name: str | None = None
    light_sweep = np.zeros(3)

    # Archetype-specific scene setup
    if archetype == "baffled_gi":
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
        lps_dir = Path("assets/scenes/lpshead").resolve()
        yaw = float(rng.uniform(-25.0, 25.0))
        scale_h = float(rng.uniform(0.24, 0.33))
        hy = float(rng.uniform(1.15, 1.50))
        sc["head_bust"] = {
            "type": "obj",
            "filename": str(lps_dir / "lpshead.obj"),
            "to_world": mi.ScalarTransform4f().translate([0.0, hy, 0.2]).rotate([0, 1, 0], 180.0 + yaw).scale(scale_h),
            "bsdf": {
                "type": "normalmap",
                "normalmap": {
                    "type": "bitmap",
                    "filename": str(lps_dir / "Infinite-Level_02_Tangent_SmoothUV.jpg"),
                    "raw": True,
                },
                "nested": {
                    "type": "blendbsdf",
                    "weight": float(rng.uniform(0.45, 0.65)),
                    "bsdf_0": {
                        "type": "roughdielectric",
                        "int_ior": 1.38,
                        "ext_ior": 1.0,
                        "alpha": float(rng.uniform(0.18, 0.32)),
                        "specular_transmittance": {
                            "type": "bitmap",
                            "filename": str(lps_dir / "Map-COL.jpg"),
                        },
                    },
                    "bsdf_1": {
                        "type": "roughplastic",
                        "int_ior": 1.38,
                        "alpha": float(rng.uniform(0.20, 0.35)),
                        "diffuse_reflectance": {
                            "type": "bitmap",
                            "filename": str(lps_dir / "Map-COL.jpg"),
                        },
                    },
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
        sc["light_key"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([float(rng.uniform(-2.6, 2.6)), float(rng.uniform(2.0, 3.4)), -2.6]).rotate([1, 0, 0], 55).scale([1.4, 1.4, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(6.0, 10.0) * rng.uniform(0.85, 1.15, 3)).round(2).tolist()}},
        }
        sc["light_fill"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([float(rng.uniform(-2.6, 2.6)), 1.8, -2.5]).rotate([1, 0, 0], 25).scale([1.8, 1.8, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (rng.uniform(2.0, 3.8) * rng.uniform(0.85, 1.15, 3)).round(2).tolist()}},
        }
        sc["light_rim"] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([-1.3, 1.5, 1.85]).rotate([0, 1, 0], 180).scale([0.55, 0.65, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [38.0, 24.0, 15.0]}},
        }
        moving_light_name = "light_rim"
        light_sweep = np.array([2.6, float(rng.uniform(-0.2, 0.2)), 0.0])
    else:
        # Standard, SSS, caustics, or glossy parallax lights
        n_lights = int(rng.integers(1, 3))
        for li in range(n_lights):
            lx = float(rng.uniform(-1.8, 1.8))
            ly = float(rng.uniform(2.5, 3.9))
            lz = float(rng.uniform(-1.2, 1.8))
            lscale = 0.24 if archetype == "caustics_fireflies" and li == 0 else float(rng.uniform(0.45, 1.3))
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

    # Add 3-6 randomized objects (plus optional Dragon mesh in SSS / PBR)
    dragon_mesh = Path("assets/scenes/dragon/dragon/models/Mesh008.obj").resolve()
    if archetype == "volumetric_sss" and dragon_mesh.exists() and rng.random() < 0.6:
        sc["sss_dragon"] = {
            "type": "obj",
            "filename": str(dragon_mesh),
            "to_world": mi.ScalarTransform4f().translate([0.0, 0.02, 0.25]).rotate([0, 1, 0], float(rng.uniform(-40, 40))).scale(0.08),
            "bsdf": {"type": "roughdielectric", "int_ior": 1.35, "ext_ior": 1.0, "alpha": float(rng.uniform(0.08, 0.22))},
            "interior": {
                "type": "homogeneous",
                "scale": float(rng.uniform(6.0, 13.0)),
                "sigma_t": {"type": "rgb", "value": rand_rgb(0.35, 0.95)},
                "albedo": {"type": "rgb", "value": rand_rgb(0.65, 0.96)},
                "phase": {"type": "hg", "g": float(rng.uniform(0.45, 0.75))},
            },
        }
        rough_ov["sss_dragon"] = 0.14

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
            bsdf = {"type": "dielectric", "int_ior": 1.52, "ext_ior": 1.0}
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
            moving_objs[oname] = rng.uniform(-1.3, 1.3, size=3) * np.array([1.0, 0.25, 0.4])

    scene = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(scene))
    if moving_light_name:
        anim.register_shape(moving_light_name)
    for oname in moving_objs:
        anim.register_shape(oname)

    static_cam = bool(rng.random() < 0.25 and moving_light_name is not None)
    d_theta = 0.0 if static_cam else float(rng.uniform(-0.70, 0.70))
    d_r = 0.0 if static_cam else float(rng.uniform(-0.6, 0.6))
    d_y = 0.0 if static_cam else float(rng.uniform(-0.3, 0.3))

    moving_hair = archetype == "hair_strands" and rng.random() < 0.65
    hair_cp0 = None
    hair_y_top = 0.0
    hair_y_span = 1.0
    hair_amp_x = float(rng.uniform(0.22, 0.50))
    hair_amp_z = float(rng.uniform(0.12, 0.30))
    hair_freq = float(rng.uniform(1.0, 2.0))
    hair_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    if moving_hair:
        hair_cp0 = np.array(anim.params["hair_tuft.control_points"], dtype=np.float32).reshape(-1, 4).copy()
        hair_y_top = float(hair_cp0[:, 1].max())
        hair_y_span = max(hair_y_top - float(hair_cp0[:, 1].min()), 1e-4)

    def _hair_disp(y: np.ndarray, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        u = frame_idx / max(num_frames - 1, 1)
        s = np.clip((hair_y_top - y) / hair_y_span, 0.0, 1.0)
        amp = s ** 1.6
        dx = hair_amp_x * amp * np.sin(2.0 * np.pi * hair_freq * u + 2.2 * s + hair_phase)
        dz = hair_amp_z * amp * (np.cos(hair_phase) - np.cos(2.0 * np.pi * hair_freq * u + 2.2 * s + hair_phase))
        return dx, dz

    def update_fn(_sc, params, t: int):
        u = t / max(num_frames - 1, 1)
        th = cam_theta0 + d_theta * u
        rr = cam_r + d_r * u
        cy = max(0.55, min(3.3, cam_y0 + d_y * u))
        anim.set_camera(origin=[rr * np.sin(th), cy, -rr * np.cos(th)], target=target0)
        if moving_hair and hair_cp0 is not None:
            dx, dz = _hair_disp(hair_cp0[:, 1], t)
            cp_t = hair_cp0.copy()
            cp_t[:, 0] += dx.astype(np.float32)
            cp_t[:, 2] += dz.astype(np.float32)
            params["hair_tuft.control_points"] = mi.Float(cp_t.reshape(-1))
        mats: dict[str, np.ndarray] = {}
        if moving_light_name:
            mats[moving_light_name] = anim.apply_delta(
                moving_light_name, mi.ScalarTransform4f().translate((light_sweep * u).tolist())
            )
        for oname, vel in moving_objs.items():
            mats[oname] = anim.apply_delta(
                oname, mi.ScalarTransform4f().translate((vel * u).tolist())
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
        "has_moving_light": moving_light_name is not None,
        "moving_hair": moving_hair,
        "custom_prev_pos_fn": custom_prev_pos_fn,
    }
