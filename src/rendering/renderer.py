"""Mitsuba 3 Metal GPU sequence renderer with analytical motion vectors and G-buffers."""
from __future__ import annotations

from concurrent.futures import Executor, Future
import json
import os
import time
from pathlib import Path
from typing import Callable

import drjit as dr
import mitsuba as mi
import numpy as np

ALBEDO_GUIDE_VERSION = 2

def ensure_mitsuba_variant() -> str:
    """Select the fastest available Mitsuba 3 variant (CUDA GPU -> Metal GPU -> LLVM -> Scalar)."""
    try:
        current = mi.variant()
        if current is not None:
            return current
    except Exception:
        pass
    mi.set_variant("cuda_ad_rgb", "metal_ad_rgb", "llvm_ad_rgb", "scalar_rgb")
    return mi.variant()


def build_shape_lookup(scene: mi.Scene, roughness_overrides: dict[str, float] | None = None):
    """Map Mitsuba internal uint32 shape pointers to compact IDs (1..N) and roughness."""
    uid_to_compact: dict[int, int] = {}
    uid_to_name: dict[int, str] = {}
    compact_to_roughness: dict[int, float] = {0: 1.0}
    roughness_overrides = roughness_overrides or {}

    for idx, shape in enumerate(scene.shapes(), start=1):
        ptr = mi.ShapePtr(shape)
        uid = int(np.array(dr.reinterpret_array(mi.UInt32, ptr))[0])
        name = shape.id() or f"shape_{idx}"
        uid_to_compact[uid] = idx
        uid_to_name[uid] = name

        # Infer default roughness from BSDF string/type when not explicitly overridden
        if name in roughness_overrides:
            rough = float(roughness_overrides[name])
        else:
            bsdf = shape.bsdf()
            bstr = str(bsdf) if bsdf is not None else ""
            if "RoughDielectric" in bstr:
                rough = 0.25
            elif "RoughConductor" in bstr or "RoughPlastic" in bstr:
                rough = 0.15
            elif "Principled" in bstr:
                rough = 0.30
            elif "Hair" in bstr:
                rough = 0.20
            elif "Dielectric" in bstr or "SmoothConductor" in bstr or "Conductor[" in bstr:
                rough = 0.02
            else:
                rough = 1.0
        compact_to_roughness[idx] = rough

    return uid_to_compact, uid_to_name, compact_to_roughness


def make_test_sensor(width: int, height: int, fov: float, origin, target, up=(0.0, 1.0, 0.0)):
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


def multijitter_reference_sensor(source):
    """Match the current test camera, including its fog medium and reconstruction filter."""
    if source.sampler().class_name() == "MultijitterSampler":
        return source
    return camera_with_sampler(source, {"type": "multijitter", "sample_count": 256})


def camera_with_sampler(source, sampler):
    """Preserve the animated perspective camera, film and medium when changing samplers."""
    if source.class_name() != "PerspectiveCamera":
        raise ValueError(f"Unsupported test camera {source.class_name()}")
    p = mi.traverse(source)
    def scalar(key):
        return float(np.asarray(p[key]).item())
    camera = {
        "type": "perspective", "film": source.film(),
        "sampler": sampler,
        "to_world": mi.ScalarTransform4f(np.asarray(source.world_transform().matrix).reshape(4, 4)),
        "fov": scalar("x_fov"), "fov_axis": "x", "near_clip": scalar("near_clip"),
        "far_clip": scalar("far_clip"), "principal_point_offset_x": scalar("principal_point_offset_x"),
        "principal_point_offset_y": scalar("principal_point_offset_y"), "shutter_open": source.shutter_open(),
        "shutter_close": source.shutter_open() + source.shutter_open_time(),
    }
    if source.get_medium() is not None:
        camera["medium"] = source.get_medium()
    return mi.load_dict(camera)


def render_reference_frame(scene, width: int, height: int, spp: int, seed: int,
                           qmc_reference: bool = False) -> np.ndarray:
    """Accumulate the original independently seeded chunks in linear float32."""
    if spp <= 0:
        raise ValueError("Reference SPP must be positive")
    acc = np.zeros((height, width, 3), dtype=np.float32)
    sensor = multijitter_reference_sensor(scene.sensors()[0]) if qmc_reference else scene.sensors()[0]
    for i, start in enumerate(range(0, spp, 256)):
        count = min(256, spp - start)
        img = mi.render(scene, sensor=sensor, spp=count, seed=seed + i * 97)
        arr = np.maximum(np.nan_to_num(np.array(img, dtype=np.float32), 0.0, 0.0, 0.0), 0.0)
        acc += arr * float(count)
    return np.clip(acc / float(spp), 0.0, 65504.0).astype(np.float16)


def get_camera_matrices(scene: mi.Scene) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (c2w [4,4], w2c [4,4], x_fov_deg) for the primary sensor."""
    sensor = scene.sensors()[0]
    c2w = np.array(sensor.world_transform().matrix, dtype=np.float64).reshape(4, 4)
    w2c = np.linalg.inv(c2w)
    params = mi.traverse(sensor)
    x_fov = float(np.array(params["x_fov"]).reshape(-1)[0])
    return c2w, w2c, x_fov


def project_world_points(
    points_w: np.ndarray,
    w2c: np.ndarray,
    x_fov_deg: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world-space points [N, 3] to Mitsuba pixel coordinates (x_px, y_px, z_cam).

    Mitsuba 3 perspective camera local convention: +Z forward, +X left, +Y up.
    Pixel (0, 0) center is at (0.5, 0.5), corresponding to (+tan_x, +tan_y) in camera space.
    """
    tan_half_x = np.tan(np.deg2rad(x_fov_deg) * 0.5)
    tan_half_y = tan_half_x * (height / width)

    ones = np.ones((points_w.shape[0], 1), dtype=np.float64)
    p_h = np.concatenate([points_w.astype(np.float64), ones], axis=1)
    p_cam = (w2c @ p_h.T).T
    z = p_cam[:, 2]
    safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
    x_ndc = p_cam[:, 0] / (safe_z * tan_half_x)
    y_ndc = p_cam[:, 1] / (safe_z * tan_half_y)

    x_px = (0.5 - 0.5 * x_ndc) * width
    y_px = (0.5 - 0.5 * y_ndc) * height
    return x_px, y_px, z


def compute_disocclusion_mask(
    x_prev: np.ndarray,
    y_prev: np.ndarray,
    z_prev_expected: np.ndarray,
    n_t: np.ndarray,
    inst_t: np.ndarray,
    valid_t: np.ndarray,
    prev_depth: np.ndarray,
    prev_normal: np.ndarray,
    prev_inst: np.ndarray,
    obj_rot_mats: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute exact analytical disocclusion mask [H, W] bool from t to t-1."""
    H, W = inst_t.shape
    # Check screen bounds (allow slight half-pixel margin inside [0, W-1])
    in_bounds = (
        (x_prev >= 0.5)
        & (x_prev <= W - 0.5)
        & (y_prev >= 0.5)
        & (y_prev <= H - 0.5)
        & (z_prev_expected > 1e-4)
    )

    # Pixel-center coordinate in t-1
    cx = np.clip(np.round(x_prev - 0.5).astype(np.int32), 0, W - 1)
    cy = np.clip(np.round(y_prev - 0.5).astype(np.int32), 0, H - 1)

    # Check 2x2 neighborhood around (x_prev - 0.5, y_prev - 0.5) for instance match
    x0 = np.clip(np.floor(x_prev - 0.5).astype(np.int32), 0, W - 1)
    y0 = np.clip(np.floor(y_prev - 0.5).astype(np.int32), 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)

    inst_match = (
        (prev_inst[y0, x0] == inst_t)
        | (prev_inst[y0, x1] == inst_t)
        | (prev_inst[y1, x0] == inst_t)
        | (prev_inst[y1, x1] == inst_t)
    )

    # Compare expected reprojected Z against min/closest depth in 2x2 neighborhood
    d_neigh = np.stack(
        [prev_depth[y0, x0], prev_depth[y0, x1], prev_depth[y1, x0], prev_depth[y1, x1]],
        axis=0,
    )
    rel_depth_err = np.min(np.abs(d_neigh - z_prev_expected[None, ...]), axis=0) / np.maximum(
        z_prev_expected, 1e-3
    )
    depth_ok = rel_depth_err < 0.05

    # Normal agreement (rotate n_t back to t-1 frame if object rotated)
    n_expected_prev = n_t.copy()
    if obj_rot_mats:
        for cid, rot in obj_rot_mats.items():
            mask_c = inst_t == cid
            if np.any(mask_c):
                n_expected_prev[mask_c] = (rot @ n_t[mask_c].T).T

    n_prev_nn = prev_normal[cy, cx]
    normal_dot = np.sum(n_expected_prev * n_prev_nn, axis=-1)
    normal_ok = (normal_dot > 0.85) | (~valid_t)

    valid_reproj = in_bounds & ((~valid_t) | (inst_match & depth_ok & normal_ok))
    return (~valid_reproj).astype(bool)


class RigidAnimator:
    """Applies rigid 4x4 delta transforms uniformly to analytic (to_world) and Mesh shapes."""

    def __init__(self, params: mi.SceneParameters):
        self.params = params
        self._init_to_world: dict[str, mi.ScalarTransform4f] = {}
        self._init_verts: dict[str, np.ndarray] = {}
        self._init_norms: dict[str, np.ndarray] = {}
        self._sensor_key: str | None = None
        for k in params.keys():
            if k.endswith(".to_world") and f"{k[:-9]}.x_fov" in params:
                self._sensor_key = k

    def set_camera(self, origin, target, up=(0.0, 1.0, 0.0)) -> None:
        if self._sensor_key is None:
            raise RuntimeError("Could not locate sensor .to_world parameter")
        self.params[self._sensor_key] = mi.ScalarTransform4f().look_at(
            origin=list(origin), target=list(target), up=list(up)
        )

    def register_shape(self, name: str) -> None:
        if f"{name}.to_world" in self.params:
            self._init_to_world[name] = mi.ScalarTransform4f(
                np.array(self.params[f"{name}.to_world"].matrix, dtype=np.float64).reshape(4, 4)
            )
        elif f"{name}.vertex_positions" in self.params:
            v = np.array(self.params[f"{name}.vertex_positions"], dtype=np.float64).reshape(-1, 3)
            self._init_verts[name] = v.copy()
            if f"{name}.vertex_normals" in self.params:
                n = np.array(self.params[f"{name}.vertex_normals"], dtype=np.float64).reshape(-1, 3)
                self._init_norms[name] = n.copy()
        else:
            raise KeyError(f"Shape {name!r} has neither .to_world nor .vertex_positions")

    def apply_delta(self, name: str, delta_tf: mi.ScalarTransform4f) -> np.ndarray:
        """Apply delta transform relative to initial scene pose; return 4x4 matrix."""
        if name not in self._init_to_world and name not in self._init_verts:
            self.register_shape(name)
        dmat = np.array(delta_tf.matrix, dtype=np.float64).reshape(4, 4)
        if name in self._init_to_world:
            self.params[f"{name}.to_world"] = delta_tf @ self._init_to_world[name]
        else:
            v0 = self._init_verts[name]
            vh = np.concatenate([v0, np.ones((v0.shape[0], 1), dtype=np.float64)], axis=1)
            vt = (dmat @ vh.T).T[:, :3].astype(np.float32)
            self.params[f"{name}.vertex_positions"] = mi.Float(vt.reshape(-1))
            if name in self._init_norms:
                n0 = self._init_norms[name]
                rot = np.linalg.inv(dmat[:3, :3]).T
                nt = (rot @ n0.T).T
                norms = np.linalg.norm(nt, axis=1, keepdims=True)
                nt = (nt / np.maximum(norms, 1e-8)).astype(np.float32)
                self.params[f"{name}.vertex_normals"] = mi.Float(nt.reshape(-1))
        return dmat


class SequenceRenderer:
    """Renders multi-frame path-traced HDR sequences + G-buffers + exact motion vectors."""

    def __init__(
        self,
        scene: mi.Scene,
        width: int,
        height: int,
        roughness_overrides: dict[str, float] | None = None,
        max_depth: int = 8,
    ):
        ensure_mitsuba_variant()
        self.scene = scene
        self.width = int(width)
        self.height = int(height)
        self.max_depth = int(max_depth)
        self.params = mi.traverse(scene)
        self.uid_to_compact, self.uid_to_name, self.compact_to_roughness = build_shape_lookup(
            scene, roughness_overrides
        )
        # Reverse map: shape name -> compact ID
        self.name_to_compact = {
            name: self.uid_to_compact[uid] for uid, name in self.uid_to_name.items()
        }
        self._base_integrator = scene.integrator()

    def _extract_gbuffers(self, compact_transforms: dict[int, np.ndarray]):
        """Trace deterministic pixel-center primary rays for noise-free G-buffers."""
        sensor = self.scene.sensors()[0]
        H, W = self.height, self.width
        yy, xx = dr.meshgrid(
            dr.arange(mi.Float, H), dr.arange(mi.Float, W), indexing="ij"
        )
        pos_sample = mi.Point2f((xx + 0.5) / W, (yy + 0.5) / H)
        ray, _ = sensor.sample_ray(0.0, 0.5, pos_sample, mi.Point2f(0.5, 0.5))
        si = self.scene.ray_intersect(ray)

        valid = np.array(si.is_valid(), dtype=bool).reshape(H, W)
        pos_w = np.nan_to_num(np.array(si.p, dtype=np.float32).T.reshape(H, W, 3), nan=0.0, posinf=0.0, neginf=0.0)
        nrm_w = np.nan_to_num(np.array(si.sh_frame.n, dtype=np.float32).T.reshape(H, W, 3), nan=0.0, posinf=0.0, neginf=0.0)
        ray_d = np.nan_to_num(np.array(ray.d, dtype=np.float32).T.reshape(H, W, 3), nan=0.0, posinf=0.0, neginf=0.0)

        # Mitsuba's generic reflectance estimate can include a view-dependent
        # highlight on a rough conductor. It has no diffuse reflection to divide out.
        bsdf = si.bsdf(ray)
        diffuse = np.asarray(mi.has_flag(bsdf.flags(), mi.BSDFFlags.DiffuseReflection), dtype=bool)
        diffuse = valid & np.broadcast_to(diffuse, (H * W,)).reshape(H, W)
        try:
            alb = np.array(bsdf.eval_diffuse_reflectance(si), dtype=np.float32).T.reshape(
                H, W, 3
            )
            alb = np.nan_to_num(alb, nan=0.0, posinf=1.0, neginf=0.0)
            alb = np.clip(alb, 0.0, 1.0)
        except Exception:
            alb = np.zeros((H, W, 3), dtype=np.float32)
        alb[~diffuse] = 0.0
        nrm_w[~valid] = 0.0
        pos_w[~valid] = 0.0

        # Shape pointers -> compact IDs & roughness
        raw_sid = np.array(dr.reinterpret_array(mi.UInt32, si.shape), dtype=np.uint32).reshape(
            H, W
        )
        inst_id = np.zeros((H, W), dtype=np.uint16)
        roughness = np.ones((H, W), dtype=np.float32)
        for uid, cid in self.uid_to_compact.items():
            mask = (raw_sid == uid) & valid
            if np.any(mask):
                inst_id[mask] = cid
                roughness[mask] = self.compact_to_roughness[cid]

        c2w, w2c, x_fov = get_camera_matrices(self.scene)
        # Linear camera-space Z depth
        ones = np.ones((H * W, 1), dtype=np.float64)
        p_cam = (w2c @ np.concatenate([pos_w.reshape(-1, 3), ones], axis=1).T).T
        depth = p_cam[:, 2].astype(np.float32).reshape(H, W)
        depth[~valid] = 1e4

        return {
            "valid": valid,
            "has_diffuse_reflection": diffuse,
            "pos_w": pos_w,
            "ray_d": ray_d,
            "normal": nrm_w,
            "albedo": alb,
            "depth": depth,
            "roughness": roughness,
            "instance_id": inst_id,
            "c2w": c2w.astype(np.float32),
            "w2c": w2c.astype(np.float32),
            "x_fov": np.float32(x_fov),
            "obj_transforms": {k: v.copy() for k, v in compact_transforms.items()},
        }

    def render_sequence(
        self,
        num_frames: int,
        reference_spp: int = 256,
        update_fn: Callable[[mi.Scene, mi.SceneParameters, int], dict[str, np.ndarray]] | None = None,
        custom_prev_pos_fn: Callable[
            [int, dict[str, np.ndarray], dict[str, np.ndarray]],
            dict[int, np.ndarray] | None,
        ] | None = None,
        base_seed: int = 42,
        include_8spp: bool = True,
        save_8spp_samples: bool = False,
        include_4spp_qmc: bool = False,
        verbose: bool = True,
        qmc_reference: bool = False,
    ) -> dict[str, np.ndarray]:
        """Render full sequence and return arrays ready for compressed NPZ serialization."""
        H, W = self.height, self.width
        T = int(num_frames)

        samples_8spp = np.zeros((T, 8, H, W, 3), dtype=np.float16) if save_8spp_samples else None
        samples_4spp = None if save_8spp_samples else np.zeros((T, 4, H, W, 3), dtype=np.float16)
        color_8spp = np.zeros((T, H, W, 3), dtype=np.float16) if (include_8spp and not save_8spp_samples) else None
        color_4spp_qmc = np.zeros((T, H, W, 3), dtype=np.float16) if include_4spp_qmc else None
        reference = np.zeros((T, H, W, 3), dtype=np.float16)
        albedo = np.zeros((T, H, W, 3), dtype=np.float16)
        normal = np.zeros((T, H, W, 3), dtype=np.float16)
        depth = np.zeros((T, H, W), dtype=np.float32)
        position = np.zeros((T, H, W, 3), dtype=np.float32)
        roughness = np.zeros((T, H, W), dtype=np.float16)
        instance_id = np.zeros((T, H, W), dtype=np.uint16)
        motion_vectors = np.zeros((T, H, W, 2), dtype=np.float32)
        disocclusion = np.zeros((T, H, W), dtype=bool)
        c2w_seq = np.zeros((T, 4, 4), dtype=np.float32)
        x_fov_val = 50.0

        yy_grid, xx_grid = np.meshgrid(
            np.arange(H, dtype=np.float64) + 0.5,
            np.arange(W, dtype=np.float64) + 0.5,
            indexing="ij",
        )

        prev_gb = None
        t0 = time.perf_counter()

        for t in range(T):
            # Apply per-frame scene animation
            raw_transforms: dict[str, np.ndarray] = {}
            if update_fn is not None:
                raw_transforms = update_fn(self.scene, self.params, t) or {}
                self.params.update()

            compact_transforms: dict[int, np.ndarray] = {}
            for name, mat in raw_transforms.items():
                if name in self.name_to_compact:
                    compact_transforms[self.name_to_compact[name]] = np.asarray(
                        mat, dtype=np.float64
                    ).reshape(4, 4)

            gb = self._extract_gbuffers(compact_transforms)
            x_fov_val = float(gb["x_fov"])
            albedo[t] = gb["albedo"].astype(np.float16)
            normal[t] = gb["normal"].astype(np.float16)
            depth[t] = gb["depth"]
            position[t] = gb["pos_w"]
            roughness[t] = gb["roughness"].astype(np.float16)
            instance_id[t] = gb["instance_id"]
            c2w_seq[t] = gb["c2w"]

            # Compute exact analytical backward motion vectors (pixel_prev - pixel_curr)
            if prev_gb is not None:
                valid = gb["valid"]
                pos_prev_w = gb["pos_w"].astype(np.float64).copy()
                # Fallback far point along ray for sky/background pixels
                cam_pos_t = gb["c2w"][:3, 3]
                miss = ~valid
                if np.any(miss):
                    pos_prev_w[miss] = cam_pos_t + 1e4 * gb["ray_d"][miss].astype(np.float64)

                obj_rot_mats: dict[int, np.ndarray] = {}
                for cid, mat_t in gb["obj_transforms"].items():
                    mat_prev = prev_gb["obj_transforms"].get(cid)
                    if mat_prev is None:
                        continue
                    rel_mat = mat_prev @ np.linalg.inv(mat_t)
                    if np.allclose(rel_mat, np.eye(4), atol=1e-6):
                        continue
                    mask_c = (gb["instance_id"] == cid) & valid
                    if np.any(mask_c):
                        pts = pos_prev_w[mask_c]
                        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
                        pos_prev_w[mask_c] = (rel_mat @ pts_h.T).T[:, :3]
                        obj_rot_mats[cid] = rel_mat[:3, :3]

                if custom_prev_pos_fn is not None:
                    override_map = custom_prev_pos_fn(t, gb, prev_gb) or {}
                    for key, prev_pts_override in override_map.items():
                        cid = self.name_to_compact.get(key) if isinstance(key, str) else int(key)
                        if cid is None:
                            continue
                        mask_c = (gb["instance_id"] == cid) & valid
                        if np.any(mask_c):
                            pos_prev_w[mask_c] = prev_pts_override[mask_c]

                x_prev, y_prev, z_prev_exp = project_world_points(
                    pos_prev_w.reshape(-1, 3),
                    prev_gb["w2c"].astype(np.float64),
                    float(prev_gb["x_fov"]),
                    W,
                    H,
                )
                x_prev = x_prev.reshape(H, W)
                y_prev = y_prev.reshape(H, W)
                z_prev_exp = z_prev_exp.reshape(H, W)

                mv_x = x_prev - xx_grid
                mv_y = y_prev - yy_grid
                mv = np.stack([mv_x, mv_y], axis=-1).astype(np.float32)
                mv = np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)
                motion_vectors[t] = mv

                disocclusion[t] = compute_disocclusion_mask(
                    x_prev,
                    y_prev,
                    z_prev_exp,
                    gb["normal"].astype(np.float64),
                    gb["instance_id"],
                    valid,
                    prev_gb["depth"].astype(np.float64),
                    prev_gb["normal"].astype(np.float64),
                    prev_gb["instance_id"],
                    obj_rot_mats=obj_rot_mats,
                )

            # Render 4 independent 1-spp passes (plus 4 more if 8-spp or full samples_8spp requested)
            s_acc = np.zeros((H, W, 3), dtype=np.float32)
            for s in range(4):
                img = mi.render(self.scene, spp=1, seed=base_seed + t * 1000 + s)
                arr = np.maximum(np.nan_to_num(np.array(img, dtype=np.float32), 0.0, 0.0, 0.0), 0.0)
                clipped = np.clip(arr, 0.0, 65504.0).astype(np.float16)
                if samples_8spp is not None:
                    samples_8spp[t, s] = clipped
                else:
                    samples_4spp[t, s] = clipped
                s_acc += arr

            if samples_8spp is not None or (include_8spp and color_8spp is not None):
                for s in range(4, 8):
                    img = mi.render(self.scene, spp=1, seed=base_seed + t * 1000 + s)
                    arr = np.maximum(np.nan_to_num(np.array(img, dtype=np.float32), 0.0, 0.0, 0.0), 0.0)
                    if samples_8spp is not None:
                        samples_8spp[t, s] = np.clip(arr, 0.0, 65504.0).astype(np.float16)
                    else:
                        s_acc += arr
                if color_8spp is not None:
                    color_8spp[t] = np.clip(s_acc / 8.0, 0.0, 65504.0).astype(np.float16)

            if color_4spp_qmc is not None:
                qmc_img = mi.render(self.scene, spp=4, seed=base_seed + t * 1000 + 500)
                qmc_arr = np.maximum(np.nan_to_num(np.array(qmc_img, dtype=np.float32), 0.0, 0.0, 0.0), 0.0)
                color_4spp_qmc[t] = np.clip(qmc_arr, 0.0, 65504.0).astype(np.float16)

            reference[t] = render_reference_frame(
                self.scene, W, H, reference_spp, base_seed + t * 1000 + 999, qmc_reference=qmc_reference
            )

            dr.eval()
            prev_gb = gb
            if verbose and ((t + 1) % 8 == 0 or t == T - 1):
                elapsed = time.perf_counter() - t0
                print(f"  Frame {t + 1}/{T} rendered ({elapsed:.1f}s elapsed)")

        out = {
            "reference": reference,
            "albedo": albedo,
            "albedo_guide_version": np.int32(ALBEDO_GUIDE_VERSION),
            "normal": normal,
            "depth": depth,
            "position": position,
            "roughness": roughness,
            "instance_id": instance_id,
            "motion_vectors": motion_vectors,
            "disocclusion": disocclusion,
            "c2w": c2w_seq,
            "x_fov": np.array([x_fov_val], dtype=np.float32),
        }
        if samples_8spp is not None:
            out["samples_8spp"] = samples_8spp
        else:
            out["samples_4spp"] = samples_4spp
            if include_8spp and color_8spp is not None:
                out["color_8spp"] = color_8spp
        if color_4spp_qmc is not None:
            out["color_4spp_qmc"] = color_4spp_qmc
        return out


def render_and_save_sequence(
    output_dir: Path | str,
    name: str,
    scene: mi.Scene,
    width: int,
    height: int,
    num_frames: int,
    reference_spp: int = 256,
    update_fn: Callable[[mi.Scene, mi.SceneParameters, int], dict[str, np.ndarray]] | None = None,
    custom_prev_pos_fn: Callable[
        [int, dict[str, np.ndarray], dict[str, np.ndarray]],
        dict[int, np.ndarray] | None,
    ] | None = None,
    roughness_overrides: dict[str, float] | None = None,
    base_seed: int = 42,
    include_8spp: bool = True,
    save_8spp_samples: bool = False,
    include_4spp_qmc: bool = False,
    extra_meta: dict | None = None,
    async_executor: Executor | None = None,
    qmc_reference: bool = False,
) -> Path | Future[Path]:
    """Render a sequence and write compressed NPZ + JSON metadata (optionally async)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = SequenceRenderer(
        scene, width=width, height=height, roughness_overrides=roughness_overrides
    )
    t0 = time.perf_counter()
    data = renderer.render_sequence(
        num_frames=num_frames,
        reference_spp=reference_spp,
        update_fn=update_fn,
        custom_prev_pos_fn=custom_prev_pos_fn,
        base_seed=base_seed,
        include_8spp=include_8spp,
        save_8spp_samples=save_8spp_samples,
        include_4spp_qmc=include_4spp_qmc,
        qmc_reference=qmc_reference,
    )
    elapsed = time.perf_counter() - t0
    variant_name = str(mi.variant())

    def _write_outputs() -> Path:
        npz_path = out_dir / f"{name}.npz"
        tmp_path = out_dir / f".{name}.tmp.npz"
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **data)
        os.replace(tmp_path, npz_path)

        meta = {
            "name": name,
            "width": int(width),
            "height": int(height),
            "num_frames": int(num_frames),
            "albedo_guide_version": ALBEDO_GUIDE_VERSION,
            "reference_spp": int(reference_spp),
            "render_seconds": round(elapsed, 2),
            "size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
            "variant": variant_name,
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(out_dir / f"{name}.json", "w") as f:
            json.dump(meta, f, indent=2)
        return npz_path

    if async_executor is not None:
        return async_executor.submit(_write_outputs)
    return _write_outputs()
