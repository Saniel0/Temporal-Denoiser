"""Pack a standard perspective Cycles pass set into the Stage 4 tensor layout."""

import numpy as np


def cycles_frame(
    combined,
    albedo,
    denoising_normal,
    depth,
    roughness,
    vector,
    camera_matrix_world,
    *,
    bottom_up=False,
):
    """Use scene-linear straight RGB, raw data passes, and Blender's camera object matrix.

    Input layout is HWC (or HW for scalar passes). Set bottom_up=True for buffers
    read with bpy pixel coordinates. The returned CHW frame always starts at the top.
    """

    def array(a):
        v = np.asarray(a, dtype=np.float32)
        return v[::-1] if bottom_up else v

    def scalar(a):
        v = array(a)
        return v[..., :1] if v.ndim == 3 else v[..., None]

    rgb = array(combined)[..., :3].clip(0)
    alb = array(albedo)[..., :3].clip(0, 1)
    rot = np.asarray(camera_matrix_world, dtype=np.float32)[:3, :3]
    rot = rot / np.linalg.norm(rot, axis=0).clip(1e-8)
    # Cycles camera Z points forward. The Blender camera object's viewing axis is -Z.
    camera_normal = array(denoising_normal)[..., :3] * np.array([1, 1, -1], dtype="f4")
    world_normal = camera_normal @ rot.T
    world_normal /= np.linalg.norm(world_normal, axis=-1, keepdims=True).clip(1e-8)
    z = scalar(depth)
    z = np.where(np.isfinite(z) & (z > 0), np.minimum(z, 10000), 10000)
    flow = array(vector)[..., :2] * np.array([1, -1], dtype="f4")
    flow = np.where(np.isfinite(flow), flow, 0)
    joined = np.concatenate(
        (rgb, alb, world_normal, z, scalar(roughness).clip(0, 1), flow), axis=-1
    )
    return np.ascontiguousarray(joined.transpose(2, 0, 1))
