"""Render a small independent Cycles animation and test its averaged-input adapter.

Run with bpy and OpenEXR installed in a standalone Python process. The output
directory receives a CSV. Intermediate multilayer EXRs live in a temporary directory.
"""

import argparse
import csv
import tempfile
from pathlib import Path

import bpy
import numpy as np
import OpenEXR
from mathutils import Vector

from temporal_denoiser.data.cycles import cycles_frame


def material(obj, name, color, rough):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    aov = tree.nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = "SurfaceRoughness"
    aov.inputs["Value"].default_value = rough
    obj.data.materials.append(mat)


def scene_setup():
    if bpy.data.filepath:
        raise RuntimeError("Start a standalone bpy process with no open project")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.use_denoising = False
    s.cycles.use_adaptive_sampling = False
    s.render.threads_mode = "FIXED"
    s.render.threads = 4
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = (
        160,
        128,
        100,
    )
    s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    s.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    s.render.image_settings.use_exr_interleave = True
    s.render.image_settings.color_depth = "32"
    layer = s.view_layers[0]
    layer.use_pass_z = True
    layer.use_pass_vector = True
    layer.cycles.denoising_store_passes = True
    aov = layer.aovs.add()
    aov.name, aov.type = "SurfaceRoughness", "VALUE"
    s.world = bpy.data.worlds.new("World")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.18

    bpy.ops.mesh.primitive_plane_add(size=24)
    material(bpy.context.object, "Floor", (0.34, 0.41, 0.5), 0.55)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.72, location=(-0.7, 0, 0.72))
    sphere = bpy.context.object
    for polygon in sphere.data.polygons:
        polygon.use_smooth = True
    material(sphere, "Glazed", (0.72, 0.15, 0.06), 0.16)
    for t, x in [(0, -0.85), (8, 0.65)]:
        sphere.location.x = x
        sphere.keyframe_insert(data_path="location", frame=t)
    bpy.ops.mesh.primitive_cube_add(size=0.9, location=(0.85, 0.75, 0.45))
    material(bpy.context.object, "Block", (0.05, 0.36, 0.19), 0.8)
    bpy.ops.object.light_add(type="AREA", location=(-1.5, -1.5, 4))
    lamp = bpy.context.object
    lamp.data.energy = 320
    lamp.data.shape = "DISK"
    lamp.data.size = 1.1
    lamp.rotation_euler = (
        (Vector((0, 0, 0.4)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    )
    bpy.ops.object.camera_add(location=(0, -6, 2.5))
    camera = bpy.context.object
    camera.rotation_euler = (
        (Vector((0, 0.1, 0.6)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    s.camera = camera
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    # Import torch after Blender has initialized its libraries.
    import torch

    from temporal_denoiser.model.temporal_filter import model_from_checkpoint

    model = (
        model_from_checkpoint(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
        .to(args.device)
        .eval()
    )
    scene = scene_setup()
    data = {spp: [] for spp in (1, 4, 256)}
    with tempfile.TemporaryDirectory() as work:
        exr = str(Path(work) / "frame.exr")
        scene.render.filepath = exr
        for t in range(1, 7):
            scene.frame_set(t)
            for spp, frames in data.items():
                scene.cycles.samples = spp
                scene.cycles.seed = 702 + 33 * t + spp
                bpy.ops.render.render(write_still=True)
                with OpenEXR.File(exr, separate_channels=True) as f:
                    channels = f.channels()

                    def get(name, components, channels=channels):
                        return np.stack(
                            [
                                channels[f"ViewLayer.{name}.{c}"].pixels
                                for c in components
                            ],
                            axis=-1,
                        )

                    rgb = get("Combined", "RGB")
                    if spp == 256:
                        frames.append(rgb)
                        continue
                    frame = cycles_frame(
                        rgb,
                        get("Denoising Albedo", "RGB"),
                        get("Denoising Normal", "XYZ"),
                        get("Depth", "Z"),
                        get("SurfaceRoughness", "X"),
                        get("Vector", "XY"),
                        np.asarray(scene.camera.matrix_world),
                    )
                    frames.append(frame)
    ref = torch.from_numpy(np.stack(data[256])).permute(0, 3, 1, 2)
    rows = []
    with torch.inference_mode():
        for spp in (1, 4):
            seq = torch.from_numpy(np.stack(data[spp])).to(args.device)
            valid_motion = seq[:, 11][seq[:, 11].abs() > 1]
            if not len(valid_motion) or valid_motion.median().item() >= 0:
                raise ValueError(
                    "Expected previous-frame motion to the left on the moving sphere"
                )
            state = model.initial_state(seq[:1])
            pred = []
            for frame in seq.unbind():
                y, state = model(frame[None], state)
                pred.append(y.cpu())
            for name, result in (
                ("Noisy", seq[:, :3].cpu()),
                ("Stage4", torch.cat(pred)),
            ):
                error = result.log1p() - ref.log1p()
                rows.append(
                    dict(
                        spp=spp,
                        method=name,
                        log_l1=error.abs().mean().item(),
                        temporal_gradient_error=error.diff(dim=0).abs().mean().item(),
                    )
                )
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
