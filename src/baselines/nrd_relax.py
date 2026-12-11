"""NVIDIA NRD RELAX_DIFFUSE on the single combined HDR signal in the test archives."""
from pathlib import Path
import subprocess

import numpy as np

from .base import BaseDenoiser
from .dlss_rr import _projection


def _pack_normal_roughness(normal, roughness):
    # NRD_FrontEnd_PackNormalAndRoughness, R10_G10_B10_A2_UNORM and linear roughness.
    scale = np.maximum(np.abs(normal).sum(axis=-1), 1e-8)
    x, y = normal[..., 0] / scale, normal[..., 1] / scale
    signed = np.where(normal[..., 2] < 0, -1.0, 1.0) * np.maximum(roughness, 1.5 / 512)
    def unorm10(v):
        return np.rint(np.clip(0.5 * (v + 1), 0, 1) * 1023).astype(np.uint32)
    return unorm10(x + y) | (unorm10(y - x) << 10) | (unorm10(signed) << 20)


class NRDRelaxDenoiser(BaseDenoiser):
    name = "NRD-RELAX-Archive"

    def __init__(self):
        self.binary = Path(__file__).resolve().parents[2] / "third_party/NRD/_Bin/relax"
        if not self.binary.is_file():
            raise RuntimeError("Build NVIDIA NRD with bash scripts/build_nrd_relax.sh")

    def denoise_sequence(self, seq):
        frames, h, w, _ = seq["color"].shape
        output = np.empty((frames, h, w, 3), dtype=np.float32)
        # _projection in row-vector layout is already column-major on the wire for NRD.
        projection = _projection(seq["x_fov"], w, h)
        with subprocess.Popen([self.binary, str(w), str(h), str(frames)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
            try:
                runner.stdin.write(projection.tobytes())
                for t in range(frames):
                    view = np.linalg.inv(seq["c2w"][t])
                    view[[0, 2]] *= -1  # Mitsuba -> right-handed view, +X right, -Z forward.
                    runner.stdin.write(view.T.astype(np.float32).tobytes())
                    runner.stdin.write(seq["motion_vectors"][t].astype(np.float32, copy=False).tobytes())
                    albedo = seq["albedo"][t]
                    has_diffuse = albedo.max(axis=-1) > 0
                    normals = _pack_normal_roughness(seq["normal"][t], seq["roughness"][t])
                    normals |= has_diffuse.astype(np.uint32) << 30
                    runner.stdin.write(normals.tobytes())
                    depth = seq["depth"][t]
                    surface = (seq["instance_id"][t] != 0) & (depth < 9999)
                    runner.stdin.write(np.where(surface, depth, 1e4).astype(np.float32).tobytes())
                    # Demodulate where the archive has a diffuse guide. Use unity for
                    # pure glass, metal and misses so their combined energy is preserved.
                    factor = np.where(has_diffuse[..., None], 0.02 + 0.98 * albedo, 1)
                    rgb = seq["color"][t]
                    packed = np.empty((h, w, 4), dtype=np.float16)
                    packed[..., :3] = np.clip(rgb / factor, 0, 65504)
                    packed[..., 3] = 1  # unused, diffuse prepass disabled
                    runner.stdin.write(packed.tobytes())
                    runner.stdin.flush()
                    result = runner.stdout.read(h * w * 8)
                    if len(result) != h * w * 8:
                        raise RuntimeError(f"Incomplete RELAX output at frame {t}")
                    filtered = np.frombuffer(result, np.float16).reshape(h, w, 4)[..., :3] * factor
                    output[t] = np.where(surface[..., None], filtered, rgb)
                runner.stdin.close()
                if runner.wait():
                    raise RuntimeError(f"NRD RELAX exited with code {runner.returncode}")
            finally:
                if runner.poll() is None:
                    runner.kill()
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite NRD RELAX prediction")
        return np.maximum(output, 0, out=output)
