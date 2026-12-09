"""Intel Open Image Denoise (OIDN 2.5.1) wrapper: native C API via ctypes with CLI fallback."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from .base import BaseDenoiser

_OIDN_QUALITY_MAP = {
    "default": 0,
    "fast": 4,
    "balanced": 5,
    "high": 6,
}
_OIDN_FORMAT_FLOAT3 = 3
_OIDN_DEVICE_TYPE_DEFAULT = 0


def _find_oidn_shared_lib() -> Path | None:
    candidates = [
        Path.home() / ".local" / "oidn" / "lib" / "libOpenImageDenoise.so",
        Path.home() / ".local" / "oidn" / "lib" / "libOpenImageDenoise.so.2",
        Path("/usr/local/lib/libOpenImageDenoise.so"),
        Path("/usr/lib/libOpenImageDenoise.so"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


class _OIDNNativeRuntime:
    """Persistent OIDN C-API device & reusable buffer/filter runtime."""

    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        vp = ctypes.c_void_p
        sz = ctypes.c_size_t
        ci = ctypes.c_int
        cb = ctypes.c_bool
        cp = ctypes.c_char_p

        self.lib.oidnNewDevice.argtypes = [ci]
        self.lib.oidnNewDevice.restype = vp
        self.lib.oidnCommitDevice.argtypes = [vp]
        self.lib.oidnReleaseDevice.argtypes = [vp]
        self.lib.oidnGetDeviceError.argtypes = [vp, ctypes.POINTER(cp)]
        self.lib.oidnGetDeviceError.restype = ci

        self.lib.oidnNewBuffer.argtypes = [vp, sz]
        self.lib.oidnNewBuffer.restype = vp
        self.lib.oidnWriteBuffer.argtypes = [vp, sz, sz, vp]
        self.lib.oidnReadBuffer.argtypes = [vp, sz, sz, vp]
        self.lib.oidnReleaseBuffer.argtypes = [vp]

        self.lib.oidnNewFilter.argtypes = [vp, cp]
        self.lib.oidnNewFilter.restype = vp
        self.lib.oidnSetFilterImage.argtypes = [vp, cp, vp, ci, sz, sz, sz, sz, sz]
        self.lib.oidnSetFilterBool.argtypes = [vp, cp, cb]
        self.lib.oidnSetFilterInt.argtypes = [vp, cp, ci]
        self.lib.oidnCommitFilter.argtypes = [vp]
        self.lib.oidnExecuteFilter.argtypes = [vp]
        self.lib.oidnReleaseFilter.argtypes = [vp]

        self.device = self.lib.oidnNewDevice(_OIDN_DEVICE_TYPE_DEFAULT)
        if not self.device:
            raise RuntimeError("oidnNewDevice failed")
        self.lib.oidnCommitDevice(self.device)
        self._check_err("oidnCommitDevice")

    def _check_err(self, ctx: str) -> None:
        msg = ctypes.c_char_p()
        err = self.lib.oidnGetDeviceError(self.device, ctypes.byref(msg))
        if err != 0:
            s = msg.value.decode("utf-8", errors="replace") if msg.value else "unknown"
            raise RuntimeError(f"OIDN error ({err}) in {ctx}: {s}")

    def denoise_sequence(
        self,
        color: np.ndarray,
        albedo: np.ndarray | None,
        normal: np.ndarray | None,
        quality: str,
        use_aux: bool,
        clean_aux: bool,
    ) -> np.ndarray:
        T, H, W, _ = color.shape
        nbytes = H * W * 3 * 4
        with_aux = bool(use_aux and albedo is not None and normal is not None)

        buf_col = self.lib.oidnNewBuffer(self.device, nbytes)
        buf_out = self.lib.oidnNewBuffer(self.device, nbytes)
        buf_alb = self.lib.oidnNewBuffer(self.device, nbytes) if with_aux else None
        buf_nrm = self.lib.oidnNewBuffer(self.device, nbytes) if with_aux else None
        flt = self.lib.oidnNewFilter(self.device, b"RT")
        try:
            self.lib.oidnSetFilterImage(flt, b"color", buf_col, _OIDN_FORMAT_FLOAT3, W, H, 0, 0, 0)
            self.lib.oidnSetFilterImage(flt, b"output", buf_out, _OIDN_FORMAT_FLOAT3, W, H, 0, 0, 0)
            if with_aux:
                self.lib.oidnSetFilterImage(flt, b"albedo", buf_alb, _OIDN_FORMAT_FLOAT3, W, H, 0, 0, 0)
                self.lib.oidnSetFilterImage(flt, b"normal", buf_nrm, _OIDN_FORMAT_FLOAT3, W, H, 0, 0, 0)
                self.lib.oidnSetFilterBool(flt, b"cleanAux", bool(clean_aux))
            self.lib.oidnSetFilterBool(flt, b"hdr", True)
            self.lib.oidnSetFilterInt(flt, b"quality", _OIDN_QUALITY_MAP[quality])
            self.lib.oidnCommitFilter(flt)
            self._check_err("oidnCommitFilter")

            out = np.empty((T, H, W, 3), dtype=np.float32)
            for t in range(T):
                c_t = np.ascontiguousarray(np.maximum(color[t], 0.0), dtype=np.float32)
                self.lib.oidnWriteBuffer(buf_col, 0, nbytes, c_t.ctypes.data)
                if with_aux:
                    a_t = np.ascontiguousarray(np.clip(albedo[t], 0.0, 1.0), dtype=np.float32)
                    n_t = np.ascontiguousarray(normal[t], dtype=np.float32)
                    self.lib.oidnWriteBuffer(buf_alb, 0, nbytes, a_t.ctypes.data)
                    self.lib.oidnWriteBuffer(buf_nrm, 0, nbytes, n_t.ctypes.data)
                self.lib.oidnExecuteFilter(flt)
                self.lib.oidnReadBuffer(buf_out, 0, nbytes, out[t].ctypes.data)
            self._check_err("oidnExecuteFilter")
            return np.maximum(out, 0.0)
        finally:
            self.lib.oidnReleaseFilter(flt)
            self.lib.oidnReleaseBuffer(buf_col)
            self.lib.oidnReleaseBuffer(buf_out)
            if buf_alb is not None:
                self.lib.oidnReleaseBuffer(buf_alb)
            if buf_nrm is not None:
                self.lib.oidnReleaseBuffer(buf_nrm)

    def __del__(self):
        dev = getattr(self, "device", None)
        if dev:
            try:
                self.lib.oidnReleaseDevice(dev)
            except Exception:
                pass
            self.device = None


_SHARED_OIDN_RUNTIME: _OIDNNativeRuntime | None = None
_SHARED_OIDN_PROBED = False


def _get_native_oidn() -> _OIDNNativeRuntime | None:
    global _SHARED_OIDN_RUNTIME, _SHARED_OIDN_PROBED
    if not _SHARED_OIDN_PROBED:
        _SHARED_OIDN_PROBED = True
        lib_path = _find_oidn_shared_lib()
        if lib_path is not None:
            try:
                _SHARED_OIDN_RUNTIME = _OIDNNativeRuntime(lib_path)
            except Exception:
                _SHARED_OIDN_RUNTIME = None
    return _SHARED_OIDN_RUNTIME


def write_pfm(path: Path | str, img: np.ndarray) -> None:
    """Write float32 [H, W, 3] image as little-endian RGB PFM (bottom-to-top row order)."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    assert arr.ndim == 3 and arr.shape[2] == 3
    # PFM stores rows bottom-to-top!
    flipped = np.ascontiguousarray(np.flipud(arr), dtype="<f4")
    H, W, _ = flipped.shape
    header = f"PF\n{W} {H}\n-1.0\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(flipped.tobytes())


def read_pfm(path: Path | str) -> np.ndarray:
    """Read RGB or grayscale PFM back to top-to-bottom float32 [H, W, 3]."""
    with open(path, "rb") as f:
        tag = f.readline().decode("ascii").strip()
        if tag not in ("PF", "Pf"):
            raise ValueError(f"Invalid PFM header: {tag!r}")
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):
            dims = f.readline().decode("ascii").strip()
        W, H = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        channels = 3 if tag == "PF" else 1
        data = np.fromfile(f, dtype=f"{endian}f4", count=H * W * channels)
    arr = data.reshape(H, W, channels)
    if channels == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float32)


class OIDNDenoiser(BaseDenoiser):
    """Intel Open Image Denoise 2.5.1 wrapper (persistent C-API runtime on Linux CUDA, CLI fallback)."""

    def __init__(self, quality: str = "high", use_aux: bool = True, clean_aux: bool = True):
        if quality not in ("high", "balanced", "fast", "default"):
            raise ValueError(f"Unsupported OIDN quality: {quality}")
        self.quality = quality
        self.use_aux = use_aux
        self.clean_aux = clean_aux
        self.name = f"OIDN-2.5-{quality.capitalize()}"
        self.native = _get_native_oidn()
        self.binary = shutil.which("oidnDenoise")
        if self.binary is None:
            local_bin = Path.home() / ".local" / "bin" / "oidnDenoise"
            if local_bin.is_file():
                self.binary = str(local_bin)
        if self.native is None and self.binary is None:
            raise FileNotFoundError("Neither libOpenImageDenoise.so nor oidnDenoise found")

    def denoise_frame_cli(
        self,
        hdr: np.ndarray,
        albedo: np.ndarray | None = None,
        normal: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.binary is None:
            raise FileNotFoundError("oidnDenoise binary unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_in = tdir / "in.pfm"
            p_out = tdir / "out.pfm"
            write_pfm(p_in, np.maximum(hdr, 0.0))
            cmd = [
                self.binary,
                "-d",
                "default",
                "-f",
                "RT",
                "--hdr",
                str(p_in),
                "-q",
                self.quality,
                "-o",
                str(p_out),
            ]
            if self.use_aux and albedo is not None and normal is not None:
                p_alb = tdir / "alb.pfm"
                p_nrm = tdir / "nrm.pfm"
                write_pfm(p_alb, np.clip(albedo, 0.0, 1.0))
                write_pfm(p_nrm, normal)
                cmd.extend(["--alb", str(p_alb), "--nrm", str(p_nrm)])
                if self.clean_aux:
                    cmd.append("--clean_aux")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return np.maximum(read_pfm(p_out), 0.0)

    def denoise_sequence(self, seq: dict[str, np.ndarray]) -> np.ndarray:
        color = seq["color"]
        albedo = seq.get("albedo")
        normal = seq.get("normal")
        if self.native is not None:
            return self.native.denoise_sequence(
                color, albedo, normal, self.quality, self.use_aux, self.clean_aux
            )
        T = color.shape[0]
        out = np.empty_like(color, dtype=np.float32)
        for t in range(T):
            alb_t = albedo[t] if albedo is not None else None
            nrm_t = normal[t] if normal is not None else None
            out[t] = self.denoise_frame_cli(color[t], alb_t, nrm_t)
        return out
