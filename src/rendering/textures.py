"""Procedural deterministic bitmap texture generator for realistic PBR training scenes."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def _value_noise_2d(h: int, w: int, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    """Bilinear-interpolated tileable 2D value noise in [0, 1]."""
    g = rng.random((grid_size, grid_size), dtype=np.float32)
    yy = (np.arange(h, dtype=np.float32) / h) * grid_size
    xx = (np.arange(w, dtype=np.float32) / w) * grid_size
    y0 = np.floor(yy).astype(np.int32) % grid_size
    x0 = np.floor(xx).astype(np.int32) % grid_size
    y1 = (y0 + 1) % grid_size
    x1 = (x0 + 1) % grid_size
    fy = (yy - np.floor(yy))[:, None]
    fx = (xx - np.floor(xx))[None, :]
    # Smoothstep
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)
    v00 = g[np.ix_(y0, x0)]
    v10 = g[np.ix_(y1, x0)]
    v01 = g[np.ix_(y0, x1)]
    v11 = g[np.ix_(y1, x1)]
    return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy


def _fbm(h: int, w: int, rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        acc += amp * _value_noise_2d(h, w, 4 * (1 << o), rng)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def ensure_procedural_textures(tex_dir: Path | str = Path("assets/textures"), size: int = 512) -> list[Path]:
    """Generate and cache 8 diverse tileable procedural textures if missing; return paths."""
    out_dir = Path(tex_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("wood_oak.png", 101, "wood"),
        ("wood_walnut.png", 102, "wood_dark"),
        ("marble_cream.png", 103, "marble"),
        ("marble_slate.png", 104, "marble_dark"),
        ("stone_plaster.png", 105, "plaster"),
        ("tile_terracotta.png", 106, "tile"),
        ("brushed_metal.png", 107, "brushed"),
        ("fabric_weave.png", 108, "weave"),
    ]
    paths: list[Path] = []
    yy, xx = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")

    for fname, seed, kind in specs:
        p = out_dir / fname
        paths.append(p)
        if p.exists():
            continue
        rng = np.random.default_rng(seed)
        n = _fbm(size, size, rng, octaves=5)
        if kind in ("wood", "wood_dark"):
            grain = 0.5 + 0.5 * np.sin((xx * 18.0 + n * 4.5) * 2.0 * np.pi)
            grain = grain * 0.65 + 0.35 * _value_noise_2d(size, size, 64, rng)
            c0 = np.array([0.46, 0.28, 0.14]) if kind == "wood" else np.array([0.22, 0.12, 0.07])
            c1 = np.array([0.74, 0.52, 0.30]) if kind == "wood" else np.array([0.42, 0.24, 0.14])
            img = c0 * (1 - grain[..., None]) + c1 * grain[..., None]
        elif kind in ("marble", "marble_dark"):
            vein = np.abs(np.sin((xx * 3.0 + yy * 2.0 + n * 3.2) * np.pi))
            vein = np.power(vein, 0.35)
            c0 = np.array([0.36, 0.34, 0.32]) if kind == "marble" else np.array([0.10, 0.12, 0.15])
            c1 = np.array([0.86, 0.84, 0.80]) if kind == "marble" else np.array([0.38, 0.42, 0.48])
            img = c0 * (1 - vein[..., None]) + c1 * vein[..., None]
        elif kind == "plaster":
            val = 0.48 + 0.35 * n + 0.12 * _value_noise_2d(size, size, 64, rng)
            img = np.stack([val * 0.96, val * 0.92, val * 0.85], axis=-1)
        elif kind == "tile":
            gx = np.abs((xx * 6.0) % 1.0 - 0.5) > 0.46
            gy = np.abs((yy * 6.0) % 1.0 - 0.5) > 0.46
            grout = gx | gy
            tile_col = np.stack([0.65 + 0.18 * n, 0.32 + 0.12 * n, 0.22 + 0.08 * n], axis=-1)
            grout_col = np.array([0.78, 0.76, 0.72])
            img = np.where(grout[..., None], grout_col, tile_col)
        elif kind == "brushed":
            streaks = _value_noise_2d(size, size, 128, rng) * 0.4 + _fbm(size, size, rng, 3) * 0.6
            row_var = 0.5 + 0.5 * np.sin(yy * 180.0 * np.pi + n * 4.0)
            val = 0.45 + 0.35 * (0.6 * row_var + 0.4 * streaks)
            img = np.stack([val * 0.94, val * 0.96, val], axis=-1)
        else:  # weave
            wx = 0.5 + 0.5 * np.sin(xx * 64.0 * 2.0 * np.pi)
            wy = 0.5 + 0.5 * np.sin(yy * 64.0 * 2.0 * np.pi)
            pat = 0.5 * (wx + wy) * 0.6 + 0.4 * n
            img = np.stack([0.28 + 0.35 * pat, 0.34 + 0.35 * pat, 0.44 + 0.32 * pat], axis=-1)

        arr_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(arr_u8).save(p)
    return paths
