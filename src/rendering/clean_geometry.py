"""Original procedural evaluation geometry, generated independently of the training set."""

from pathlib import Path
import tempfile

import numpy as np


def asset(name, build):
    root = Path("assets/procedural_test")
    root.mkdir(exist_ok=True, parents=True)
    path = root / name
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as f:
            build(f)
        Path(f.name).replace(path)
    return path.resolve()


def knot(f):
    """Closed fluted trefoil, tangent-oriented tube sections, no imported meshes."""
    n, m = 384, 48
    t = np.arange(n) * (2 * np.pi / n)
    a = np.arange(m) * (2 * np.pi / m)
    p = (
        np.stack(
            (
                np.sin(t) + 2 * np.sin(2 * t),
                np.cos(t) - 2 * np.cos(2 * t),
                -np.sin(3 * t),
            ),
            axis=1,
        )
        * 0.305
    )

    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    tangent = unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))
    u = unit(np.cross(tangent, [0.0, 0.0, 1.0]))
    v = np.cross(tangent, u)
    radial = u[:, None] * np.cos(a)[:, None] + v[:, None] * np.sin(a)[:, None]
    radius = 0.177 + 0.019 * np.cos(7 * a + 12 * t[:, None])
    xyz = p[:, None] + radial * radius[..., None]
    xyz[:, :, 1] += 0.015 - xyz[:, :, 1].min()
    xyz[:, :, 2] += 0.26
    np.savetxt(f, xyz.reshape(-1, 3), fmt="v %.7f %.7f %.7f")
    for i in range(n):
        for j in range(m):
            x, y = i * m + 1, ((i + 1) % n) * m + 1
            k = (j + 1) % m
            f.write(f"f {x + j} {x + k} {y + k}\nf {x + j} {y + k} {y + j}\n")


def tresses(f):
    """A curtain of irregular wavy locks with tapered ends and sparse flyaways."""
    rng = np.random.default_rng(551132)
    t = np.linspace(-0.06, 1.06, 20)
    for lock in range(64):
        x0 = rng.uniform(-5.3, 5.3)
        z0 = rng.uniform(-2.2, 1.5)
        phase = rng.uniform(0, 2 * np.pi)
        width = rng.uniform(0.25, 0.6)
        height = rng.uniform(13.5, 15.4) - 0.05 * x0**2
        for strand in range(82):
            spread = width * (2.4 if strand < 4 else 0.55)
            x, z, twist = rng.normal(0, spread, 3)
            y = height - t * rng.uniform(7.0, height - 3.85)
            px = (
                x0
                + x
                + (0.24 + 0.36 * t) * np.sin(8 * t + phase + twist * t)
                + 0.55 * t * x
            )
            pz = z0 + z + 0.6 * np.cos(5 * t + phase + twist * t)
            radius = rng.uniform(0.009, 0.021) * (1 - 0.66 * t**3)
            for row in zip(px, y, pz, radius):
                f.write("%.6f %.6f %.6f %.6f\n" % row)
            f.write("\n")


def portrait(f):
    """Closed parametric portrait with sculpted eyelids, lips and skin relief."""
    m, n = 448, 320
    a = (np.arange(m) / m - 0.5) * 2 * np.pi
    b = (np.arange(1, n)[:, None] / n - 0.5) * np.pi
    y = np.sin(b)
    x = 0.765 * np.cos(b) * np.sin(a) * (1 + 0.17 * np.tanh(3 * (y + 0.28)))
    z = 0.79 * np.cos(b) * np.cos(a)
    u = abs(x)

    def g(center, level, width, height):
        return np.exp(-(((u - center) / width) ** 2) - ((y - level) / height) ** 2)

    # Jaw and cheek plane, eye sockets, brows, lids, nose and nostrils.
    relief = 0.155 * g(0, -0.52, 0.47, 0.42) + 0.145 * g(0, -0.79, 0.25, 0.16)
    relief += 0.085 * g(0.38, -0.16, 0.22, 0.21) - 0.126 * g(0.295, 0.068, 0.216, 0.13)
    relief += 0.097 * g(0.28, 0.225 - 0.56 * (u - 0.27) ** 2, 0.25, 0.085)
    lid = 0.05 - 1.15 * (u - 0.30) ** 2
    relief += 0.084 * g(0.29, 0.06, 0.153, 0.079) - 0.039 * g(0.29, lid, 0.165, 0.014)
    relief += 0.105 * g(0, 0.01, 0.095, 0.34) + 0.24 * g(0, -0.17, 0.109, 0.126)
    relief += 0.102 * g(0.114, -0.215, 0.065, 0.060) - 0.073 * g(
        0.084, -0.249, 0.032, 0.018
    )
    relief -= 0.032 * g(0, -0.325, 0.034, 0.056)
    seam = -0.462 + 0.49 * u**2 + 0.009 * np.cos(u * 43)
    relief += 0.067 * g(0.073, seam + 0.033, 0.131, 0.035) + 0.081 * g(
        0, seam - 0.05, 0.162, 0.042
    )
    relief -= 0.043 * g(0, seam, 0.20, 0.012) + 0.042 * g(0.204, -0.44, 0.032, 0.039)
    relief += (
        0.0013 * np.sin(207 * x + np.sin(35 * y)) * np.cos(231 * y + np.sin(77 * x))
    )
    z += relief * np.maximum(np.cos(a), 0) ** 2
    xyz = np.stack((x, 1.10 * y + np.zeros_like(x), z), axis=-1).reshape(-1, 3)
    np.savetxt(f, xyz, fmt="v %.7f %.7f %.7f")
    f.write("v 0 -1.1 0\nv 0 1.1 0\n")
    for j in range(m):
        k = (j + 1) % m
        last = (n - 2) * m
        f.write(
            f"f {len(xyz) + 1} {k + 1} {j + 1}\nf {len(xyz) + 2} {last + j + 1} {last + k + 1}\n"
        )
        for i in range(n - 2):
            l, r = i * m + j + 1, i * m + k + 1
            f.write(f"f {l} {r} {r + m}\nf {l} {r + m} {l + m}\n")
