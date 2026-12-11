"""Procedural scenes for the Lantern Alley and Midnight Medusae lighting tests."""

from __future__ import annotations

import mitsuba as mi
import numpy as np

from .renderer import RigidAnimator, make_test_sensor

TAU = 2 * np.pi


def rgb(value):
    return {"type": "rgb", "value": list(value)}


def finish(color, roughness, metallic=0.0):
    return {
        "type": "principled",
        "base_color": rgb(color),
        "roughness": roughness,
        "metallic": metallic,
    }


class SurfaceBatch:
    """Collect parametric patches into one smooth mesh sharing a material."""

    def __init__(self):
        self.vertices, self.faces, self.uv = [], [], []
        self.count = 0

    def patch(self, points, wrap=True, reverse=False, uv=None):
        points = np.asarray(points, dtype=np.float32)
        h, w, _ = points.shape
        idx = np.arange(h * w, dtype=np.uint32).reshape(h, w) + self.count
        a, b = idx[:-1], idx[1:]
        c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
        if not wrap:
            a, b, c, d = (v[:, :-1] for v in (a, b, c, d))
        tris = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        self.faces.append(tris[:, ::-1] if reverse else tris)
        self.vertices.append(points.reshape(-1, 3))
        if uv is not None:
            self.uv.append(np.asarray(uv, dtype=np.float32).reshape(-1, 2))
        self.count += h * w

    def tube(self, line, radius, sides=6):
        xyz = np.asarray(line, dtype=float)
        tangent = np.gradient(xyz, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-10)
        # Parallel transport the frame so curved filaments do not acquire sharp twists.
        up = np.eye(3)[np.argmin(np.abs(tangent[0]))]
        frames = []
        for t in tangent:
            up = up - t * np.dot(up, t)
            up /= max(np.linalg.norm(up), 1e-10)
            frames.append(up.copy())
        u = np.asarray(frames)
        v = np.cross(tangent, u)
        angle = TAU * np.arange(sides) / sides
        circles = (
            u[:, None] * np.cos(angle)[None, :, None] + v[:, None] * np.sin(angle)[None, :, None]
        )
        self.patch(
            xyz[:, None] + np.broadcast_to(radius, len(xyz))[:, None, None] * circles, reverse=True
        )

    def mesh(self, name, bsdf, emission=None):
        vertices = np.concatenate(self.vertices)
        faces = np.ascontiguousarray(np.concatenate(self.faces))
        props = mi.Properties()
        props["bsdf"] = mi.load_dict(bsdf)
        if emission is not None:
            props["emitter"] = mi.load_dict(
                {
                    "type": "area",
                    "radiance": emission if isinstance(emission, dict) else rgb(emission),
                }
            )
        mesh = mi.Mesh(
            name,
            len(vertices),
            len(faces),
            props,
            has_vertex_normals=True,
            has_vertex_texcoords=bool(self.uv),
        )
        mesh.set_id(name)
        params = mi.traverse(mesh)
        params["vertex_positions"] = vertices.ravel()
        params["faces"] = faces.ravel()
        if self.uv:
            params["vertex_texcoords"] = np.concatenate(self.uv).ravel()
        params.update()
        return mesh


def shutter(u, start, end):
    v = np.clip((u - start) / (end - start), 0.0, 1.0)
    return v * v * (3 - 2 * v)


def spot_pose(origin, target):
    return mi.ScalarTransform4f().look_at(origin=origin, target=target, up=[0, 1, 0])


def spotlight(origin, target, color, cutoff, beam):
    return {
        "type": "spot",
        "to_world": spot_pose(origin, target),
        "intensity": rgb(color),
        "cutoff_angle": cutoff,
        "beam_width": beam,
    }


def lantern_alley(width, height, num_frames):
    T = mi.ScalarTransform4f()
    rng = np.random.default_rng(515)
    origin, target = [0.22, 1.42, -4.85], [-0.10, 1.57, 4.65]
    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 10},
        "sensor": make_test_sensor(width, height, 49, origin, target),
        "sky": {"type": "constant", "radiance": rgb((0.065, 0.100, 0.175))},
    }
    materials = {
        "timber": finish((0.12, 0.052, 0.025), 0.38),
        "lacquer": finish((0.22, 0.065, 0.028), 0.26),
        "plaster": finish((0.32, 0.27, 0.20), 0.68),
        "tile": finish((0.026, 0.041, 0.053), 0.22, 0.36),
        "brass": finish((0.47, 0.24, 0.065), 0.23, 0.75),
        "indigo": finish((0.027, 0.073, 0.12), 0.76),
    }
    for key, material in materials.items():
        scene[key] = material
    guides = {}

    def box(name, center, half, mat, tilt=0, emission=None):
        pose = T.translate(center).rotate([0, 0, 1], tilt).scale(half)
        scene[name] = {"type": "cube", "to_world": pose, "bsdf": {"type": "ref", "id": mat}}
        if emission is not None:
            scene[name]["emitter"] = {"type": "area", "radiance": rgb(emission)}

    # Individually crowned stone setts with narrow mortar joints and wet beveled edges.
    paving = [SurfaceBatch() for _ in range(7)]
    for row in range(54):
        z = -5.8 + row * 0.32
        for col in range(9):
            x = -2.95 + (col + 0.5 * (row % 2)) * 0.67
            hx, hz = 0.327 + rng.uniform(-0.01, 0.003), 0.153 + rng.uniform(-0.004, 0.003)
            bevel = 0.029
            footprint = np.array(
                [
                    [-hx + bevel, -hz],
                    [hx - bevel, -hz],
                    [hx, -hz + bevel],
                    [hx, hz - bevel],
                    [hx - bevel, hz],
                    [-hx + bevel, hz],
                    [-hx, hz - bevel],
                    [-hx, -hz + bevel],
                ]
            )
            y = rng.uniform(-0.011, 0.010)
            slope = rng.uniform(-0.017, 0.017, 2)
            rings = []
            for scale, level in (
                (1.0, -0.045),
                (1.0, -0.009),
                (0.953, 0),
                (0.66, 0.003),
                (0.005, 0.005),
            ):
                p = footprint * scale
                rings.append(np.column_stack((x + p[:, 0], y + level + p @ slope, z + p[:, 1])))
            paving[rng.integers(len(paving))].patch(rings, reverse=False)
    for i, batch in enumerate(paving):
        k = 0.047 + 0.012 * i
        mat = {
            "type": "roughplastic",
            "alpha": 0.045 + 0.016 * i,
            "int_ior": 1.55,
            "diffuse_reflectance": rgb((k * 0.81, k * 0.91, k)),
        }
        scene[f"pavers_{i}"] = batch.mesh(f"pavers_{i}", mat)
        guides[f"pavers_{i}"] = 0.045 + 0.016 * i
    box("mortar", [0, -0.09, 3], [3.6, 0.035, 10], "tile")

    cables, ribs, caps, ornaments, glow, shingles = [SurfaceBatch() for _ in range(6)]
    for side in (-1, 1):
        for bay in range(6):
            z = -3.3 + 2.55 * bay
            x = side * (2.14 + 0.09 * ((bay + 1) % 3))
            key = f"shop_{side}_{bay}"
            box(key + "_shell", [x + side * 0.35, 2.1, z], [0.32, 2.16, 1.27], "plaster")
            warm = (1.9, 0.60, 0.17) if (bay + side) % 3 else (0.15, 0.9, 1.05)
            box(
                key + "_paper",
                [x - side * 0.016, 1.57, z],
                [0.027, 0.83, 1.04],
                "plaster",
                emission=warm,
            )
            for j in range(10):
                box(
                    key + f"_lath{j}",
                    [x - side * 0.065, 1.54, z - 0.99 + 0.219 * j],
                    [0.035, 0.91, 0.016],
                    "timber",
                )
            for j in range(4):
                box(
                    key + f"_rail{j}",
                    [x - side * 0.071, 0.73 + 0.53 * j, z],
                    [0.038, 0.021, 1.03],
                    "timber",
                )
            for post, zz in enumerate((-1.20, 1.20)):
                box(
                    key + f"_post{post}",
                    [x - side * 0.11, 1.43, z + zz],
                    [0.11, 1.45, 0.085],
                    "lacquer",
                )
            for j in range(5):
                box(
                    key + f"_panel{j}",
                    [x - side * 0.079, 0.23 + j * 0.103, z],
                    [0.042, 0.045, 1.08],
                    "timber",
                )
            box(key + "_sill", [x - side * 0.14, 0.06, z], [0.20, 0.080, 1.21], "tile")
            box(
                key + "_eave",
                [x - side * 0.12, 2.65, z],
                [0.67, 0.075, 1.33],
                "tile",
                tilt=side * 12,
            )
            box(key + "_lintel", [x - side * 0.04, 2.46, z], [0.14, 0.095, 1.25], "timber")
            for j in range(19):
                zz = z - 1.23 + j * 0.137
                shingles.tube([[x + side * 0.45, 2.86, zz], [x - side * 0.76, 2.60, zz]], 0.038, 6)
            # Uneven indigo shop curtains with pale printed hems.
            for j in range(3):
                zz = z - 0.66 + j * 0.55
                length = 0.39 + 0.07 * np.sin(bay + j)
                box(
                    key + f"_cloth{j}",
                    [x - side * 0.42, 2.51 - length / 2, zz],
                    [0.014, length / 2, 0.25],
                    "indigo",
                )
                box(
                    key + f"_selvage{j}",
                    [x - side * 0.438, 2.52 - length + 0.048, zz],
                    [0.007, 0.010, 0.245],
                    "plaster",
                )
        for h in (3.15, 3.54, 4.0):
            cables.tube(
                [[side * 1.95, h - 0.12 * np.sin(j * np.pi / 8), -5 + j * 1.1] for j in range(17)],
                0.012,
            )

    # Strings of fluted paper shades. Their warm light reaches the wet setts and shoji screens.
    paper_batches = [SurfaceBatch() for _ in range(3)]

    def lantern(x, y, z, r, palette):
        n = 60
        phi = np.linspace(0, TAU, n + 1)
        q = np.linspace(-1, 1, 69)
        profile = (0.48 + 0.52 * np.cos(q * np.pi * 0.49) ** 0.63) * (
            1 + 0.018 * np.cos(q * 16 * np.pi)
        )
        body = np.stack(
            np.broadcast_arrays(
                x + r * profile[:, None] * np.cos(phi),
                y + q[:, None] * r * 1.10,
                z + r * profile[:, None] * np.sin(phi),
            ),
            axis=-1,
        )
        uv = np.stack(np.meshgrid(phi / TAU, (q + 1) / 2), axis=-1)
        paper_batches[palette].patch(body, wrap=False, uv=uv)
        for t in np.linspace(-0.97, 0.97, 15):
            rr = r * (0.48 + 0.52 * np.cos(t * np.pi * 0.49) ** 0.63) * 1.018
            a = np.linspace(0, TAU, 55)
            ribs.tube(
                np.column_stack(
                    (x + rr * np.cos(a), np.full(len(a), y + t * r * 1.1), z + rr * np.sin(a))
                ),
                r * 0.012,
                5,
            )
        for sign in (-1, 1):
            a = np.arange(48) * TAU / 48
            radius = r * 0.56
            rings = [
                np.column_stack(
                    (
                        x + radius * np.cos(a),
                        np.full(len(a), y + sign * r * 1.10 + dy),
                        z + radius * np.sin(a),
                    )
                )
                for dy in (-r * 0.07, r * 0.07)
            ]
            caps.patch(rings)
        cables.tube([[x, y + r * 1.1, z], [x + 0.013, y + r * 1.1 + 0.26, z]], 0.009, 6)
        ornaments.tube([[x, y - r * 1.1, z], [x + 0.022, y - r * 1.8, z + 0.013]], r * 0.021)

    def wire_height(x, row):
        return 3.13 + 0.20 * (x / 2.1) ** 2 + 0.08 * np.sin(row)

    for row, z in enumerate((-1.65, 1.6, 4.0, 6.45, 8.35)):
        xs = np.linspace(-2.2, 2.2, 23)
        cables.tube([[x, wire_height(x, row), z + 0.21 * x] for x in xs], 0.018)
        for j, x in enumerate((-0.98, 0.32, 1.38) if row % 2 else (-1.42, -0.22, 1.09)):
            radius = (0.30 if row == 0 else 0.22) + 0.04 * ((j + row) % 2)
            lantern(
                x,
                wire_height(x, row) - 0.26 - radius * 1.1,
                z + 0.21 * x,
                radius,
                (j + 2 * row) % 3,
            )

    # A projecting enamel noodle-shop sign silhouettes a real neon bowl and steam.
    def shop_sign(i, x, y, z, scale):
        box(f"sign_{i}", [x, y, z], [scale * 0.69, scale * 0.86, 0.047], "tile")

        def neon(points):
            glow.tube([[x + scale * u, y + scale * v, z - 0.061] for u, v in points], 0.012, 8)

        a = np.linspace(np.pi, 2 * np.pi, 34)
        if i == 1:
            outline = np.linspace(0, TAU, 32)
            neon(zip(0.35 * np.cos(outline), 0.18 * np.sin(outline)))
            neon([(0.33, 0), (0.52, 0.15), (0.52, -0.15), (0.33, 0)])
            neon([(-0.17, 0.055), (-0.19, 0.06)])
            return
        neon(zip(0.47 * np.cos(a), -0.02 + 0.36 * np.sin(a)))
        neon([(-0.49, -0.015), (0.49, -0.015)])
        neon([(-0.18, -0.42), (0.18, -0.42)])
        for k in range(3):
            neon(
                [
                    ((k - 1) * 0.19 + 0.04 * np.sin(7 * t), 0.10 + 0.42 * t)
                    for t in np.linspace(0, 1, 12)
                ]
            )

    for i, position in enumerate(
        ((1.53, 2.12, -0.70, 0.57), (-1.60, 2.10, 2.90, 0.43), (1.62, 2.03, 6.1, 0.37))
    ):
        shop_sign(i, *position)

    emissions = ((3.5, 0.51, 0.14), (2.8, 1.48, 0.57), (2.3, 0.24, 0.085))
    # Dyed and block-printed paper. Flowers and ink rings wrap around each shade.
    yy, xx = np.mgrid[:256, :512]
    v, u = (yy + 0.5) / 256, (xx + 0.5) / 512
    for i, b in enumerate(paper_batches):
        phase = (u * 3 + 0.18 * i) % 1 - 0.5
        a = np.arctan2(v - 0.53, phase * 1.35)
        dist = np.hypot(v - 0.53, phase * 1.35)
        petal = dist < (0.133 + 0.048 * np.cos(5 * a))
        ink = ((np.abs(dist - 0.229) < 0.009) | (np.abs(dist - 0.213) < 0.004) | petal) & (
            dist > 0.026
        )
        grain = rng.normal(0, 0.026, (256, 512)) + 0.026 * np.cos(v * TAU * 51)
        paper = (
            (0.26 + 0.74 * np.sin(np.pi * v) ** 0.74)
            * (0.88 + 0.12 * np.cos(TAU * u))
            * (1 + grain)
        )
        paper *= np.where(ink, 0.122, 1.0)
        tex = np.ascontiguousarray(paper[..., None] * np.asarray(emissions[i]), dtype="f4")
        radiance = {"type": "bitmap", "bitmap": mi.Bitmap(tex), "raw": True}
        scene[f"lantern_paper_{i}"] = b.mesh(
            f"lantern_paper_{i}", finish((0.55, 0.22, 0.07), 0.72), radiance
        )
    for name, b, mat, emission in (
        ("wire", cables, finish((0.028, 0.03, 0.035), 0.5), None),
        ("shade_ribs", ribs, finish((0.20, 0.075, 0.025), 0.49), None),
        ("shades_caps", caps, finish((0.10, 0.046, 0.023), 0.32, 0.33), None),
        ("tassels", ornaments, finish((0.42, 0.054, 0.03), 0.65), None),
        ("roof_tiles", shingles, finish((0.042, 0.062, 0.07), 0.19, 0.44), None),
        ("enamel_neon", glow, finish((0.15, 0.59, 0.63), 0.3), (0.25, 5.1, 5.0)),
    ):
        scene[name] = b.mesh(name, mat, emission)
    # Far alley turns behind an illuminated screen, so the vanishing point has depth.
    # Beyond the lane, layered rooflines and sparse apartment windows break up the skyline.
    for i, (bx, bz, hw, ht) in enumerate(
        (
            (-2.8, 13.8, 1.49, 5.6),
            (0.22, 16.0, 1.48, 6.65),
            (2.9, 14.4, 1.1, 4.8),
            (-1.5, 20, 1.2, 8.2),
            (3.8, 21, 1.5, 9.3),
        )
    ):
        box(f"tower_{i}", [bx, ht / 2, bz], [hw, ht / 2, 0.83], "tile")
        for floor in range(2, int(ht / 0.72)):
            for win in range(4):
                if rng.random() < 0.54:
                    c = (0.42, 0.32, 0.19) if rng.random() < 0.65 else (0.17, 0.32, 0.48)
                    box(
                        f"window_{i}_{floor}_{win}",
                        [bx - hw * 0.74 + win * hw * 0.48, floor * 0.73, bz - 0.84],
                        [0.14, 0.18, 0.012],
                        "plaster",
                        emission=c,
                    )
    box("endwall", [-0.7, 1.23, 11.73], [1.33, 1.23, 0.33], "plaster")
    box("endroof", [-0.7, 2.50, 11.4], [1.52, 0.083, 0.9], "tile")
    box("enddoor", [-0.69, 1.09, 11.37], [0.66, 0.94, 0.06], "timber")
    for j in range(5):
        box(
            f"endpane_{j}",
            [-1.21 + j * 0.256, 1.33, 11.28],
            [0.086, 0.39, 0.01],
            "plaster",
            emission=(0.65, 0.28, 0.10),
        )
    for i in range(3):
        scene[f"passing_{i}"] = spotlight([0, 2.3, -4 + i], [1, 0.3, 1 + i], (50, 60, 70), 34, 23)
    built = mi.load_dict(scene)

    def update(_, p, t):
        u = t / max(1, num_frames - 1)
        pan = shutter(u, 0.34, 0.95)
        p["sensor.to_world"] = T.look_at(
            origin=np.array(origin) + [-0.49 * pan, 0.10 * pan, 1.53 * pan],
            target=np.array(target) + [0.23 * pan, 0, 0.50 * pan],
            up=[0, 1, 0],
        )
        for i in range(3):
            phase = TAU * (u * (1.46 + 0.33 * i) + 0.34 * i)
            pos = [
                1.42 * np.sin(phase),
                2.02 + 0.48 * np.cos(phase * 0.72),
                -2.85 + i * 2.7 + 1.53 * np.cos(phase),
            ]
            aim = [1.84 * np.sin(phase + 0.70), 0.26 + 0.5 * (1 + np.cos(phase)), pos[2] + 2.1]
            p[f"passing_{i}.to_world"] = spot_pose(pos, aim)
            blend = 0.5 + 0.5 * np.tanh(3 * np.sin(phase * 1.62 + 0.3 * i))
            flash = shutter(u, 0.154 + 0.012 * i, 0.180 + 0.012 * i) - shutter(
                u, 0.24 + 0.012 * i, 0.27 + 0.012 * i
            )
            blend = (1 - flash) * blend + flash * (i % 2)
            col = (1 - blend) * np.array([0.055, 0.61, 1.0]) + blend * np.array([1.0, 0.085, 0.19])
            p[f"passing_{i}.intensity.value"] = mi.Color3f((85 + 40 * i) * col)
        return {}

    return (
        built,
        update,
        guides,
        {
            "base_seed": 15042,
            "description": "Wet lantern alley with crossing colored searchlights and luminous noodle-shop signs",
            "challenge": "Fast chromatic relighting on static screens, moving specular reflections across wet pavers and fine lattice shadows",
        },
    )


def midnight_medusae(width, height, num_frames):
    T = mi.ScalarTransform4f()
    rng = np.random.default_rng(1160)
    origin, target = [0.17, 1.58, -4.70], [0.03, 1.68, 0.37]
    fog = mi.load_dict(
        {
            "type": "homogeneous",
            "sigma_t": 0.051,
            "albedo": rgb((0.61, 0.84, 0.91)),
            "phase": {"type": "hg", "g": 0.37},
        }
    )
    sensor = make_test_sensor(width, height, 41, origin, target)
    sensor["medium"] = fog
    sc = {"type": "scene", "integrator": {"type": "volpath", "max_depth": 14}, "sensor": sensor}

    # A distant blue water column with a lighter band above the animals.
    def water_panel():
        ys = np.linspace(-4, 10, 37)
        xs = np.linspace(-13, 13, 38)
        x, y = np.meshgrid(xs, ys)
        z = 9 + 0.12 * np.sin(x * 0.65 + y * 0.8)
        b = SurfaceBatch()
        b.patch(np.stack((x, y, z), axis=-1), wrap=False)
        mat = {"type": "diffuse", "reflectance": rgb((0.02, 0.08, 0.10))}
        return b.mesh("distant_water", mat, (0.007, 0.036, 0.072))

    sc["distant_water"] = water_panel()

    centers = [
        (-0.54, 2.13, -0.03),
        (1.00, 1.57, 0.82),
        (0.78, 2.77, 2.95),
        (-1.48, 1.24, 2.75),
        (-0.28, 1.48, 4.2),
    ]
    radii = [0.74, 0.50, 0.40, 0.31, 0.23]
    groups = []
    beams = []
    guides = {}

    def add_medusa(k, center, r):
        cx, cy, cz = center
        tilt = (-0.21, 0.17, -0.28, 0.25, -0.11)[k]

        def place(q):
            q = np.asarray(q)
            x, y, z = np.moveaxis(q, -1, 0)
            return np.stack(
                (
                    cx + r * (np.cos(tilt) * x - np.sin(tilt) * y),
                    cy + r * (np.sin(tilt) * x + np.cos(tilt) * y),
                    cz + r * z,
                ),
                axis=-1,
            )

        def bell(v, a):
            v, a = np.broadcast_arrays(v, a)
            radial = np.sin(v) * (1 + 0.047 * np.sin(16 * a + 0.4 * k) * np.sin(v) ** 6)
            skirt = np.clip((v - 1.10) / 0.60, 0, 1)
            y = 0.73 * np.cos(v) + 0.048 * np.cos(16 * a + 0.4 * k) * skirt**2
            return np.stack((radial * np.cos(a), y, radial * 0.92 * np.sin(a)), axis=-1)

        surface, circuits, frill, arms, hair, organ = [SurfaceBatch() for _ in range(6)]
        a = TAU * np.arange(128)[None, :] / 128
        v = np.linspace(0.002, 1.73, 34)[:, None]
        surface.patch(place(bell(v, a)), reverse=True)
        for j in range(28):
            u = np.linspace(0.19, 1.71, 34)
            angle = (
                TAU * j / 28 + 0.12 * np.sin(1.7 * u + 0.5 * k) + 0.055 * np.sin(5 * u + 0.7 * j)
            )
            circuits.tube(place(bell(u, angle) * 1.004), r * (0.0038 + 0.004 * np.sin(u) ** 2), 6)
            # Meridional canals branch just ahead of the scalloped margin.
            if j % 2 == 0:
                u2 = np.linspace(0.93, 1.70, 18)
                for side in (-1, 1):
                    branch = np.interp(u2, u, angle) + side * 0.129 * ((u2 - 0.93) / 0.77) ** 1.1
                    circuits.tube(place(bell(u2, branch) * 1.006), r * 0.0038, 5)
        ring = np.linspace(0, TAU, 173)
        for vv, rad in ((1.69, 0.010), (1.55, 0.0045)):
            frill.tube(place(bell(vv, ring) * 1.013), r * rad, 7)
        # Four pigmented horseshoe-shaped gonads glow through the bell.
        for j in range(4):
            t = np.linspace(0.20 * np.pi, 1.84 * np.pi, 35)
            angle = j * TAU / 4 + 0.25 * k
            xx = 0.27 + 0.17 * np.cos(t)
            zz = 0.125 * np.sin(t)
            q = np.stack(
                (
                    xx * np.cos(angle) - zz * np.sin(angle),
                    0.19 + 0.078 * np.cos(t),
                    xx * np.sin(angle) + zz * np.cos(angle),
                ),
                axis=-1,
            )
            organ.tube(place(q), r * (0.031 + 0.022 * np.sin(np.linspace(0, np.pi, len(t)))), 8)
        # Ruffled oral arms are folded ribbons, distinct from the very fine marginal tentacles.
        for j in range(5):
            n = 82
            s = np.linspace(0, 1, n)
            alpha = TAU * j / 5 + 0.32 * k + 1.52 * s
            rad = 0.16 + 0.18 * s + 0.10 * np.sin(6.6 * s + 0.5 * j)
            xx = rad * np.cos(alpha) + 0.28 * s**2 + 0.10 * np.sin(8 * s + j) * s
            zz = rad * np.sin(alpha) + 0.16 * s * np.sin(5 * s + j)
            yy = 0.16 - (1.14 + 0.27 * np.sin(j + 0.7 * k)) * s
            uv = np.linspace(-1, 1, 13)
            S, U = np.meshgrid(s, uv, indexing="ij")
            twist = alpha[:, None] + 5 * S + 1.12 * np.sin(8 * S)
            fold = 0.045 * np.sin(56 * S + 3 * U + j) * np.abs(U) ** 1.8
            span = (0.087 + 0.055 * np.sin(np.pi * S)) * (1 - 0.82 * S) * U
            q = np.stack(
                (
                    xx[:, None] + span * np.cos(twist) + fold * np.sin(twist),
                    yy[:, None] + 0.045 * np.sin(45 * S + 3 * U) * np.abs(U) ** 1.6,
                    zz[:, None] + span * np.sin(twist) - fold * np.cos(twist),
                ),
                axis=-1,
            )
            arms.patch(place(q), wrap=False)
            for ii in (0, -1):
                frill.tube(place(q[:, ii]), r * 0.005, 5)
        for j in range(42):
            alpha = TAU * j / 42 + 0.023 * rng.normal()
            base = bell(1.69, alpha)
            s = np.linspace(0, 1, 48)
            length = rng.uniform(0.62, 2.48)
            spread = rng.uniform(-0.34, 0.16)
            q = np.stack(
                (
                    base[0]
                    + spread * np.cos(alpha) * s
                    + 0.30 * s**2
                    + (0.024 + 0.059 * s) * np.sin(10 * s + 1.7 * j),
                    base[1] - length * s,
                    base[2] + spread * np.sin(alpha) * s + 0.092 * s * np.sin(9 * s + 1.2 * j),
                ),
                axis=-1,
            )
            hair.tube(place(q), r * (0.0084 * (1 - 0.84 * s)), 5)
        cool = k % 2 == 0
        cyan = np.array((0.12, 1.75, 2.65)) if cool else np.array((1.85, 0.33, 0.68))
        peach = np.array((2.30, 0.42, 0.49)) if cool else np.array((0.28, 1.4, 1.75))
        tissue = {
            "type": "blendbsdf",
            "weight": 0.40,
            "bsdf_0": {"type": "thindielectric", "int_ior": 1.22, "ext_ior": 1.0},
            "bsdf_1": finish((0.17, 0.54, 0.66) if cool else (0.63, 0.22, 0.38), 0.32),
        }
        entries = [
            ("bell", surface, tissue, None, 0.14),
            ("canals", circuits, finish((0.22, 0.64, 0.65), 0.37), cyan * 0.39, 0.37),
            ("lace", frill, finish((0.56, 0.36, 0.48), 0.43), peach * 0.37, 0.43),
            (
                "arms",
                arms,
                {
                    "type": "twosided",
                    "bsdf": finish((0.49, 0.31, 0.43) if cool else (0.32, 0.48, 0.56), 0.42),
                },
                None,
                0.42,
            ),
            (
                "threads",
                hair,
                finish((0.34, 0.56, 0.63) if cool else (0.57, 0.32, 0.49), 0.43),
                None,
                0.43,
            ),
            ("core", organ, finish((0.72, 0.38, 0.31), 0.29), peach * 0.64, 0.29),
        ]
        names = []
        for suffix, geo, mat, emission, roughness in entries:
            name = f"medusa{k}_{suffix}"
            sc[name] = geo.mesh(name, mat, emission)
            guides[name] = roughness
            names.append(name)
        groups.append(names)
        beams.append((cyan, peach))

    for k, (center, radius) in enumerate(zip(centers, radii, strict=True)):
        add_medusa(k, center, radius)

    # Silt grains at several depths intercept the moving pencil lights.
    particles = SurfaceBatch()
    for _ in range(440):
        x, y, z = rng.uniform([-3.8, -0.4, -1.7], [3.8, 4.6, 6])
        rr = rng.uniform(0.0028, 0.0095)
        a = TAU * np.arange(6) / 6
        rings = [
            np.column_stack(
                (x + rad * rr * np.cos(a), np.full(6, y + dy * rr), z + rad * rr * np.sin(a))
            )
            for rad, dy in ((0.05, -1), (1, 0), (0.05, 1))
        ]
        particles.patch(rings)
    sc["marine_snow"] = particles.mesh("marine_snow", finish((0.40, 0.53, 0.60), 0.62))
    for j in range(3):
        sc[f"dive_lamp{j}"] = spotlight(
            [0, 5, -2], [0.1, 1, 0], (95, 150, 180), 22 + j * 4, 13 + j * 3
        )
        sc[f"dive_lamp{j}"]["medium"] = fog
    built = mi.load_dict(sc)
    anim = RigidAnimator(mi.traverse(built))
    for names in groups:
        for name in names:
            anim.register_shape(name)

    def update(_, p, t):
        u = t / max(1, num_frames - 1)
        camera = shutter(u, 0.38, 0.96)
        p["sensor.to_world"] = T.look_at(
            origin=np.array(origin) + [0.71 * camera, 0.06 * camera, 0.38 * camera],
            target=np.array(target) + [0.11 * camera, 0.05 * camera, 0],
            up=[0, 1, 0],
        )
        transforms = {}
        for k, names in enumerate(groups):
            c = np.asarray(centers[k])
            phase = TAU * (u * (1.60 + 0.16 * k) + 0.21 * k)
            dz = np.sin(phase) - np.sin(TAU * 0.21 * k)
            dy = np.cos(phase) - np.cos(TAU * 0.21 * k)
            scale = 1 + 0.040 * dz
            delta = (
                T.translate([0.085 * dz, 0.090 * dy, 0.049 * dz])
                @ T.translate(c)
                @ T.rotate([0, 0, 1], 3.7 * dz)
                @ T.scale([scale, scale**-1.5, scale])
                @ T.translate(-c)
            )
            for name in names:
                transforms[name] = anim.apply_delta(name, delta)
            cyan, peach = beams[k]
            level = 0.50 + 0.50 * np.tanh(2.2 * np.sin(phase * 1.58))
            p[f"medusa{k}_canals.emitter.radiance.value"] = mi.Color3f(cyan * (0.15 + 0.48 * level))
            p[f"medusa{k}_core.emitter.radiance.value"] = mi.Color3f(
                peach * (0.32 + 0.67 * (1 - level))
            )
        anim.params.update()
        for j in range(3):
            a = TAU * (u * (1.27 + 0.24 * j) + 0.31 * j)
            loc = [(-1) ** j * (1.92 + 0.40 * np.sin(a)), 3.28 + 0.47 * j, -2.61 + 1.32 * j]
            aim = [
                0.98 * np.sin(a + 0.4 * j),
                1.52 + 0.58 * np.cos(a),
                0.30 + 0.65 * np.sin(1.3 * a),
            ]
            p[f"dive_lamp{j}.to_world"] = spot_pose(loc, aim)
            f = 0.5 + 0.5 * np.tanh(2.4 * np.sin(1.56 * a))
            c = (1 - f) * np.array([0.095, 0.69, 1.0]) + f * np.array([1.0, 0.22, 0.44])
            p[f"dive_lamp{j}.intensity.value"] = mi.Color3f((60 + 26 * j) * c)
        return transforms

    return (
        built,
        update,
        guides,
        {
            "base_seed": 16042,
            "description": "Moon jellyfish with translucent fluted bells and pulsing radial canals crossing moving dive lamps",
            "challenge": "Independent bioluminescence pulses, refractive parallax, moving shafts in water and subpixel tentacle disocclusion",
        },
    )
