"""Analytic training-only layers for sparse path hits and moving edges.

Each paired frame contains the same radiance field. Independent noisy views
have the same conditional mean as the target, including fractional edge pixels.
No evaluation imagery or vendor output is used.
"""

import math

import torch


def bevel_pair(batch, frames, size, device):
    """Train on beveled transmissive solids with time-varying colored lighting.

    The face and its environment can have almost identical illumination. The
    sign of the narrow rim is independent of the transmitted background.
    """

    def draw(lo=0.0, hi=1.0, c=1):
        return torch.empty(batch, 1, 1, 1, c, device=device).uniform_(lo, hi)

    x = torch.arange(size, device=device)[None, None, None, :, None] - size / 2
    y = x.transpose(2, 3)
    t = torch.arange(frames, device=device)[None, :, None, None, None] - frames / 2
    vx = draw(-1.6, 1.6) * (draw() > 0.27)
    vy = draw(-1.2, 1.2) * (draw() > 0.27)
    angle = draw(-math.pi, math.pi)
    dx, dy = angle.cos(), angle.sin()
    u = dx * (x - t * vx) + dy * (y - t * vy)
    v = dx * (y - t * vy) - dy * (x - t * vx)
    bend = draw(-0.02, 0.02)
    d = u + bend * v.square() + draw(-22, 22)
    width = torch.exp2(draw(-0.3, 3.2))
    inner = d - width
    coverage = (d + 0.5).clamp(0, 1)
    flat = (inner + 0.5).clamp(0, 1)
    rim = coverage - flat
    solid = (d >= 0).float()
    side = solid * (inner < 0)
    rough = draw(0.035, 0.49) * solid + draw(0.45, 1.0) * (1 - solid)
    # A delta or glossy transmissive lobe has no diffuse albedo.
    tint = draw(0.05, 0.88, 3)
    albedo = tint * (1 - solid) + draw(0.04, 0.84, 3) * solid * (draw() < 0.18)
    slope = (angle + torch.atan(2 * bend * v)).expand_as(d)
    tilt = draw(-0.56, 0.56)
    bevel = draw(-1.12, 1.12)
    theta = (tilt + bevel * side).clamp(-1.47, 1.47)
    face = torch.cat(
        [slope.cos() * theta.sin(), slope.sin() * theta.sin(), -theta.cos()], -1
    )
    back = torch.nn.functional.normalize(draw(-1, 1, 3), dim=-1)
    normal = torch.where(solid.bool(), face, back)
    depth = draw(2.5, 6.1) + 0.007 * (tilt * u + bevel * inner.clamp_max(0) * side)
    depth = depth + (1 - solid) * draw(0.1, 4)
    flow = torch.cat((-vx, -vy), -1) * (solid + (1 - solid) * draw(0, 1))
    guides = torch.cat((albedo, normal, depth, rough, flow), -1)

    gradient = x * draw(-0.05, 0.05) + y * draw(-0.045, 0.045)
    sweep = (gradient + t * draw(-0.22, 0.22) + draw(-3, 3)).sin()
    lamp = torch.exp2(draw(-1.8, 1.3, 3) + draw(-1.6, 1.6, 3) * sweep)
    far = lamp * tint
    transmitted = far * torch.exp2(draw(-0.9, 0.9, 3))
    flare = (v * draw(0.025, 0.19) + t * draw(-0.18, 0.18)).sin()
    specular = torch.exp2(draw(-2.8, 2.5) + flare * draw(0.2, 1.8))
    edge = transmitted * specular + lamp * draw(0, 0.45)
    haze = lamp * draw(0.01, 0.25)
    clean = far * (1 - coverage) + edge * rim + transmitted * flat + haze
    chance = torch.exp2(draw(-5.1, -1.6))
    floor = torch.exp2(draw(-8.2, -2.0))

    def observe():
        event = torch.rand_like(coverage)
        path = torch.where(
            event < flat, transmitted, torch.where(event < coverage, edge, far)
        )
        p = chance * torch.where(event < coverage, 1.0, 1.9)
        hit = (torch.rand_like(p) < p).float() / p
        scatter = torch.rand_like(p).pow(2) * 3
        return (path * (floor + (1 - floor) * hit) + haze) * scatter

    data = torch.cat([torch.cat([observe(), guides], -1) for _ in range(2)])
    return data.movedim(-1, 2), clean.movedim(-1, 2)


def layered_pair(batch, frames, size, device):
    """Translate a curved glossy film over independently animated light.

    Vary foreground coverage and highlights at subpixel scale. The surface
    defines motion and guides while the transmitted signal can drift through it.
    """
    b = batch
    shape = (b, frames, size, size, 1)

    def draw(lo=0.0, hi=1.0, c=1):
        return torch.empty(b, 1, 1, 1, c, device=device).uniform_(lo, hi)

    x = torch.arange(size, device=device)[None, None, None, :, None] - size / 2
    y = x.transpose(2, 3)
    t = torch.arange(frames, device=device)[None, :, None, None, None] - frames / 2
    angle = draw(-math.pi, math.pi)
    dx, dy = angle.cos(), angle.sin()
    u, v = x * dx + y * dy, y * dx - x * dy
    speed = draw(-3.8, 3.8)
    drift = draw(-1.3, 1.3)
    width = torch.exp2(draw(1.0, 5.3))
    period = width * 2 + draw(6, 31)
    curve = draw(-0.013, 0.013)
    center = u - speed * t - curve * (v - drift * t).square() + draw(-22, 22)
    d = (center + period / 2).remainder(period) - period / 2
    coverage = (width + 0.5 - d.abs()).clamp(0, 1)
    hit = (coverage > 0.5).float()
    slope = (d / width).clamp(-1, 1)
    nz = (1 - slope.square()).clamp_min(0).sqrt()
    face = torch.cat((dx * slope, dy * slope, -nz), -1)
    back = torch.nn.functional.normalize(draw(-0.6, 0.6, 3), dim=-1)
    normal = torch.where(hit.bool(), face, back)
    rough = draw(0.03, 0.6) * hit + draw(0.04, 0.84) * (1 - hit)
    depth = draw(2.4, 9.0) + draw(0.6, 4.1) * (1 - hit) - nz * draw(0.1, 0.6)
    a = draw(0.05, 0.95, 3)
    albedo = a * hit + draw(0.02, 0.8, 3) * (1 - hit)
    flow = torch.cat([speed * dx - drift * dy, speed * dy + drift * dx], -1)
    guides = torch.cat([albedo, normal, depth, rough, -flow * hit], dim=-1)

    # Vary the strength of the link from material to visible color. Broad
    # lighting and fine occluded ridges travel independently of the first hit.
    env = torch.exp2(draw(-2, 0.6, 3) + draw(0.1, 1.8) * (0.065 * v + 0.1 * t).sin())
    ridge = (v * draw(0.11, 0.55) + u * draw(-0.23, 0.23) + t * draw(-0.4, 0.4)).sin()
    behind = env + torch.exp2(draw(-2, 2.6, 3)) * ridge.relu().pow(draw(3, 21))
    base = a * torch.exp2(draw(-1.4, 1.1, 3)) * (0.25 + 0.75 * nz)
    glint = torch.exp(-draw(13, 110) * (slope - draw(-0.9, 0.9)).square())
    shining = glint * torch.exp2(draw(-1, 3.2, 3))
    transmit = draw(0, 0.87) * (draw() > 0.34)
    front = base + shining + behind * transmit * nz
    target = behind + coverage * (front - behind)
    # Most individual samples carry almost no energy. Give glints distinct
    # path statistics. All random multipliers have unit expectation.
    p = torch.exp2(draw(-5.3, -1.5))
    floor = torch.exp2(draw(-11, -2.0))

    def observe():
        event = torch.rand(shape, device=device) < coverage
        path = torch.where(event, front, behind)
        amplitude = torch.rand(shape, device=device).pow(2) * 3
        chance = p + event * glint * 0.12
        spike = (torch.rand(shape, device=device) < chance).float() / chance
        return path * amplitude * (floor + (1 - floor) * spike)

    data = torch.cat([torch.cat([observe(), guides], -1) for _ in range(2)])
    return data.movedim(-1, 2), target.movedim(-1, 2)


def material_pair(batch, frames, size, device, pigment=False):
    b, t, h, w = batch, frames, size, size
    shape = (b, t, h, w, 1)

    def draw(lo=0.0, hi=1.0, c=1):
        return torch.empty(b, 1, 1, 1, c, device=device).uniform_(lo, hi)

    def color():
        return torch.exp2(draw(-1.6, 1.3, 3))

    x = torch.arange(w, device=device)[None, None, None, :, None] - w / 2
    y = torch.arange(h, device=device)[None, None, :, None, None] - h / 2
    phase = torch.arange(t, device=device)[None, :, None, None, None] - t / 2
    angle = draw(0, math.pi)
    dx, dy = angle.cos(), angle.sin()
    v = y * dx - x * dy
    speed = draw(-2.2, 2.2) * (draw() > 0.15)
    u = dx * x + dy * y - speed * phase
    period = draw(9, 43)
    offset = draw(-30, 30) + draw(0, 7) * torch.sin(v * draw(0.026, 0.17))
    d = (u - offset + period / 2).remainder(period) - period / 2
    width = torch.minimum(period * 0.74, torch.exp2(draw(-0.40, 4.6)))
    if pigment:
        # A denser moving family for the same random draws. No stored images.
        pitch = period * 0.57
        d = (u - offset + pitch * 0.5).remainder(pitch) - pitch * 0.5
        width = torch.minimum(width, pitch * 0.61)
    coverage = (width * 0.5 + 0.5 - d.abs()).clamp(0, 1)
    surface = (coverage > 0.5).float()
    # Animated broad lighting runs through the geometry. The modulation
    # inside a band varies independently of the boundary contrast.
    slow = torch.sin(
        x * draw(0.02, 0.13) + y * draw(0.01, 0.17) + phase * draw(-0.17, 0.17)
    )
    fast = torch.cos(u * draw(0.13, 0.41) + v * draw(-0.21, 0.21))
    light = torch.exp2(slow * draw(0.1, 1.3) + fast * draw(0, 0.62))
    a = draw(0.11, 0.75, 3)
    bmat = draw(0.08, 0.9, 3)
    base = color() * torch.exp2(draw(-1.8, 1.0)) * light
    other = color() * torch.exp2(draw(-2.0, 2.7)) * (1 + 0.58 * fast)
    target = base + (other - base) * coverage

    def observe():
        # Independent visibility, a diffuse term and occasional bright paths.
        path = torch.where(torch.rand(shape, device=device) < coverage, other, base)
        p = chance
        hit = (torch.rand(shape, device=device) < p).float() / p
        sparkle = (torch.rand(shape, device=device) < 0.01).float() * 100
        return path * (direct + (1 - direct) * (0.95 * hit + 0.05 * sparkle))

    chance = draw(0.06, 0.91)
    direct = draw(0, 0.30) * (draw() < 0.4)
    # Reflected motion has no first-hit flow or corresponding material edge.
    visible = (draw() < 0.66).float()
    indicator = surface * visible
    albedo = a + (bmat - a) * indicator
    albedo = albedo * (draw() < 0.88)
    if pigment:
        # Give neighboring diffuse layers shared incident light. Keep the
        # original uncorrelated reflection-only cases and the same path noise.
        incident = base * 2.2
        backdrop = incident * a
        painted = incident * bmat * (1 + 0.24 * fast)
        base = torch.where(visible.bool(), backdrop, base)
        other = torch.where(visible.bool(), painted, other)
        target = base + (other - base) * coverage
    shape_slope = 0.79 * (2 * d / width).clamp(-1, 1) * indicator
    normal = torch.cat(
        (dx * shape_slope, dy * shape_slope, -torch.sqrt(1 - shape_slope.square())),
        dim=-1,
    )
    depth = draw(1.7, 9) - indicator * draw(0, 1.6)
    rough = draw(0.015, 0.6) + indicator * draw(-0.12, 0.34)
    flow = speed * indicator * torch.cat((-dx, -dy), -1)
    guide = torch.cat((albedo, normal, depth, rough.clamp(0, 1), flow), -1)
    paired = torch.cat([torch.cat([observe(), guide], -1) for _ in range(2)], 0)
    return paired.movedim(-1, 2), target.movedim(-1, 2)


def sparse_pair(x, ref):
    """Relight real *training* geometry and draw two unbiased, high-variance paths.

    The procedural illumination can follow grazing normals or cut across
    material edges. All quantities dependent on the clean film stay here.
    """
    b, t, _, h, w = ref.shape

    def draw(lo=0.0, hi=1.0, c=1):
        return torch.empty(b, 1, c, 1, 1, device=ref.device).uniform_(lo, hi)

    guide = x[:b, :, 3:]
    albedo, normal = guide[:, :, :3], guide[:, :, 3:6]
    exposure = ref.mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-5)
    light = torch.nn.functional.normalize(draw(-1, 1, 3), dim=2)
    cosine = (normal * light).sum(2, keepdim=True)
    lobe = torch.exp(-draw(2, 16) * (cosine - draw(-0.6, 0.6)).square())
    tint = torch.exp2(draw(-1.6, 1.6, 3))
    diffuse = draw(0.04, 0.44) + albedo * draw(0.35, 2.1)
    field = (diffuse * (0.25 + 0.75 * lobe) + draw(0.05, 0.45)) * tint
    # Mix known geometry-dependent illumination with the original indirect
    # transport. Both sources contribute to the supervised scene.
    clean = ref * draw(0.15, 1.3) + exposure * field * draw(0.2, 2.3)
    p = torch.exp2(draw(-5.4, -1.7))
    base = draw(0.0, 0.08)

    def sample():
        shape = (b, t, 1, h, w)
        hit = (torch.rand(shape, device=ref.device) < p).float() / p
        floor = torch.rand(shape, device=ref.device).pow(4) * 5
        flash = (torch.rand(shape, device=ref.device) < 0.004).float() * 250
        return clean * (base * floor + (1 - base) * (0.93 * hit + 0.07 * flash))

    pair = torch.cat([torch.cat([sample(), guide], dim=2) for _ in range(2)])
    return pair, clean


def fluted_pair(batch, frames, size, device):
    """Grooved glossy reflectors, generated in screen space without scene assets.

    A changing broad environment is reflected in smooth or sharp relief.
    The noisy paths are sparse at grazing angles. Geometry and flow refer to
    the substrate even as specular illumination travels across the grooves.
    """
    shape = (batch, frames, size, size, 1)

    def draw(lo=0.0, hi=1.0, c=1):
        return torch.empty(batch, 1, 1, 1, c, device=device).uniform_(lo, hi)

    x = torch.arange(size, device=device)[None, None, None, :, None] - size / 2
    y = x.transpose(2, 3)
    t = torch.arange(frames, device=device)[None, :, None, None, None] - frames / 2
    vx, vy = draw(-2.2, 2.2), draw(-1.7, 1.7)
    theta = draw(-1.35, 1.35)
    u = (x - vx * t) * theta.cos() + (y - vy * t) * theta.sin()
    v = (y - vy * t) * theta.cos() - (x - vx * t) * theta.sin()

    def ridge(coord, period):
        dist = (coord + draw(0, size) + period / 2).remainder(period) - period / 2
        radius = torch.minimum(period * 0.3, draw(0.7, 3.8))
        ramp = (1 - dist.abs() / radius).relu()
        return ramp, ramp * dist.sign()

    width = draw(6, 38)
    a, du = ridge(u + 2 * (v * draw(0.01, 0.13)).sin(), width)
    b, dv = ridge(v + draw(-0.3, 0.3) * u, draw(9, 53))
    use = draw() > 0.35
    dv = dv * use
    crest = torch.maximum(a, b * use)
    slope = draw(0.55, 2.6)
    normal = torch.cat(
        [
            slope * (theta.cos() * du - theta.sin() * dv),
            torch.ones_like(u),
            slope * (theta.sin() * du + theta.cos() * dv),
        ],
        dim=-1,
    )
    # Tilt the reflector and rotate the environment by independent amounts.
    normal = torch.nn.functional.normalize(normal + draw(-0.26, 0.26, 3), dim=-1)
    gloss = draw(0.025, 0.36)
    tint = torch.exp2(draw(-1.5, 1.5, 3))
    albedo = draw(0.025, 0.42) * draw(0.5, 1.15, 3) * (1 - 0.55 * crest)
    depth = draw(2, 11) + draw(-0.012, 0.012) * y + 0.06 * crest
    light = torch.nn.functional.normalize(draw(-1.0, 1.0, 3), dim=-1)
    dome = ((normal * light).sum(-1, True) * 0.5 + 0.5).clamp(0, 1)
    drift = draw(-0.24, 0.24, 3) * t
    bands = torch.cos(
        x * draw(0.01, 0.14) + y * draw(0.012, 0.07) + drift + draw(0, 6, 3)
    )
    environment = tint * torch.exp2(bands * draw(0.1, 1.5))
    # Vary cavity occlusion and illumination so a guide does not imply a
    # fixed intensity. Include bright reflected edges as well as dark ones.
    base = environment * (0.28 + 1.25 * dome)
    cavity = (1 - crest * draw(0.32, 1.0)).square()
    glint = draw(0, 0.35) * dome.pow(5) * crest
    clean = (base * cavity + glint + albedo * 0.4) * draw(0.11, 1.5)
    guide = torch.cat(
        [albedo, normal, depth, gloss.expand_as(u), vx.expand_as(u), vy.expand_as(u)],
        dim=-1,
    )
    p = draw(0.018, 0.19)
    direct = draw(0.035, 0.48)

    def observe():
        hit = (torch.rand(shape, device=device) < p).float() / p
        low = torch.rand(shape, device=device).pow(2) * 3
        return clean * (direct * low + (1 - direct) * hit)

    data = torch.cat([torch.cat([observe(), guide], -1) for _ in range(2)])
    # Flow points to the previous crop coordinates.
    data[..., -2:] *= -1
    return data.movedim(-1, 2), clean.movedim(-1, 2)
