"""Full-resolution recurrent radiance and native image synthesis with a contextual encoder."""

import torch
import torch.nn.functional as F
from torch import nn

from rill.layers import layer, log_depth, pad_to, read_history, zero_projection
from temporal_denoiser.model.temporal_filter import frame_scale, reprojection


class ContextAttention(nn.Module):
    """Two heads, each comparing 36 locations on the joint current/history features."""

    def __init__(self, shift=0, normalize=False):
        super().__init__()
        self.shift = shift
        self.normalize = normalize
        self.qkv = nn.Conv2d(48, 96, 1)
        self.out = nn.Conv2d(32, 48, 1)
        zero_projection(self.out)

    def forward(self, x):
        n, _, h, w = x.shape
        features = x
        if self.normalize:
            f = x.float()
            features = (f * torch.rsqrt(f.square().mean(1, True) + 1e-5)).to(x.dtype)
        z = self.qkv(features)
        s = self.shift
        # Replicate at the image boundary so opposite edges cannot interact.
        if s or h % 6 or w % 6:
            z = F.pad(z, (s, (-w - s) % 6, s, (-h - s) % 6), mode="replicate")
        rows, cols = z.shape[-2] // 6, z.shape[-1] // 6
        z = z.reshape(n, 3, 2, 16, rows, 6, cols, 6).permute(1, 0, 4, 6, 2, 5, 7, 3)
        q, k, v = z.reshape(3, -1, 2, 36, 16).unbind(0)
        weights = (q @ k.transpose(-2, -1) * 0.25).softmax(-1)
        mixed = (weights @ v).reshape(n, rows, cols, 2, 6, 6, 16)
        y = mixed.permute(0, 3, 6, 1, 4, 2, 5).reshape(n, 32, rows * 6, cols * 6)
        return x + self.out(y[:, :, s : s + h, s : s + w])


def shifted_context():
    return nn.Sequential(ContextAttention(0, True), ContextAttention(3, True))


class ExtraDecoder(nn.Module):
    """Matched parameter counts at native or one-third resolution."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("native", "context"):
            raise ValueError(mode)
        self.native = mode == "native"
        self.stem = layer(32, 64)
        self.body = nn.ModuleList(
            nn.Sequential(layer(64, 64), nn.Conv2d(64, 64, 3, padding=1))
            for _ in range(2)
        )
        self.out = (
            nn.Conv2d(64, 12, 3, padding=1)
            if self.native
            else nn.ConvTranspose2d(64, 12, 3, stride=3)
        )
        zero_projection(self.out)

    def forward(self, native, local, decoded, context):
        features = torch.cat((native, local, decoded), 1) if self.native else context
        x = self.stem(features)
        for block in self.body:
            x = x + block(x) * 0.5
        return self.out(x).split((8, 4), 1)


def keyed_rgb(old, coverage, key, tagged):
    """Linear interpolation with per-source weight 1 + key_now * key_previous."""
    numer = old + key * tagged[:, :3]
    mass = (coverage + key * tagged[:, 3:4]).clamp_min(0.0)
    # Do not amplify weak support or manufacture coverage outside the film.
    factor = coverage / torch.maximum(coverage, mass).clamp_min(1e-6)
    return numer.clamp_min(0.0) * factor, mass * factor


def gather_surface(image, logits):
    """Per-pixel learned normalized 3x3 kernel shared across color channels."""
    h, w = image.shape[-2:]
    zero = torch.zeros_like(logits[:, :1])
    taps = torch.cat((zero, logits), 1).softmax(1).to(image.dtype).split(1, 1)
    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
    out = image * taps[0]
    for (y, x), weight in zip(
        ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)), taps[1:]
    ):
        out = out + weight * padded[:, :, y : y + h, x : x + w]
    return out


SURF_OPTIONS = {
    "arc": "add_motion",
    "rim": "add_rim",
    "cubic": "use_cubic",
    "overlap": "add_overlap",
    "tide": "add_tide",
    "modulated": "add_modulation",
    "surface": "add_surface",
    "dye": "add_dye",
    "registration": "add_registration",
    "transport": "add_transport",
    "correspondence": "add_correspondence",
    "capacity": "add_capacity",
    "full_grid": "use_full_grid",
    "native_outer": "use_native_outer",
    "velocity": "add_velocity",
    "thin": "reduce_width",
}


class Surf(nn.Module):
    """Every renderer pixel has independent radiance memory and RGB update gates."""

    def __init__(
        self,
        attention=False,
        energy=False,
        compact=False,
        scale_side=1,
        fast_context=False,
        split_display=False,
        recall=False,
        facet=False,
        span=False,
        arc=False,
        rim=False,
        cubic=False,
        overlap=False,
        tide=False,
        modulated=False,
        surface=None,
        dye=False,
        registration=None,
        transport=False,
        correspondence=None,
        capacity=None,
        full_grid=False,
        native_outer=False,
        velocity=None,
        thin=None,
    ):
        super().__init__()
        if fast_context and not compact:
            raise ValueError("The fast context head requires the native shortcut")
        if split_display and not compact:
            raise ValueError("Separate display and memory require a compact stem")
        if recall and (not fast_context or split_display):
            raise ValueError("Recall requires the single-output Swift model")
        if facet and not recall:
            raise ValueError("Facet requires the Recall state")
        if arc and not recall:
            raise ValueError("Motion conditioning requires the Recall state")
        if span and (attention or not recall):
            raise ValueError("Shifted attention requires a Recall backbone")
        self.recall = recall
        self.split_display = split_display
        self.s = 3 if fast_context else 2
        self.config = {
            "family": "surf",
            "attention": attention,
            "energy": energy,
            "compact": compact,
            "scale_side": scale_side,
            "fast_context": fast_context,
            "split_display": split_display,
            "recall": recall,
            "facet": facet,
            "span": span,
            "arc": arc,
        }
        self.scale_side = scale_side
        self.energy = energy
        if energy:
            self.light = nn.Conv2d(6, 48, 3, padding=1)
            zero_projection(self.light)
        # Compact computes a local native prediction in parallel with a context
        # path. It keeps per-pixel reprojection and a native stride-one skip.
        self.compact = compact
        if split_display:
            # One full-resolution convolution produces both the update logits
            # and features for the independent readout. Its initial correction
            # is zero, so a converted model exactly preserves the parent.
            self.stem = nn.Conv2d(16, 16, 3, padding=1)
            self.readout = nn.Conv2d(8, 4, 3, padding=1)
            zero_projection(self.readout)
        else:
            self.stem = nn.Conv2d(16, 8, 3, padding=1) if compact else layer(16, 16)
        self.halfway = nn.Sequential(
            layer(16, 32, 4 if compact else 2, 2), layer(32, 32)
        )
        self.core = nn.Sequential(layer(32, 48, 2, 2), layer(48, 48), layer(48, 48))
        self.wide = nn.Sequential(layer(48, 64, 2, 2), layer(64, 64), layer(64, 48))
        self.attend = ContextAttention() if attention else nn.Identity()
        if span:
            self.attend = shifted_context()
        self.middle = layer(48, 32)
        self.decode = nn.Sequential(
            layer(32, 32), nn.Conv2d(32, 32 if compact else 64, 1), nn.PixelShuffle(2)
        )
        if fast_context:
            # Only the context encoder is strided. A transposed convolution
            # writes all phases directly, avoiding a separate depth-to-space.
            self.halfway[0][0] = nn.Conv2d(16, 32, 5, 3, 1)
            self.decode = nn.Sequential(layer(32, 32), nn.ConvTranspose2d(32, 8, 3, 3))
        self.final = (
            nn.Identity()
            if compact
            else nn.Sequential(layer(16, 16), nn.Conv2d(16, 8, 1))
        )
        self.motion = None
        if arc:
            self.add_motion()
        if facet:
            self.stem = nn.Conv2d(16, 16, 3, padding=1)
            self.decode[-1] = nn.ConvTranspose2d(32, 16, 3, 3)
            self.final = nn.Sequential(nn.LeakyReLU(0.1), nn.Conv2d(16, 8, 1))
        self.rim = None
        if rim:
            self.add_rim()
        if cubic:
            self.use_cubic()
        if overlap:
            self.add_overlap()
        with torch.no_grad():
            head = self.stem if compact else self.final[-1]
            head.bias.zero_()
            head.bias[3:6] = 0.8
            head.bias[6] = -4
        self.dye = self.tag = self.shift = self.transport = None
        self.correspondence = self.extra = None
        self.configure(
            tide=tide,
            modulated=modulated,
            surface=surface,
            dye=dye,
            registration=registration,
            transport=transport,
            correspondence=correspondence,
            capacity=capacity,
            full_grid=full_grid,
            native_outer=native_outer,
            velocity=velocity,
            thin=thin,
        )

    # Checkpoint loading and training conversions must install branches in the
    # same order. Only training resets the CPU RNG around each new projection.
    def configure(self, *, matched=False, **options):
        for name, method in SURF_OPTIONS.items():
            value = options.get(name)
            if value:
                with torch.random.fork_rng(devices=[], enabled=matched):
                    convert = getattr(self, method)
                    if value is True:
                        convert()
                    else:
                        convert(value)

    def reduce_width(self, mode):
        from rill.thin import compress

        compress(self, mode)

    def add_velocity(self, mode):
        from rill.velocity import expand

        if (
            mode not in ("speed", "phase", "relative")
            or not self.recall
            or not self.compact
            or self.extra is not None
            or self.motion is not None
            or self.config.get("velocity")
        ):
            raise ValueError("Need compact Recall without another motion encoder")
        self.stem = expand(self.stem)
        self.halfway[0][0] = expand(self.halfway[0][0])
        self.config["velocity"] = mode

    def _require_native_parent(self):
        if (
            self.s != 3
            or not self.recall
            or self.motion is not None
            or self.config.get("capacity") == "context"
            or self.config.get("overlap")
            or self.config.get("surface")
            or not isinstance(self.attend, nn.Identity)
        ):
            raise ValueError("Native conversion requires a compact 1:3 Recall CNN")

    @torch.no_grad()
    def use_native_outer(self):
        """Keep two native-resolution analysis layers and synthesize directly at 1:1."""
        self._require_native_parent()
        entry = self.halfway[0][0]
        entry.stride = (1, 1)
        entry.padding = (2, 2)
        self._native_head()
        self.config["native_outer"] = True

    @torch.no_grad()
    def use_full_grid(self):
        """Convert each context layer to a centered stride-one convolution."""
        self._require_native_parent()
        # Preserve parameter count while increasing receptive field. Even
        # kernels use an even dilation to keep the optical center on a pixel.
        for module, dilation in (
            (self.halfway[0][0], 1),
            (self.halfway[1][0], 2),
            (self.core[0][0], 2),
            (self.core[1][0], 3),
            (self.core[2][0], 4),
            (self.wide[0][0], 4),
            (self.wide[1][0], 6),
            (self.wide[2][0], 7),
            (self.middle[0], 3),
            (self.decode[0][0], 2),
        ):
            module.stride = (1, 1)
            module.dilation = (dilation, dilation)
            module.padding = ((module.kernel_size[0] - 1) * dilation // 2,) * 2
        if self.energy:
            self.light.padding = self.light.dilation = (3, 3)
        self._native_head()
        self.config["full_grid"] = True

    def _native_head(self):
        # Each of nine neighboring feature vectors can now write this pixel.
        # Start from the mean of their translated synthesis phases.
        old = self.decode[-1]
        head = nn.Conv2d(32, old.out_channels, 3, padding=1).to(old.weight)
        head.weight.copy_(old.weight.transpose(0, 1).flip((-2, -1)) / 9)
        head.bias.copy_(old.bias)
        self.decode[-1] = head
        self.s = 1

    def add_capacity(self, mode):
        if (
            not self.recall
            or self.s != 3
            or self.stem.out_channels != 8
            or self.decode[-1].out_channels != 8
            or self.extra is not None
        ):
            raise ValueError("The matched decoders require a native 8-channel shortcut")
        self.extra = ExtraDecoder(mode).to(self.stem.weight)
        self.config["capacity"] = mode

    def add_correspondence(self, mode):
        from rill.correspondence import Correspondence

        if not self.recall or any(
            self.config.get(k)
            for k in (
                "registration",
                "transport",
                "cubic",
                "tide",
                "rim",
                "surface",
                "correspondence",
            )
        ):
            raise ValueError("Correspondence needs a single unmodified Recall history")
        self.correspondence = Correspondence(mode).to(self.stem.weight)
        self.config["correspondence"] = mode

    def add_transport(self):
        """Learn the coordinate system of the three colors in recurrent memory."""
        if (
            not self.recall
            or self.transport is not None
            or self.tag is not None
            or self.config.get("tide")
            or self.config.get("surface")
        ):
            raise ValueError("Transport needs an untagged, single RGB history")
        # A local material feature can change instantly under motion while
        # the incident light is shared. Identity initializes from Recall.
        self.transport = nn.Conv2d(8, 3, 1, bias=False).to(self.stem.weight)
        nn.init.zeros_(self.transport.weight)
        self.config["transport"] = True

    @torch.no_grad()
    def add_registration(self, mode):
        if (
            mode not in ("key", "shift", "both")
            or self.config.get("registration")
            or not self.recall
            or self.rim is not None
            or self.config.get("tide")
            or self.config.get("cubic")
            or self.config.get("surface")
        ):
            raise ValueError("Registration needs a bilinear six-channel Recall model")
        # Compare pointwise material descriptors before opposite sides of a
        # discontinuity collapse to a single RGB observation.
        if mode in ("key", "both"):
            self.tag = nn.Sequential(
                nn.Conv2d(8, 8, 1), nn.LeakyReLU(0.1), nn.Conv2d(8, 1, 1, bias=False)
            ).to(self.stem.weight)
        if mode in ("shift", "both"):
            self.shift = nn.Sequential(layer(8, 8), nn.Conv2d(8, 2, 1)).to(
                self.stem.weight
            )
            zero_projection(self.shift[-1])
        self.config["registration"] = mode

    @torch.no_grad()
    def add_dye(self):
        if not self.recall or self.dye is not None:
            raise ValueError("Material synthesis needs a Recall model")
        # One slowly varying, context-dependent response per color channel.
        self.dye = nn.Conv2d(32, 3, 3, padding=1).to(self.stem.weight)
        zero_projection(self.dye)
        self.config["dye"] = True

    @torch.no_grad()
    def add_surface(self, mode):
        if mode not in ("prior", "display"):
            raise ValueError(mode)
        # Reuse the expansion, then dedicate the second eight features to
        # affinity prediction. One logit per neighbor, center is the origin.
        self.add_modulation()
        del self.config["modulated"]
        self.config["surface"] = mode
        self.affinity = nn.Conv2d(8, 8, 1).to(self.stem.weight)
        self.affinity.weight.zero_()
        self.affinity.bias.fill_(-4.5)

    @torch.no_grad()
    def add_modulation(self):
        """Let the context choose a signed response to local full-res features."""
        if (
            not self.recall
            or self.config.get("facet")
            or self.config.get("modulated")
            or self.config.get("surface")
            or self.config.get("overlap")
            or self.config.get("tide")
            or self.rim is not None
        ):
            raise ValueError("Modulation expects the original Recall stem and decoder")
        # A local material or normal boundary can be bright against one
        # background and dark against another. Start with zero context gains.
        conv = nn.Conv2d(16, 16, 3, padding=1).to(self.stem.weight)
        conv.weight[:8].copy_(self.stem.weight)
        conv.bias[:8].copy_(self.stem.bias)
        dec = nn.ConvTranspose2d(32, 16, 3, 3).to(self.stem.weight)
        dec.weight[:, :8].copy_(self.decode[-1].weight)
        dec.weight[:, 8:].zero_()
        dec.bias[:8].copy_(self.decode[-1].bias)
        dec.bias[8:].zero_()
        self.stem = conv
        self.decode[-1] = dec
        self.config["modulated"] = True

    @torch.no_grad()
    def add_tide(self):
        """Learn a fast estimate, a slow RGB memory and their per-pixel mixture."""
        if (
            not self.recall
            or not self.energy
            or self.rim is not None
            or self.config.get("tide")
            or self.config.get("facet")
            or self.config.get("cubic")
        ):
            raise ValueError("Tide expects the six-channel, linear Recall decoder")
        # Share the fast gate across RGB. Repurpose the other two rows to
        # control the long exposure and its contribution to the displayed RGB.
        for rows in (
            self.stem.weight,
            self.stem.bias,
            self.decode[-1].weight.transpose(0, 1),
            self.decode[-1].bias,
        ):
            rows[3].copy_(rows[3:6].mean(0))
            rows[4:6].zero_()
        self.stem.bias[4] = 2.4
        self.stem.bias[5] = 0.0
        self.config["tide"] = True

    def use_cubic(self):
        if not self.recall or self.rim is not None:
            raise ValueError("Cubic feedback expects the six-channel Recall state")
        self.config["cubic"] = True

    @torch.no_grad()
    def add_overlap(self):
        # Preserve the old nonoverlapping 3x3 prediction. The new perimeter
        # allows each cell to contribute to the output of its neighbors.
        old = self.decode[-1]
        if (
            not self.recall
            or not isinstance(old, nn.ConvTranspose2d)
            or old.kernel_size != (3, 3)
        ):
            raise ValueError("Expected a disjoint 3x3 Recall decoder")
        new = nn.ConvTranspose2d(old.in_channels, old.out_channels, 5, 3, 1).to(
            old.weight
        )
        new.weight.zero_()
        new.weight[:, :, 1:4, 1:4].copy_(old.weight)
        new.bias.copy_(old.bias)
        self.decode[-1] = new
        self.config["overlap"] = True

    def add_motion(self):
        if not self.recall or self.motion is not None:
            raise ValueError(
                "Start Arc from a Recall-family CNN without motion features"
            )
        self.motion = nn.Conv2d(4, 32, 5, 3, 1, bias=False).to(self.stem.weight)
        nn.init.zeros_(self.motion.weight)
        self.config["arc"] = True

    def add_rim(self):
        if not self.recall or self.rim is not None:
            raise ValueError("Rim needs a Recall model without a detail track")
        # A separate, signed display feature and its own temporal gate. The
        # full-resolution lighting estimate never integrates this correction.
        self.rim = nn.Conv2d(8, 2, 3, padding=1).to(self.stem.weight)
        zero_projection(self.rim)
        self.config["rim"] = True

    def empty_state(self, color):
        if self.correspondence is not None:
            return color.new_zeros(
                color.shape[0], self.correspondence.channels, *color.shape[-2:]
            )
        return color.new_zeros(
            color.shape[0],
            10
            if self.tag is not None
            else 9
            if self.config.get("tide")
            else 7
            if self.rim is not None
            else 6
            if self.recall
            else 5,
            *color.shape[-2:],
        )

    def forward(self, color, albedo, normal, depth, roughness, motion_vectors, history):
        h, w = color.shape[-2:]
        z = log_depth(depth)
        if self.tag is not None or self.shift is not None or self.transport is not None:
            descriptor = torch.cat((albedo, normal, z * 0.2, roughness), 1).to(
                self.stem.weight.dtype
            )
            if self.tag is not None:
                key = (self.tag(descriptor).float() * 6.0).tanh()
            if self.shift is not None:
                motion_vectors = motion_vectors + self.shift(descriptor).float().tanh()
            if self.transport is not None:
                # The positive scale is predicted even at zero diffuse albedo.
                factor = (1.2 * (4 * self.transport(descriptor).float()).tanh()).exp()
        grid, _ = reprojection(motion_vectors)
        cubic = self.config.get("cubic", False)
        matcher = self.correspondence
        if matcher is not None:
            descriptor = torch.cat((albedo, normal, z * 0.2, roughness), 1)
            query = matcher.project(descriptor.to(self.stem.weight.dtype))
            prev = matcher.read(history, grid, motion_vectors, query)
        else:
            prev = read_history(history, grid, cubic)
        if self.rim is not None:
            prev, old_detail = prev.split((6, 1), 1)
        tide = self.config.get("tide", False)
        if tide:
            prev, long_rgb = prev.split((6, 3), 1)
        if self.tag is not None:
            prev, tagged = prev.split((6, 4), 1)
        if self.recall:
            old, old_z, coverage, hidden = prev.split((3, 1, 1, 1), 1)
            if self.transport is not None:
                old = old * factor
            if self.tag is not None:
                old, coverage = keyed_rgb(old, coverage, key, tagged)
            if cubic:
                # Cubic interpolation has negative lobes. Keep the HDR log
                # and the geometric coverage in their valid domains.
                old = old.clamp_min(0)
                coverage = coverage.clamp(0, 1)
            # Encode the learned feature around the valid-history level.
            # Retain exact geometric coverage for the radiance update below.
            hint = coverage + hidden
        else:
            old, old_z, coverage = prev.split((3, 1, 1), 1)
            hint = coverage
        # Average only for the single exposure scalar. The renderer pixels sent
        # to both encoders and to the history update stay at native resolution.
        meter = color
        flat_grid = self.config.get("full_grid", False)
        if flat_grid:
            meter = F.avg_pool2d(color, 7, 1, 3, count_include_pad=False)
        elif self.scale_side > 1:
            meter = F.avg_pool2d(
                color, self.scale_side, self.scale_side, ceil_mode=True
            )
        scale = frame_scale(meter).clamp_min(1e-8)
        now = torch.log1p(color / scale)
        past = torch.log1p(old / scale)
        native = torch.cat(
            (
                now,
                past,
                albedo,
                normal,
                z * 0.2,
                roughness,
                hint,
                (z - old_z).abs().clamp_max(1),
            ),
            1,
        )
        if self.config.get("velocity"):
            from rill.velocity import encode

            native = torch.cat(
                (native, encode(motion_vectors, self.config["velocity"])), 1
            )
        native = native.to(self.halfway[0][0].weight.dtype)
        multiple = 1 if flat_grid else 4 * self.s
        native = pad_to(native, multiple)
        x = self.stem(native)
        if self.motion is None:
            a = self.halfway(native if self.compact else x)
        else:
            # Condition the context encoder on local velocity and the fractional
            # phase of bilinear reprojection. Leave the native shortcut intact.
            speed = (motion_vectors * 0.25).clamp(-1, 1)
            phase = motion_vectors - motion_vectors.floor()
            motion = torch.cat((speed, 4 * phase * (1 - phase)), 1).to(native.dtype)
            motion = pad_to(motion, multiple)
            a = self.halfway[0][0](native) + self.motion(motion)
            a = self.halfway[1](self.halfway[0][1](a))
        b = self.core(a)
        if self.energy and flat_grid:
            old_meter = F.avg_pool2d(old, 7, 1, 3, count_include_pad=False)
            evidence = torch.log1p(torch.cat((meter, old_meter), 1) / scale)
            b = b + self.light(evidence.to(native.dtype))
        elif self.energy:

            def radiance(x):
                x = pad_to(x, multiple)
                if self.config.get("thin") == "outer":
                    # Preserve a six-pixel footprint on the half-size grid.
                    return torch.log1p(
                        F.avg_pool2d(x, 6, 2, 2, count_include_pad=False) / scale
                    )
                return torch.log1p(F.avg_pool2d(x, 2 * self.s, 2 * self.s) / scale)

            # The full-resolution encoder sees the recent estimate. The pooled
            # lighting comparison can look farther back across a noisy patch.
            evidence = torch.cat(
                (radiance(color), radiance(long_rgb if tide else old)), 1
            )
            b = b + self.light(evidence.to(native.dtype))
        if flat_grid:
            combined = b + self.wide(b)
            context = a + self.middle(combined)
        else:
            combined = b + F.interpolate(
                self.attend(self.wide(b)), scale_factor=2, mode="nearest"
            )
            context = a + F.interpolate(
                self.middle(combined), scale_factor=2, mode="nearest"
            )
        decoded = self.decode(context)
        if self.split_display:
            x, local = x.chunk(2, 1)
            residual = self.readout(F.leaky_relu(local + decoded, 0.1))
        surface = self.config.get("surface")
        if surface:
            x, local = x.chunk(2, 1)
            decoded, spatial = decoded.chunk(2, 1)
            kernel = self.affinity(F.leaky_relu(local + spatial, 0.1))[
                :, :, :h, :w
            ].float()
            if surface == "prior":
                # Track validity mass with history at image boundaries.
                old, coverage = gather_surface(
                    torch.cat((old, coverage), 1), kernel
                ).split((3, 1), 1)
        if self.config.get("modulated"):
            x, local = x.chunk(2, 1)
            decoded, coeff = decoded.chunk(2, 1)
            decoded = decoded + coeff * local
        fused = self.final(x + decoded)
        if self.extra is not None:
            changes, display = self.extra(native, x, decoded, context)
            fused = fused + changes
        logits = fused[:, :, :h, :w].float()
        value, retain, copy, brightness = logits.split((3, 3, 1, 1), 1)
        # Recall folds the shared exposure into the three linear output rows
        # at conversion time. The fourth row then learns a recurrent feature.
        log_value = value if self.recall else value + brightness
        candidate = scale * log_value.clamp(-12.0, 10.0).exp()
        new = candidate + copy.sigmoid() * (color - candidate)
        if tide:
            retain, persist, read = retain.split(1, 1)
        rgb = (new + retain.sigmoid() * (old - coverage * new)).clamp_min(0)
        stored = rgb if self.transport is None else rgb / factor
        fields = [stored, z, torch.ones_like(z)]
        if self.recall:
            fields.append(brightness.tanh())
        if matcher is not None:
            fields.extend(matcher.pack(rgb, query))
        if self.tag is not None:
            fields.extend((rgb * key, key))
        if tide:
            # Each exposure reprojects its own RGB. Only the displayed output
            # mixes them. A cold start uses the new estimate for both paths.
            slow = (rgb + persist.sigmoid() * (long_rgb - coverage * rgb)).clamp_min(0)
            fields.append(slow)
            rgb = rgb + read.sigmoid() * (slow - rgb)
        if self.rim is not None:
            # The recurrent scalar can follow the primary surface while RGB
            # carries lighting behind it. The network chooses both lifetimes.
            pair = self.rim(F.leaky_relu(fused.to(self.rim.weight.dtype), 0.1))[
                :, :, :h, :w
            ].float()
            local, gate = pair.chunk(2, 1)
            local = local.tanh()
            detail = local + gate.sigmoid() * (old_detail - coverage * local)
            fields.append(detail)
            rgb = rgb * detail.exp()
        state = torch.cat(fields, 1)
        if self.dye is not None:
            # Use local material contrast only for display. Learned negative
            # gains can handle a bright transmission against a diffuse wall.
            response = self.dye(context).float()
            if self.s != 1:
                response = F.interpolate(
                    response,
                    scale_factor=self.s,
                    mode="bilinear",
                    align_corners=False,
                )[:, :, :h, :w]
            elif h % multiple or w % multiple:
                response = response[:, :, :h, :w]
            guide = torch.log1p(4 * albedo)
            detail = guide - F.avg_pool2d(guide, 3, 1, 1, count_include_pad=False)
            rgb = rgb * (response.tanh() * detail).exp()
        if matcher is not None and matcher.mode == "local":
            rgb = matcher.display(rgb, query, context, self.s)
        if self.extra is not None:
            tone, exposure = display[:, :, :h, :w].float().split((3, 1), 1)
            rgb = rgb * (tone + exposure).tanh().exp()
        if surface == "display":
            # Keep the new spatial reconstruction out of the feedback loop.
            rgb = gather_surface(rgb, kernel)
        if self.split_display:
            # The displayed image may contain a rapid detail response that
            # never enters next frame's memory. Match log(1 + RGB / scale).
            detail, intensity = residual[:, :, :h, :w].float().split((3, 1), 1)
            gain = (detail + intensity).clamp(-3, 3).exp()
            rgb = (rgb + (rgb + scale) * (gain - 1)).clamp_min(0)
        return rgb, state
