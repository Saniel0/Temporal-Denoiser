"""Calibrate explicit INT8 convolution inputs on recurrent training sequences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, version_converter

from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT


def training_frames(names, rng):
    for i, name in enumerate(names):
        path = ROOT / "train" / f"{name}_{i % 2}.npz"
        with np.load(path, allow_pickle=False) as data:
            spp = (1, 4)[i % 2]
            indexes = rng.choice(8, spp, replace=False)
            rgb = data["samples_8spp"][:8, indexes].mean(1, dtype="f4")
            guides = [
                data[k][:8]
                for k in ("albedo", "normal", "depth", "roughness", "motion_vectors")
            ]
        parts = [a[..., None] if a.ndim == 3 else a for a in [rgb, *guides]]
        yield np.concatenate(parts, axis=-1, dtype="f4").transpose(0, 3, 1, 2)


def calibrate(model, inputs, names, rng, weight_ranges):
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    for x in inputs:
        probe.graph.output.append(
            helper.make_tensor_value_info(x, TensorProto.FLOAT16, None)
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        probe.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    samples = {key: [] for key in inputs}
    for frames in training_frames(names, rng):
        history = np.zeros_like(frames[:1, :11])
        for frame in frames:
            history, *activations = session.run(
                ["next_history", *inputs], {"frame": frame[None], "history": history}
            )
            for key, tensor in zip(inputs, activations, strict=True):
                if weight_ranges:
                    flat = tensor[0].reshape(tensor.shape[1], -1)
                    index = rng.integers(flat.shape[1], size=min(64, flat.shape[1]))
                    observed = flat[:, index]
                else:
                    flat = tensor.ravel()
                    index = rng.integers(len(flat), size=min(2048, len(flat)))
                    observed = flat[index]
                samples[key].append(np.abs(observed.astype("f4")))
    scales, multipliers = {}, {}
    for k, values in samples.items():
        array = np.concatenate(values, axis=-1)
        if weight_ranges:
            magnitude = np.maximum(1e-6, np.quantile(array, 0.9995, axis=1))
            multiplier = np.sqrt(np.maximum(1e-6, weight_ranges[k]) / magnitude)
            multiplier = np.clip(multiplier / np.median(multiplier), 1 / 16, 16).astype(
                "f2"
            )
            multipliers[k] = multiplier
            array *= multiplier[:, None]
        scales[k] = max(1e-5, float(np.quantile(array, 0.99995)) / 127)
    return scales, multipliers


def quantize(source, output, records, scope, equalize=False):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    model = version_converter.convert_version(onnx.load(source), 19)
    initial = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}

    def selected(node):
        if node.op_type != "Conv" or node.input[1] not in initial:
            return False
        out_channels, in_channels = initial[node.input[1]].shape[:2]
        # Keep RGB outputs and 9-channel HDR transfers in their original precision.
        if in_channels % 8 or out_channels % 8:
            return False
        if scope == "encoder":
            return "/prior/encoder." in node.name
        if scope == "middle":
            return "/prior/" in node.name and min(in_channels, out_channels) >= 96
        if scope == "head":
            return "/prior/" not in node.name
        if scope == "encoder-head":
            return "/prior/encoder." in node.name or "/prior/" not in node.name
        return scope == "all" or "/prior/" in node.name

    convs = [n for n in model.graph.node if selected(n)]
    if not convs:
        raise ValueError("No compatible convolutions")
    rng = np.random.default_rng(81553)
    train = json.loads(SPLIT.read_text())["train"]
    names = sorted(map(str, rng.choice(train, size=records, replace=False)))
    keys = sorted({n.input[0] for n in convs})
    ranges = {}
    if equalize:
        for node in convs:
            x, w = node.input[:2]
            wrange = np.abs(initial[w].astype("f4")).max(axis=(0, 2, 3))
            ranges[x] = np.maximum(ranges.get(x, 0), wrange)
    scales, multipliers = calibrate(model, keys, names, rng, ranges)
    orig_nodes = list(model.graph.node)
    del model.graph.node[:]
    dq = {}
    replaced = set()
    for n in orig_nodes:
        if selected(n):
            x, w = n.input[:2]
            if x not in dq:
                prefix = "activation_int8_" + str(len(dq))
                scale_name, zero = prefix + "_scale", prefix + "_zero"
                for name, value in [
                    (scale_name, np.float16(scales[x])),
                    (zero, np.int8(0)),
                ]:
                    model.graph.initializer.append(
                        numpy_helper.from_array(np.asarray(value), name)
                    )
                q, restored = prefix + "_q", prefix + "_dq"
                quant_input = x
                if x in multipliers:
                    equalizer = prefix + "_multiplier"
                    mult = multipliers[x][None, :, None, None]
                    model.graph.initializer.append(
                        numpy_helper.from_array(mult, equalizer)
                    )
                    quant_input = prefix + "_equalized"
                    model.graph.node.append(
                        helper.make_node(
                            "Mul", [x, equalizer], [quant_input], name=quant_input
                        )
                    )
                model.graph.node.extend(
                    [
                        helper.make_node(
                            "QuantizeLinear",
                            [quant_input, scale_name, zero],
                            [q],
                            name=q,
                        ),
                        helper.make_node(
                            "DequantizeLinear",
                            [q, scale_name, zero],
                            [restored],
                            name=restored,
                        ),
                    ]
                )
                dq[x] = restored
            n.input[0] = dq[x]
            kernel = initial[w].astype("f4")
            if x in multipliers:
                kernel /= multipliers[x][None, :, None, None]
            scale = np.maximum(1e-7, np.abs(kernel).max(axis=(1, 2, 3)) / 127).astype(
                "f2"
            )
            quant = np.clip(
                np.rint(kernel / scale[:, None, None, None]), -127, 127
            ).astype("i1")
            q, s, z, restored = (
                w + t for t in ("_int8", "_scale", "_zero", "_dequant")
            )
            for name, value in [
                (q, quant),
                (s, scale),
                (z, np.zeros(len(scale), dtype="i1")),
            ]:
                model.graph.initializer.append(numpy_helper.from_array(value, name))
            model.graph.node.append(
                helper.make_node(
                    "DequantizeLinear", [q, s, z], [restored], name=restored, axis=0
                )
            )
            n.input[1] = restored
            replaced.add(w)
        model.graph.node.append(n)
    used = {x for n in model.graph.node for x in n.input}
    for t in list(model.graph.initializer):
        if t.name in replaced and t.name not in used:
            model.graph.initializer.remove(t)
    onnx.checker.check_model(model)
    with output.open("xb") as f:
        f.write(model.SerializeToString())
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "calibration_split": "train",
        "training_sequences": names,
        "frames_per_sequence": 8,
        "percentile": 99.995,
        "scope": scope,
        "channel_equalization": equalize,
        "activation_scales": scales,
        "convolutions": [n.name for n in convs],
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(
        len(convs),
        "INT8 convolutions calibrated on",
        len(names) * 8,
        "recurrent frames",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=int, default=32)
    parser.add_argument(
        "--equalize",
        action="store_true",
        help="Balance convolution input channels against their weights before quantizing",
    )
    parser.add_argument(
        "--scope",
        choices=("prior", "encoder", "middle", "head", "encoder-head", "all"),
        default="prior",
    )
    args = parser.parse_args()
    quantize(args.source, args.output, args.records, args.scope, args.equalize)
