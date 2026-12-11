#!/usr/bin/env python3
"""Quantize the complete exported component package to dynamic INT8."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx.external_data_helper import set_external_data
from onnx.numpy_helper import to_array
from onnxruntime.quantization import QuantType, quantize_dynamic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--work-dir", type=Path, default=Path("build/qwen-int8-work")
    )
    parser.add_argument("--keep-work", action="store_true")
    return parser.parse_args()


def pretranspose_weights(source: Path, output_dir: Path) -> Path:
    model = onnx.load(str(source), load_external_data=False)
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    weight_transposes = []
    for node in model.graph.node:
        if node.op_type != "Transpose" or not node.input:
            continue
        if node.input[0] not in initializers:
            continue
        if any(
            consumer.op_type == "MatMul"
            and len(consumer.input) > 1
            and consumer.input[1] == node.output[0]
            for consumer in model.graph.node
        ):
            weight_transposes.append(node)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_names = {}
    for index, node in enumerate(weight_transposes):
        tensor = initializers[node.input[0]]
        weights = to_array(tensor, base_dir=str(source.parent))
        attributes = {
            attribute.name: onnx.helper.get_attribute_value(attribute)
            for attribute in node.attribute
        }
        permutation = attributes.get("perm", list(reversed(range(weights.ndim))))
        transposed = np.ascontiguousarray(np.transpose(weights, permutation))
        location = f"weight-{index:03d}.bin"
        transposed.tofile(output_dir / location)

        tensor.ClearField("raw_data")
        tensor.ClearField("float_data")
        tensor.ClearField("double_data")
        tensor.ClearField("int32_data")
        tensor.ClearField("int64_data")
        tensor.ClearField("uint64_data")
        tensor.ClearField("external_data")
        tensor.raw_data = b""
        del tensor.dims[:]
        tensor.dims.extend(transposed.shape)
        set_external_data(
            tensor, location, offset=0, length=transposed.nbytes
        )
        output_names[node.output[0]] = tensor.name

    for node in model.graph.node:
        if (
            node.op_type == "MatMul"
            and len(node.input) > 1
            and node.input[1] in output_names
        ):
            node.input[1] = output_names[node.input[1]]

    transpose_ids = {id(node) for node in weight_transposes}
    kept_nodes = [node for node in model.graph.node if id(node) not in transpose_ids]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    output_path = output_dir / f"{source.stem}.weights_transposed.onnx"
    output_path.write_bytes(model.SerializeToString())
    return output_path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def compact_external_data(model_path: Path) -> Path:
    model = onnx.load(str(model_path), load_external_data=False)
    tensors = [
        tensor
        for tensor in model.graph.initializer
        if tensor.data_location == onnx.TensorProto.EXTERNAL
    ]
    if not tensors:
        return model_path
    locations = {
        item.value
        for tensor in tensors
        for item in tensor.external_data
        if item.key == "location"
    }
    if len(locations) != 1:
        raise RuntimeError(f"Expected one external weight file in {model_path.name}")
    location = locations.pop()
    external_path = model_path.parent / location

    offsets = []
    for tensor in tensors:
        metadata = {item.key: item.value for item in tensor.external_data}
        offset = int(metadata.get("offset", "0"))
        length = int(metadata.get("length", "0"))
        if not length:
            raise RuntimeError(f"Missing external-data length for {tensor.name}")
        offsets.append((tensor, offset, length))
    start = min(offset for _, offset, _ in offsets)
    end = max(offset + length for _, offset, length in offsets)
    compacted = model_path.parent / f"{external_path.name}.compact"
    with external_path.open("rb") as source, compacted.open("wb") as target:
        source.seek(start)
        remaining = end - start
        while remaining:
            block = source.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise RuntimeError(f"Unexpected end of external data in {external_path}")
            target.write(block)
            remaining -= len(block)
    compacted.replace(external_path)

    for tensor, offset, _ in offsets:
        new_offset = offset - start
        offset_item = None
        for item in tensor.external_data:
            if item.key == "offset":
                offset_item = item
                break
        if new_offset == 0 and offset_item is not None:
            tensor.external_data.remove(offset_item)
        elif new_offset > 0 and offset_item is None:
            offset_item = tensor.external_data.add()
            offset_item.key = "offset"
            offset_item.value = str(new_offset)
        elif offset_item is not None:
            offset_item.value = str(new_offset)
    model_path.write_bytes(model.SerializeToString())
    return external_path


def quantize_qwen_graphs(models_dir: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    graph_names = ("qwen3_prefill.fp32.onnx", "qwen3_decode.fp32.onnx")
    for name in graph_names:
        source = models_dir / name
        source_hash = sha256(source)
        side = "prefill" if "prefill" in name else "decode"
        transposed_dir = work_dir / side
        transposed = pretranspose_weights(source, transposed_dir)
        loaded_graph = onnx.load(str(transposed), load_external_data=True)
        print(
            f"{side}: pre-transposed {len(loaded_graph.graph.initializer)} initializers",
            flush=True,
        )
        target = models_dir / name.replace(".fp32.onnx", ".int8.onnx")
        quantize_dynamic(
            loaded_graph,
            str(target),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            use_external_data_format=True,
        )
        del loaded_graph
        quantized = onnx.load(str(target), load_external_data=False)
        dynamic_matmuls = sum(
            node.op_type == "MatMulInteger" for node in quantized.graph.node
        )
        if dynamic_matmuls < 190:
            raise RuntimeError(
                f"Only {dynamic_matmuls} MatMul nodes quantized in {target.name}"
            )
        quantized_data = compact_external_data(target)
        print(
            f"{target.name}: {target.stat().st_size:,} bytes, "
            f"{dynamic_matmuls} INT8 MatMul nodes, "
            f"{quantized_data.stat().st_size:,} weight bytes, source {source_hash}",
            flush=True,
        )

    prefill = models_dir / "qwen3_prefill.int8.onnx"
    decode = models_dir / "qwen3_decode.int8.onnx"
    prefill_data = prefill.with_suffix(prefill.suffix + ".data")
    decode_data = decode.with_suffix(decode.suffix + ".data")
    if sha256(prefill_data) != sha256(decode_data):
        raise RuntimeError("Prefill and decode INT8 weights differ")

    decode_graph = onnx.load(str(decode), load_external_data=False)
    for tensor in decode_graph.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        for item in tensor.external_data:
            if item.key == "location":
                item.value = prefill_data.name
    decode.write_bytes(decode_graph.SerializeToString())
    decode_data.unlink()
    print("Qwen INT8 prefill/decode share", prefill_data.stat().st_size, "bytes")


def main() -> None:
    args = parse_args()
    models_dir = args.models.resolve()
    work_dir = args.work_dir.resolve()
    audio_graphs = (
        "audio_encoder.onnx",
        "audio_adaptor.onnx",
        "ctc_decoder.onnx",
    )
    for name in audio_graphs:
        source = models_dir / name
        target = models_dir / name.replace(".onnx", ".int8.onnx")
        quantize_dynamic(
            str(source),
            str(target),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
        )
        print(f"{target.name}: {target.stat().st_size:,} bytes", flush=True)

    quantize_qwen_graphs(models_dir, work_dir)
    if not args.keep_work:
        package_root = models_dir.parent.resolve()
        if work_dir.is_relative_to(package_root):
            shutil.rmtree(work_dir)
        else:
            raise ValueError("--work-dir must be inside the package root to clean up")


if __name__ == "__main__":
    main()
