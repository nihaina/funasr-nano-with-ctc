#!/usr/bin/env python3
"""Export separate Qwen3 prefill/decode ONNX graphs with shared FP32 weights."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import onnx
from onnx.external_data_helper import ExternalDataInfo
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache


LAYERS = 28
KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_SIZE = 1_024


class Qwen3Prefill(nn.Module):
    def __init__(self, model: AutoModelForCausalLM):
        super().__init__()
        self.model = model

    def forward(self, inputs_embeds, attention_mask, position_ids):
        result = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
        cache = result.past_key_values.to_legacy_cache()
        return (result.logits[:, -1, :],) + tuple(
            tensor for layer in cache for tensor in layer
        )


class Qwen3Decode(nn.Module):
    def __init__(self, model: AutoModelForCausalLM):
        super().__init__()
        self.model = model

    def forward(self, inputs_embeds, attention_mask, position_ids, *flat_cache):
        cache = DynamicCache.from_legacy_cache(
            tuple(
                (flat_cache[index * 2], flat_cache[index * 2 + 1])
                for index in range(LAYERS)
            )
        )
        result = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=position_ids[0],
            past_key_values=cache,
            use_cache=True,
        )
        cache = result.past_key_values.to_legacy_cache()
        return (result.logits[:, -1, :],) + tuple(
            tensor for layer in cache for tensor in layer
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--share-external-weights", action="store_true")
    return parser.parse_args()


def load_qwen(args: argparse.Namespace) -> AutoModelForCausalLM:
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    config = AutoConfig.from_pretrained(args.config)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(
        config, dtype=dtype, attn_implementation="eager"
    )
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    llm = {
        name.removeprefix("llm."): value.to(dtype=dtype)
        for name, value in checkpoint.items()
        if name.startswith("llm.")
    }
    del checkpoint
    model.load_state_dict(llm, strict=True, assign=True)
    del llm
    model.eval()
    return model


def export_prefill(model: AutoModelForCausalLM, output: Path, dtype: torch.dtype) -> None:
    module = Qwen3Prefill(model).eval()
    length = 4
    inputs = torch.zeros(1, length, HIDDEN_SIZE, dtype=dtype)
    attention = torch.tril(torch.ones(length, length, dtype=torch.bool))
    attention = torch.where(attention, 0.0, torch.finfo(dtype).min)[None, None]
    positions = torch.arange(length, dtype=torch.long)[None]
    names = ["inputs_embeds", "attention_mask", "position_ids"]
    outputs = ["next_token_logits"]
    axes = {
        "inputs_embeds": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 2: "sequence", 3: "sequence"},
        "position_ids": {0: "batch", 1: "sequence"},
    }
    for layer in range(LAYERS):
        for kind in ("key", "value"):
            name = f"past_{kind}_{layer}"
            outputs.append(name)
            axes[name] = {0: "batch", 2: "sequence"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module,
            (inputs, attention, positions),
            str(output),
            opset_version=17,
            input_names=names,
            output_names=outputs,
            dynamic_axes=axes,
            do_constant_folding=False,
            dynamo=False,
        )
    print("exported", output, output.stat().st_size, flush=True)


def export_decode(model: AutoModelForCausalLM, output: Path, dtype: torch.dtype) -> None:
    module = Qwen3Decode(model).eval()
    past_length = 5
    total_length = past_length + 1
    inputs = (
        torch.zeros(1, 1, HIDDEN_SIZE, dtype=dtype),
        torch.zeros(1, 1, 1, total_length, dtype=dtype),
        torch.tensor([[past_length]], dtype=torch.long),
    )
    flat_cache: list[torch.Tensor] = []
    names = ["inputs_embeds", "attention_mask", "position_ids"]
    outputs = ["next_token_logits"]
    axes = {
        "inputs_embeds": {0: "batch", 1: "new_sequence"},
        "attention_mask": {0: "batch", 2: "new_sequence", 3: "total_sequence"},
        "position_ids": {0: "batch", 1: "new_sequence"},
    }
    for layer in range(LAYERS):
        for kind in ("key", "value"):
            name = f"past_{kind}_{layer}"
            names.append(name)
            flat_cache.append(
                torch.zeros(1, KV_HEADS, past_length, HEAD_DIM, dtype=dtype)
            )
            axes[name] = {0: "batch", 2: "past_sequence"}
            present = f"present_{kind}_{layer}"
            outputs.append(present)
            axes[present] = {0: "batch", 2: "total_sequence"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module,
            (*inputs, *flat_cache),
            str(output),
            opset_version=17,
            input_names=names,
            output_names=outputs,
            dynamic_axes=axes,
            do_constant_folding=False,
            dynamo=False,
        )
    print("exported", output, output.stat().st_size, flush=True)


def external_tensor_bytes(tensor: onnx.TensorProto, base: Path) -> tuple[str, int, int, str]:
    metadata = ExternalDataInfo(tensor)
    file_path = base / metadata.location
    offset = metadata.offset or 0
    length = metadata.length or file_path.stat().st_size
    with file_path.open("rb") as source:
        source.seek(offset)
        digest = hashlib.sha256(source.read(length)).hexdigest()
    return metadata.location, offset, length, digest


def share_external_weights(source_path: Path, target_path: Path) -> None:
    source = onnx.load(str(source_path), load_external_data=False)
    target = onnx.load(str(target_path), load_external_data=False)
    source_by_hash = {}
    for tensor in source.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            location, offset, length, digest = external_tensor_bytes(tensor, source_path.parent)
            source_by_hash[digest] = (location, offset, length)
    replaced = 0
    target_locations = set()
    shared_locations = set()
    for tensor in target.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        old_location, _, _, digest = external_tensor_bytes(tensor, target_path.parent)
        target_locations.add(old_location)
        if digest not in source_by_hash:
            raise RuntimeError(f"No shared external weight found for {tensor.name}")
        location, offset, length = source_by_hash[digest]
        shared_locations.add(location)
        del tensor.external_data[:]
        tensor.data_location = onnx.TensorProto.EXTERNAL
        metadata = [("location", location)]
        if offset:
            metadata.append(("offset", str(offset)))
        if length:
            metadata.append(("length", str(length)))
        for key, value in metadata:
            item = tensor.external_data.add()
            item.key = key
            item.value = value
        replaced += 1
    onnx.save(target, str(target_path))
    for location in target_locations - shared_locations:
        (target_path.parent / location).unlink(missing_ok=True)
    print("shared external tensors", replaced, flush=True)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(2)
    model = load_qwen(args)
    dtype = next(model.parameters()).dtype
    suffix = args.dtype
    prefill = args.output_dir / f"qwen3_prefill.{suffix}.onnx"
    decode = args.output_dir / f"qwen3_decode.{suffix}.onnx"
    export_prefill(model, prefill, dtype)
    export_decode(model, decode, dtype)
    if args.share_external_weights:
        share_external_weights(prefill, decode)
        decode_data = decode.with_suffix(decode.suffix + ".data")
        if decode_data.exists():
            decode_data.unlink()
    print("prefill and decode graphs ready", flush=True)


if __name__ == "__main__":
    main()
