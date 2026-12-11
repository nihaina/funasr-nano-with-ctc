#!/usr/bin/env python3
"""Export a row-wise symmetric INT8 Qwen3 token embedding ONNX graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    weights = checkpoint["llm.model.embed_tokens.weight"].float().numpy()
    del checkpoint

    scales = np.maximum(np.max(np.abs(weights), axis=1, keepdims=True) / 127.0, 1e-8)
    quantized = np.rint(weights / scales).clip(-127, 127).astype(np.int8)
    del weights

    model_input = helper.make_tensor_value_info(
        "input_ids", TensorProto.INT64, ["batch", "sequence"]
    )
    model_output = helper.make_tensor_value_info(
        "inputs_embeds", TensorProto.FLOAT, ["batch", "sequence", 1024]
    )
    nodes = [
        helper.make_node("Gather", ["embedding_q", "input_ids"], ["embedding_int8"], axis=0),
        helper.make_node("Gather", ["embedding_scale", "input_ids"], ["embedding_scales"], axis=0),
        helper.make_node("Cast", ["embedding_int8"], ["embedding_fp32"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["embedding_fp32", "embedding_scales"], ["inputs_embeds"]),
    ]
    graph = helper.make_graph(
        nodes,
        "Qwen3TokenEmbeddingINT8",
        [model_input],
        [model_output],
        initializer=[
            numpy_helper.from_array(quantized, name="embedding_q"),
            numpy_helper.from_array(scales.astype(np.float32), name="embedding_scale"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="nihaina/funasr-nano-with-ctc",
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print(
        f"{args.output}: {args.output.stat().st_size:,} bytes, "
        f"{len(quantized):,} x {quantized.shape[1]} INT8 rows"
    )


if __name__ == "__main__":
    main()
