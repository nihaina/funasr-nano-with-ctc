#!/usr/bin/env python3
"""Export the official Qwen3 BF16 token embedding table as an FP32 ONNX graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    state = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    embedding = nn.Embedding.from_pretrained(
        state["llm.model.embed_tokens.weight"].float(), freeze=True
    ).eval()
    del state

    input_ids = torch.zeros((1, 4), dtype=torch.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            embedding,
            input_ids,
            str(args.output),
            opset_version=17,
            input_names=["input_ids"],
            output_names=["inputs_embeds"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "inputs_embeds": {0: "batch", 1: "sequence"},
            },
            do_constant_folding=True,
        )
    print(f"{args.output}: {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
