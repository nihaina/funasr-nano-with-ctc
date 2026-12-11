#!/usr/bin/env python3
"""Export the CTC acoustic branch from an official Fun-ASR-Nano checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from nano import Nano


OFFICIAL_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"
OFFICIAL_MODEL_PT_SHA256 = (
    "81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499"
)
VOCAB_SIZE = 60_515
BLANK_ID = VOCAB_SIZE - 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Official Fun-ASR-Nano model.pt checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/funasr-nano-ctc"),
        help="Directory for the FP32 and INT8 ONNX models",
    )
    parser.add_argument("--opset-version", type=int, default=13)
    parser.add_argument(
        "--skip-int8", action="store_true", help="Skip dynamic INT8 quantization"
    )
    return parser.parse_args()


def add_metadata(filename: Path, values: dict[str, Any]) -> None:
    model = onnx.load(str(filename), load_external_data=False)
    del model.metadata_props[:]
    for key, value in values.items():
        item = model.metadata_props.add()
        item.key = key
        item.value = str(value)
    onnx.save(model, str(filename))


def load_ctc_branch(checkpoint_path: Path) -> Nano:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    ctc_state = {
        key: value
        for key, value in state_dict.items()
        if "llm" not in key and "audio_adaptor" not in key
    }
    del state_dict

    model = Nano(vocab_size=VOCAB_SIZE)
    model.load_state_dict(ctc_state, strict=True)
    del ctc_state
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    torch.manual_seed(20251217)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_ctc_branch(args.checkpoint)
    sample = torch.zeros(1, 30, 560, dtype=torch.float32)
    fp32_path = args.output_dir / "funasr_nano_ctc.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            sample,
            str(fp32_path),
            opset_version=args.opset_version,
            input_names=["x"],
            output_names=["logits"],
            dynamic_axes={"x": {1: "frames"}, "logits": {1: "frames"}},
            do_constant_folding=True,
        )

    metadata = {
        "lfr_window_size": 7,
        "lfr_window_shift": 6,
        "normalize_samples": 0,
        "model_type": "sense_voice_ctc",
        "version": "1",
        "model_author": "FunAudioLLM",
        "maintainer": "nihaina",
        "vocab_size": VOCAB_SIZE,
        "blank_id": BLANK_ID,
        "comment": f"CTC branch exported from {OFFICIAL_MODEL}; model.pt SHA-256 {OFFICIAL_MODEL_PT_SHA256}",
        "url": "https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512",
    }
    add_metadata(fp32_path, metadata)

    if not args.skip_int8:
        int8_path = args.output_dir / "funasr_nano_ctc.int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
        )
        add_metadata(int8_path, metadata)

    for path in sorted(args.output_dir.glob("*.onnx")):
        print(f"{path}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
