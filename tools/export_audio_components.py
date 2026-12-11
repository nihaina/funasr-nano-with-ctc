#!/usr/bin/env python3
"""Export the official Fun-ASR-Nano audio encoder, adaptor, and CTC branch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from adaptor import Transformer
from torch_model import CTC, SenseVoiceEncoderSmall


VOCAB_SIZE = 60_515


class CtcBranch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ctc_decoder = Transformer(
            encoder_dim=512, llm_dim=512, ffn_dim=2048, n_layer=5
        )
        self.ctc = CTC(odim=VOCAB_SIZE, encoder_output_size=512)

    def forward(self, encoder_out: torch.Tensor) -> torch.Tensor:
        return self.ctc.ctc_lo(self.ctc_decoder(encoder_out))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def module_state(state: dict, prefix: str) -> dict:
    return {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }


def load_models(checkpoint_path: Path):
    state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    encoder = SenseVoiceEncoderSmall().eval()
    encoder.load_state_dict(module_state(state, "audio_encoder."), strict=True)

    adaptor = Transformer(
        encoder_dim=512, llm_dim=1024, ffn_dim=2048, n_layer=2
    ).eval()
    adaptor.load_state_dict(module_state(state, "audio_adaptor."), strict=True)

    ctc_branch = CtcBranch().eval()
    ctc_state = {
        f"ctc_decoder.{key}": value
        for key, value in module_state(state, "ctc_decoder.").items()
    }
    ctc_state.update(
        {
            f"ctc.{key}": value
            for key, value in module_state(state, "ctc.").items()
        }
    )
    ctc_branch.load_state_dict(ctc_state, strict=True)
    print(
        "loaded official components",
        len(module_state(state, "audio_encoder.")),
        len(module_state(state, "audio_adaptor.")),
        len(ctc_state),
        flush=True,
    )
    del ctc_state
    del state
    return encoder, adaptor, ctc_branch


def main() -> None:
    args = parse_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder, adaptor, ctc_branch = load_models(args.checkpoint)

    graphs = (
        (
            "audio_encoder.onnx",
            encoder,
            torch.zeros(1, 30, 560),
            "fbank",
            "encoder_out",
        ),
        (
            "audio_adaptor.onnx",
            adaptor,
            torch.zeros(1, 30, 512),
            "encoder_out",
            "audio_embeddings",
        ),
        (
            "ctc_decoder.onnx",
            ctc_branch,
            torch.zeros(1, 30, 512),
            "encoder_out",
            "ctc_logits",
        ),
    )
    for filename, model, example, input_name, output_name in graphs:
        output_path = args.output_dir / filename
        torch.onnx.export(
            model,
            example,
            str(output_path),
            opset_version=13,
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={
                input_name: {1: "frames"},
                output_name: {1: "frames"},
            },
        )
        print(f"{filename}: {output_path.stat().st_size:,} bytes", flush=True)

    with torch.inference_mode():
        for frame_count in (30, 93, 121):
            features = torch.randn(1, frame_count, 560)
            encoded = encoder(features)
            adapted = adaptor(encoded)
            logits = ctc_branch(encoded)
            print(
                "dynamic shape",
                frame_count,
                tuple(encoded.shape),
                tuple(adapted.shape),
                tuple(logits.shape),
                flush=True,
            )


if __name__ == "__main__":
    main()
