#!/usr/bin/env python3
"""Build a Sherpa Fun-ASR-Nano package with shared-encoder CTC logits."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import onnx
from onnx import helper
from onnx.compose import merge_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-model-dir", type=Path, required=True)
    parser.add_argument("--sherpa-model-dir", type=Path, required=True)
    parser.add_argument("--ctc-assets-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def copy_required(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(root: Path) -> None:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    lines = [f"{file_hash(path)}  {path.relative_to(root).as_posix()}" for path in files]
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    encoder = onnx.load(str(args.official_model_dir / "audio_encoder.int8.onnx"))
    adaptor = onnx.load(str(args.official_model_dir / "audio_adaptor.int8.onnx"))
    ctc = onnx.load(str(args.official_model_dir / "ctc_decoder.int8.onnx"))
    encoder_adaptor = merge_models(
        encoder,
        adaptor,
        io_map=[("encoder_out", "encoder_out")],
        prefix1="audio_",
        prefix2="adaptor_",
        name="FunASR_Audio_Encoder_Adaptor",
    )

    raw_encoder_output = onnx.ValueInfoProto()
    raw_encoder_output.CopyFrom(encoder.graph.output[0])
    raw_encoder_output.name = "audio_encoder_out"
    encoder_adaptor.graph.output.append(raw_encoder_output)
    combined = merge_models(
        encoder_adaptor,
        ctc,
        io_map=[("audio_encoder_out", "encoder_out")],
        prefix2="ctc_",
        name="FunASR_Shared_Encoder_Adaptor_CTC",
        doc_string="One audio encoder feeds the Qwen adaptor and CTC alignment head.",
    )

    rename = {
        "audio_fbank": "x",
        "adaptor_audio_embeddings": "encoder_out",
        "ctc_ctc_logits": "ctc_logits",
    }
    for node in combined.graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = rename.get(name, name)
        for index, name in enumerate(node.output):
            node.output[index] = rename.get(name, name)
    for values in (combined.graph.input, combined.graph.output, combined.graph.value_info):
        for value in values:
            value.name = rename.get(value.name, value.name)

    sherpa_adaptor = onnx.load(
        str(args.sherpa_model_dir / "encoder_adaptor.int8.onnx"),
        load_external_data=False,
    )
    metadata = {item.key: item.value for item in combined.metadata_props}
    metadata.update({item.key: item.value for item in sherpa_adaptor.metadata_props})
    helper.set_model_props(combined, metadata)
    onnx.checker.check_model(combined)

    graph_path = output / "encoder_adaptor.int8.onnx"
    onnx.save_model(
        combined,
        str(graph_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="encoder_adaptor.int8.onnx.data",
        size_threshold=1024,
    )

    for name in ("llm.int8.onnx", "embedding.int8.onnx"):
        copy_required(args.sherpa_model_dir / name, output / name)
    shutil.copytree(args.sherpa_model_dir / "Qwen3-0.6B", output / "Qwen3-0.6B")
    for name in ("tokens.txt", "multilingual.tiktoken"):
        copy_required(args.ctc_assets_dir / name, output / "ctc_alignment" / name)

    write_manifest(output)
    print(f"Wrote Sherpa Fun-ASR-Nano shared-CTC package to {output}")
    print(f"External weights: {output / 'encoder_adaptor.int8.onnx.data'}")
    print(f"Manifest: {output / 'SHA256SUMS.txt'}")


if __name__ == "__main__":
    main()
