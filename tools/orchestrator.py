#!/usr/bin/env python3
"""Run the full exported Fun-ASR-Nano ONNX component package."""

from __future__ import annotations

import argparse
import gc
import base64
import json
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
import tiktoken
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
QWEN = ASSETS / "qwen3-tokenizer"
CTC_BLANK_ID = 60_514
END_OF_TURN_ID = 151_645
HIDDEN_SIZE = 1_024
HEADS = 8
HEAD_DIM = 128
LAYERS = 28
MAX_NEW_TOKENS = 512

CTC_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| "
    r"[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)


def make_session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def audio_features(audio_path: Path) -> tuple[np.ndarray, int, float]:
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if sample_rate != 16_000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate}")
    samples = np.ascontiguousarray(samples[:, 0])
    audio_seconds = len(samples) / sample_rate

    options = knf.FbankOptions()
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.frame_opts.window_type = "hamming"
    options.frame_opts.samp_freq = sample_rate
    options.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(sample_rate, (samples * 32_768).tolist())
    fbank.input_finished()
    frames = np.stack([fbank.get_frame(index) for index in range(fbank.num_frames_ready)])
    count = (len(frames) - 7) // 6 + 1
    features = np.stack(
        [frames[index * 6 : index * 6 + 7].reshape(-1) for index in range(count)]
    ).astype(np.float32, copy=False)
    return features, sample_rate, audio_seconds


def load_ctc_tokenizer(assets_dir: Path) -> tiktoken.Encoding:
    path = assets_dir / "multilingual.tiktoken"
    ranks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return tiktoken.Encoding(
        name=path.name,
        pat_str=CTC_PATTERN,
        mergeable_ranks=ranks,
        special_tokens={},
    )


def ctc_token_text(token_ids: list[int]) -> list[str]:
    tokens: dict[int, bytes] = {}
    path = ROOT / "assets" / "tokens.txt"
    if not path.is_file():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        encoded, _, index = line.rpartition(" ")
        tokens[int(index)] = base64.b64decode(encoded)
    return [tokens[index].decode("utf-8", errors="replace") for index in token_ids]


def ctc_align(logits: np.ndarray, targets: list[int]) -> list[dict]:
    frame_count, class_count = logits.shape
    if any(index < 0 or index >= class_count for index in targets):
        raise ValueError("Transcript token ID is outside the CTC output vocabulary")
    expanded = np.full(2 * len(targets) + 1, CTC_BLANK_ID, dtype=np.int64)
    expanded[1::2] = targets
    if frame_count < len(targets) + sum(
        targets[index] == targets[index - 1] for index in range(1, len(targets))
    ):
        raise ValueError("Audio is too short to align this transcript")

    normalizers = np.logaddexp.reduce(logits, axis=-1)
    scores = np.full(len(expanded), -np.inf, dtype=np.float64)
    scores[0] = logits[0, CTC_BLANK_ID] - normalizers[0]
    scores[1] = logits[0, expanded[1]] - normalizers[0]
    backpointers = np.full((frame_count, len(expanded)), -1, dtype=np.int32)
    backpointers[0, :2] = (0, 1)
    for frame in range(1, frame_count):
        current = np.full_like(scores, -np.inf)
        for state, token_id in enumerate(expanded):
            source = state
            best = scores[state]
            if state > 0 and scores[state - 1] > best:
                source, best = state - 1, scores[state - 1]
            if (
                state > 1
                and token_id != CTC_BLANK_ID
                and token_id != expanded[state - 2]
                and scores[state - 2] > best
            ):
                source, best = state - 2, scores[state - 2]
            if np.isfinite(best):
                current[state] = best + logits[frame, token_id] - normalizers[frame]
                backpointers[frame, state] = source
        scores = current

    final = len(expanded) - 1
    if final and scores[final - 1] > scores[final]:
        final -= 1
    if not np.isfinite(scores[final]):
        raise ValueError("No valid CTC path for the supplied transcript")
    states = np.empty(frame_count, dtype=np.int32)
    states[-1] = final
    for frame in range(frame_count - 1, 0, -1):
        states[frame - 1] = backpointers[frame, states[frame]]

    alignment = []
    for index, token_id in enumerate(targets):
        positions = np.flatnonzero(states == 2 * index + 1)
        if not positions.size:
            raise ValueError(f"CTC token {index} has no aligned frame")
        start, end = int(positions[0]), int(positions[-1]) + 1
        alignment.append(
            {
                "token_id": token_id,
                "token": None,
                "start_frame": start,
                "end_frame": end,
                "start_time": start * 0.06,
                "end_time": end * 0.06,
            }
        )
    return alignment


def cached_generation(
    prefill_path: Path,
    decode_path: Path,
    embedding: ort.InferenceSession,
    prompt_embeddings: np.ndarray,
    max_new_tokens: int,
    threads: int,
) -> list[int]:
    generated: list[int] = []
    prompt_length = prompt_embeddings.shape[1]
    attention = np.tril(np.ones((prompt_length, prompt_length), dtype=np.bool_))
    attention = np.where(attention, 0.0, np.finfo(np.float32).min).astype(
        np.float32
    )[None, None]
    prefill = make_session(prefill_path, threads)
    prefill_outputs = prefill.run(
        None,
        {
            "inputs_embeds": prompt_embeddings.astype(np.float32, copy=False),
            "attention_mask": attention,
            "position_ids": np.arange(prompt_length, dtype=np.int64)[None],
        },
    )
    logits = prefill_outputs[0][0]
    past = list(prefill_outputs[1:])
    del prefill
    gc.collect()
    decode = make_session(decode_path, threads)
    token = int(np.argmax(logits))
    for _ in range(max_new_tokens):
        if token == END_OF_TURN_ID:
            break
        generated.append(token)
        current_embeddings = embedding.run(
            None, {"input_ids": np.asarray([[token]], dtype=np.int64)}
        )[0]
        previous_length = past[0].shape[2]
        total_length = previous_length + 1
        attention_mask = np.zeros((1, 1, 1, total_length), dtype=np.float32)
        feed: dict[str, np.ndarray] = {
            "inputs_embeds": current_embeddings,
            "attention_mask": attention_mask,
            "position_ids": np.asarray([[previous_length]], dtype=np.int64),
        }
        for layer in range(LAYERS):
            feed[f"past_key_{layer}"] = past[layer * 2]
            feed[f"past_value_{layer}"] = past[layer * 2 + 1]
        outputs = decode.run(None, feed)
        logits = outputs[0][0]
        past = list(outputs[1:])
        token = int(np.argmax(logits))
    return generated


def transcribe(
    audio_path: Path,
    language: str | None,
    threads: int,
    max_new_tokens: int,
    hotwords: list[str],
    quantization: str,
) -> tuple[str, dict]:
    features, _, audio_seconds = audio_features(audio_path)
    suffix = ".int8" if quantization == "int8" else ""
    encoder = make_session(MODELS / f"audio_encoder{suffix}.onnx", threads)
    encoder_output = encoder.run(None, {"fbank": features[None]})[0]
    del encoder
    gc.collect()
    adaptor = make_session(MODELS / f"audio_adaptor{suffix}.onnx", threads)
    audio_embeddings = adaptor.run(None, {"encoder_out": encoder_output})[0]
    del adaptor
    gc.collect()
    ctc_session = make_session(MODELS / f"ctc_decoder{suffix}.onnx", threads)
    ctc_logits = ctc_session.run(None, {"encoder_out": encoder_output})[0]
    del ctc_session
    gc.collect()
    fake_length = len(features)
    for _ in range(3):
        fake_length = (fake_length + 1) // 2
    if fake_length > audio_embeddings.shape[1]:
        raise ValueError(
            f"The low-frame-rate prompt needs {fake_length} audio embeddings, "
            f"but the adaptor returned {audio_embeddings.shape[1]}"
        )
    audio_embeddings = audio_embeddings[:, :fake_length]

    prompt = "语音转写" if language is None else f"语音转写成{language}"
    if hotwords:
        prompt = (
            "请结合上下文信息，更加准确地完成语音转写任务。"
            "如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n"
            f"热词列表：[{', '.join(hotwords)}]\n{prompt}"
        )
    prompt += "：__FUNASR_AUDIO__"
    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    before_audio, after_audio = rendered.split("__FUNASR_AUDIO__", 1)
    prefix_ids = tokenizer.encode(before_audio, add_special_tokens=False)
    suffix_ids = tokenizer.encode(after_audio, add_special_tokens=False)
    prompt_ids = prefix_ids + [0] * fake_length + suffix_ids
    insertion = len(prefix_ids)

    prefill_path = MODELS / f"qwen3_prefill.{quantization}.onnx"
    decode_path = MODELS / f"qwen3_decode.{quantization}.onnx"
    embedding_name = (
        "qwen3_embed_tokens.int8.onnx"
        if quantization == "int8"
        else "qwen3_embed_tokens.fp32.onnx"
    )
    embedding_path = MODELS / embedding_name
    if not embedding_path.is_file():
        raise FileNotFoundError(
            "qwen3_embed_tokens.bf16.onnx is required to run Qwen3 generation"
        )
    embedding = make_session(embedding_path, threads)
    prompt_embeddings = embedding.run(None, {"input_ids": np.asarray([prompt_ids], np.int64)})[0]
    prompt_embeddings = prompt_embeddings.copy()
    if prompt_embeddings.shape[1] != len(prompt_ids):
        raise ValueError("Qwen3 token embedding count does not match the prompt")
    prompt_embeddings[:, insertion : insertion + fake_length] = audio_embeddings.astype(
        np.float32, copy=False
    )
    generated = cached_generation(
        prefill_path,
        decode_path,
        embedding,
        prompt_embeddings,
        max_new_tokens,
        threads,
    )
    text = (
        tokenizer.decode(generated, skip_special_tokens=True)
        .replace("/sil", " ")
        .strip()
    )

    vocabulary = load_ctc_tokenizer(ASSETS)
    alignment = ctc_align(ctc_logits[0], vocabulary.encode(text, disallowed_special=()))
    for item in alignment:
        item["token"] = vocabulary.decode([item["token_id"]])
    return text, {
        "audio_seconds": audio_seconds,
        "ctc_alignment": alignment,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--language", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--hotword", action="append", default=[])
    parser.add_argument("--quantization", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--package", type=Path, default=ROOT)
    args = parser.parse_args()
    global MODELS, ASSETS, QWEN
    MODELS = args.package / "models"
    ASSETS = args.package / "assets"
    QWEN = ASSETS / "qwen3-tokenizer"
    text, result = transcribe(
        args.audio,
        args.language,
        args.threads,
        args.max_new_tokens,
        args.hotword,
        args.quantization,
    )
    print(json.dumps({"text": text, **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
