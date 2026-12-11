#!/usr/bin/env python3
"""Run a Fun-ASR-Nano CTC ONNX model and align a supplied transcript."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent))


PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| "
    r"[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True, help="CTC ONNX model")
    parser.add_argument(
        "--vocab", type=Path, required=True, help="Official multilingual.tiktoken"
    )
    parser.add_argument("--audio", type=Path, required=True, help="16 kHz audio")
    parser.add_argument("--text", required=True, help="Transcript to align")
    parser.add_argument("--output", type=Path, help="Write alignment JSON here")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional official model.pt for PyTorch-to-ONNX parity checks",
    )
    parser.add_argument(
        "--max-abs-tolerance",
        type=float,
        default=1e-3,
        help="Maximum absolute logit error allowed by the optional checkpoint check",
    )
    parser.add_argument("--blank-id", type=int, default=60_514)
    return parser.parse_args()


def load_features(audio_path: Path) -> tuple[np.ndarray, int, float]:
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
    fbank.accept_waveform(sample_rate, (samples * 32_768.0).tolist())
    fbank.input_finished()
    frames = np.stack(
        [fbank.get_frame(index) for index in range(fbank.num_frames_ready)]
    )

    window_size = 7
    window_shift = 6
    frame_count = (len(frames) - window_size) // window_shift + 1
    features = np.stack(
        [
            frames[index * window_shift : index * window_shift + window_size].reshape(
                -1
            )
            for index in range(frame_count)
        ]
    ).astype(np.float32, copy=False)
    return features, sample_rate, audio_seconds


def load_encoding(vocab_path: Path) -> tiktoken.Encoding:
    ranks = {}
    for line in vocab_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return tiktoken.Encoding(
        name=vocab_path.name,
        pat_str=PATTERN,
        mergeable_ranks=ranks,
        special_tokens={},
    )


def ctc_forced_align(
    logits: np.ndarray, targets: list[int], blank_id: int
) -> list[dict[str, int | float]]:
    """Viterbi CTC alignment for logits with shape [frames, classes]."""
    frame_count, class_count = logits.shape
    if not 0 <= blank_id < class_count:
        raise ValueError(f"CTC blank ID {blank_id} is outside the output vocabulary")
    if any(target < 0 or target >= class_count for target in targets):
        raise ValueError("Transcript token ID falls outside the model vocabulary")
    if not targets:
        return []
    expanded = np.full(2 * len(targets) + 1, blank_id, dtype=np.int64)
    expanded[1::2] = np.asarray(targets, dtype=np.int64)
    state_count = len(expanded)
    minimum_frames = len(targets) + sum(
        targets[index] == targets[index - 1] for index in range(1, len(targets))
    )
    if frame_count < minimum_frames:
        raise ValueError(
            f"Audio has {frame_count} CTC frames but transcript needs at least "
            f"{minimum_frames} frames"
        )

    normalizer = np.logaddexp.reduce(logits, axis=-1)
    scores = np.full(state_count, -np.inf, dtype=np.float64)
    scores[0] = logits[0, blank_id] - normalizer[0]
    scores[1] = logits[0, expanded[1]] - normalizer[0]
    backpointers = np.full((frame_count, state_count), -1, dtype=np.int32)
    backpointers[0, :2] = (0, 1)

    for frame in range(1, frame_count):
        next_scores = np.full(state_count, -np.inf, dtype=np.float64)
        for state in range(state_count):
            best_state = state
            best_score = scores[state]
            if state > 0 and scores[state - 1] > best_score:
                best_state, best_score = state - 1, scores[state - 1]
            if (
                state > 1
                and expanded[state] != blank_id
                and expanded[state] != expanded[state - 2]
                and scores[state - 2] > best_score
            ):
                best_state, best_score = state - 2, scores[state - 2]
            if np.isfinite(best_score):
                token_id = expanded[state]
                next_scores[state] = (
                    best_score + logits[frame, token_id] - normalizer[frame]
                )
                backpointers[frame, state] = best_state
        scores = next_scores

    final_state = state_count - 1
    if state_count > 1 and scores[state_count - 2] > scores[final_state]:
        final_state -= 1
    if not np.isfinite(scores[final_state]):
        raise ValueError("No valid CTC path exists for the supplied transcript")

    states = np.empty(frame_count, dtype=np.int32)
    states[-1] = final_state
    for frame in range(frame_count - 1, 0, -1):
        states[frame - 1] = backpointers[frame, states[frame]]

    spans = []
    seconds_per_frame = 0.06
    for token_index, token_id in enumerate(targets):
        positions = np.flatnonzero(states == 2 * token_index + 1)
        if positions.size == 0:
            raise ValueError(f"Transcript token {token_index} has no aligned frame")
        start_frame = int(positions[0])
        end_frame = int(positions[-1]) + 1
        spans.append(
            {
                "token_id": token_id,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_time": start_frame * seconds_per_frame,
                "end_time": end_frame * seconds_per_frame,
            }
        )
    return spans


def main() -> None:
    args = parse_args()
    features, sample_rate, audio_seconds = load_features(args.audio)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: features[None]})[0]
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError(f"Expected logits [1, T, C], got {logits.shape}")

    parity = None
    if args.checkpoint:
        import torch

        from nano import Nano

        state_dict = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        ctc_state = {
            key: value
            for key, value in state_dict.items()
            if "llm" not in key and "audio_adaptor" not in key
        }
        del state_dict
        reference_model = Nano(vocab_size=60_515)
        reference_model.load_state_dict(ctc_state, strict=True)
        del ctc_state
        reference_model.eval()
        with torch.inference_mode():
            reference = reference_model(torch.from_numpy(features[None])).numpy()
        del reference_model
        if reference.shape != logits.shape:
            raise ValueError(
                f"PyTorch logits shape {reference.shape} differs from ONNX {logits.shape}"
            )
        difference = np.abs(reference - logits)
        parity = {
            "checkpoint": str(args.checkpoint),
            "max_abs_error": float(difference.max()),
            "mean_abs_error": float(difference.mean()),
            "argmax_mismatch_frames": int(
                np.count_nonzero(reference.argmax(axis=-1) != logits.argmax(axis=-1))
            ),
        }
        if parity["max_abs_error"] > args.max_abs_tolerance:
            raise ValueError(
                f"PyTorch-to-ONNX max error {parity['max_abs_error']:.6g} exceeds "
                f"tolerance {args.max_abs_tolerance:.6g}"
            )
        if parity["argmax_mismatch_frames"] != 0:
            raise ValueError(
                "PyTorch and ONNX select different CTC classes on one or more frames"
            )

    encoding = load_encoding(args.vocab)
    target_ids = encoding.encode(args.text, disallowed_special=())
    if not target_ids:
        raise ValueError("Transcript contains no tokenizer tokens")
    if args.blank_id in target_ids:
        raise ValueError("Transcript encoded to the CTC blank ID")

    report = {
        "model": str(args.model),
        "audio": str(args.audio),
        "audio_seconds": audio_seconds,
        "ctc_frame_coverage_seconds": len(features) * 0.06,
        "sample_rate": sample_rate,
        "feature_shape": list(features.shape),
        "logits_shape": list(logits.shape),
        "text": args.text,
        "target_ids": target_ids,
        "alignment": ctc_forced_align(logits[0], target_ids, args.blank_id),
    }
    if parity is not None:
        report["pytorch_parity"] = parity
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
