#!/usr/bin/env python3
"""Compare Qwen3 ONNX prefill/decode and embeddings to the official checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache


LAYERS = 28
HIDDEN_SIZE = 1_024


def options(threads: int) -> ort.SessionOptions:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    return session_options


def additive_mask(query_length: int, past_length: int) -> np.ndarray:
    total_length = query_length + past_length
    mask = np.full(
        (1, 1, query_length, total_length),
        np.finfo(np.float32).min,
        dtype=np.float32,
    )
    for query in range(query_length):
        mask[:, :, query, : past_length + query + 1] = 0.0
    return mask


def cache_numpy(cache) -> list[np.ndarray]:
    return [tensor.detach().cpu().numpy() for layer in cache.to_legacy_cache() for tensor in layer]


def feed_cache(feed: dict[str, np.ndarray], cache: list[np.ndarray]) -> None:
    for layer in range(LAYERS):
        feed[f"past_key_{layer}"] = cache[layer * 2]
        feed[f"past_value_{layer}"] = cache[layer * 2 + 1]


def max_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    started = time.time()
    torch.manual_seed(20261211)
    np.random.seed(20261211)

    config = AutoConfig.from_pretrained(args.config)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.float32, attn_implementation="eager"
    )
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    llm_weights = {
        name.removeprefix("llm."): value.float()
        for name, value in checkpoint.items()
        if name.startswith("llm.")
    }
    del checkpoint
    model.load_state_dict(llm_weights, strict=True, assign=True)
    del llm_weights
    model.eval()

    session_options = options(args.threads)
    embedding = ort.InferenceSession(
        str(args.models / "qwen3_embed_tokens.fp32.onnx"),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    prefill = ort.InferenceSession(
        str(args.models / "qwen3_prefill.fp32.onnx"),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    decode = ort.InferenceSession(
        str(args.models / "qwen3_decode.fp32.onnx"),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    token_ids = torch.tensor([[151644, 872, 151645, 151644, 77091]])
    torch_embeddings = model.get_input_embeddings()(token_ids)
    onnx_embeddings = embedding.run(None, {"input_ids": token_ids.numpy()})[0]

    prompt_length = token_ids.shape[1]
    mask = additive_mask(prompt_length, 0)
    positions = torch.arange(prompt_length, dtype=torch.long)[None]
    with torch.inference_mode():
        torch_prefill = model(
            inputs_embeds=torch_embeddings,
            attention_mask=torch.from_numpy(mask),
            position_ids=positions,
            use_cache=True,
        )

    prefill_feed = {
        "inputs_embeds": onnx_embeddings,
        "attention_mask": mask,
        "position_ids": positions.numpy(),
    }
    onnx_prefill = prefill.run(None, prefill_feed)
    prefill_logits_error = max_error(
        onnx_prefill[0], torch_prefill.logits[:, -1, :].numpy()
    )
    prefill_cache_error = max(
        max_error(actual, expected)
        for actual, expected in zip(onnx_prefill[1:], cache_numpy(torch_prefill.past_key_values))
    )

    token_id = int(np.argmax(onnx_prefill[0], axis=-1)[0])
    next_ids = np.asarray([[token_id]], dtype=np.int64)
    next_embeddings = embedding.run(None, {"input_ids": next_ids})[0]
    past = list(onnx_prefill[1:])
    past_cache = DynamicCache.from_legacy_cache(
        tuple(
            (torch.from_numpy(past[layer * 2]), torch.from_numpy(past[layer * 2 + 1]))
            for layer in range(LAYERS)
        )
    )
    next_mask = additive_mask(1, prompt_length)
    next_position = torch.tensor([[prompt_length]], dtype=torch.long)
    with torch.inference_mode():
        torch_decode = model(
            inputs_embeds=torch.from_numpy(next_embeddings),
            attention_mask=torch.from_numpy(next_mask),
            position_ids=next_position,
            cache_position=next_position[0],
            past_key_values=past_cache,
            use_cache=True,
        )

    decode_feed = {
        "inputs_embeds": next_embeddings,
        "attention_mask": next_mask,
        "position_ids": next_position.numpy(),
    }
    feed_cache(decode_feed, past)
    onnx_decode = decode.run(None, decode_feed)
    decode_logits_error = max_error(
        onnx_decode[0], torch_decode.logits[:, -1, :].numpy()
    )
    decode_cache_error = max(
        max_error(actual, expected)
        for actual, expected in zip(onnx_decode[1:], cache_numpy(torch_decode.past_key_values))
    )
    report = {
        "embedding_max_abs_error": max_error(
            onnx_embeddings, torch_embeddings.detach().numpy()
        ),
        "prefill_max_logit_error": prefill_logits_error,
        "prefill_max_cache_error": prefill_cache_error,
        "decode_max_logit_error": decode_logits_error,
        "decode_max_cache_error": decode_cache_error,
        "next_token_argmax_matches": int(np.argmax(onnx_decode[0], axis=-1)[0])
        == int(torch_decode.logits[:, -1, :].argmax(dim=-1)[0]),
        "elapsed_seconds": time.time() - started,
    }
    result = json.dumps(report, indent=2) + "\n"
    print(result, end="")
    if args.output:
        args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
