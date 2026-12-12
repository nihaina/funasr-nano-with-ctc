# Validation record

## Checkpoint identity

- Official ModelScope checkpoint: `FunAudioLLM/Fun-ASR-Nano-2512`
- `model.pt` revision: `db823224e5c2510001b4a3d3ed97f430bd52ac88`
- `model.pt` SHA-256: `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`
- Qwen tokenizer revision: `c819b4dcbf5f76bc86f9cf488213606ca1832715`
- Export environment: Python 3.12.7, PyTorch 2.5.1+cpu, Transformers 4.57.6, ONNX 1.22.0, ONNX Runtime 1.20.1

## Audio components

Audio feature extraction follows the upstream Sherpa Fbank/LFR interface. The 16 kHz Mandarin fixture has 93 frames of width 560.

| Component | Output shape | Maximum PyTorch-to-ONNX error |
| --- | --- | ---: |
| Audio encoder | `[1,93,512]` | `2.19e-5` |
| Audio adaptor | `[1,93,1024]` | `1.236e-3` |
| CTC branch | `[1,93,60515]` | `1.02e-4` |

Each component also passed dynamic-length shape checks at 30, 93, and 121 frames.

## Qwen3 decoder

- The FP32 decoder uses a `qwen3_prefill.fp32.onnx` prompt/prefill graph and a `qwen3_decode.fp32.onnx` incremental graph with 28 key/value cache pairs.
- The graphs reference the same 197 FP32 external weight tensors totaling `2,383,937,536` bytes.
- The FP32 embedding ONNX output matched the official PyTorch embedding exactly for the validation IDs.
- ONNX Runtime CPU 1.20.1 executed the prefill and decode graphs with a 5-token prompt and one cached decode step.
- Prefill maximum logit error versus PyTorch was `1.86e-5`; maximum KV-cache error was `2.21e-4`.
- Cached decode maximum logit error was `1.86e-5`; maximum KV-cache error was `1.37e-4`. The selected next-token IDs matched.
- BF16 Qwen3 graphs were not usable with this CPU ONNX Runtime because required BF16 `Where` and `Mul` kernels were unavailable. The package therefore converts official BF16 Qwen weights to FP32 for the exported decoder.

## Full transcription sample

The full runtime was run against the 16 kHz `zh.wav` fixture from the upstream CTC model package. It returned `开饭时间早上九点至下午五点。` and produced 13 CTC token spans. Every CTC token span matched the same target IDs on the separately validated ONNX CTC logits. Token timing resolution is 60 ms.

The first end-to-end Windows CPU run peaked at approximately 9.6 GB process memory while loading and running the FP32 decoder.

## INT8 quantization

- ONNX Runtime dynamic QInt8 per-channel quantization converted 197 Qwen3 `MatMul` nodes in both prefill and decode to INT8 `MatMulInteger` operations.
- Shared Qwen3 external weights shrank from `2,383,937,536` FP32 bytes to `596,217,856` INT8 bytes.
- The Qwen3 token embedding is row-wise symmetric INT8 with FP32 scales. Its ONNX file is `156,190,673` bytes, down from `622,330,071` FP32 bytes.
- Audio INT8 component sizes are `225,161,765` bytes for the encoder, `12,786,422` bytes for the adaptor, and `39,848,275` bytes for the CTC branch.
- The complete INT8 runtime package was tested from its extracted-package layout on the same 5.592-second Mandarin sample. FP32 and INT8 produced the same transcript, `开饭时间早上九点至下午五点。`, and 13 aligned CTC tokens. The end frame for `至` moved from frame 59 to frame 58, a 60 ms shift.
- In a separate random-input Qwen3 prefill/decode comparison, prefill and decode next-token argmax did not both match FP32. This confirms that numerical differences can affect generated text even though the single audio sample transcript matched.

INT8 validation covers one Mandarin recording and one random decoder input. Evaluate domain and language accuracy on representative audio before choosing it for production.

The sample audio is for local validation only and is not included in the repository or release. The record covers one Mandarin sample and does not establish multilingual or long-form accuracy, Android/mobile execution, or hardware-accelerated execution.

## Sherpa-ONNX shared-encoder CTC package

- Sherpa-ONNX `2.0.3` loaded the combined graph from the final extracted-package layout.
- The 5.592-second, 16 kHz Mandarin fixture returned `开饭时间早上九点至下午五点。`.
- ONNX Runtime returned CTC logits with shape `[1,93,60515]` from the renamed graph and external data file.
- The 13 CTC tokens aligned to `开饭时间早上九点至下午五点`, matching the recognized text after excluding punctuation.
- The CTC frame interval is 60 ms. The final frame is clamped to the original audio duration.
- The merged CTC logits exactly matched the official INT8 CTC graph for the validation fixture. The Sherpa adaptor embeddings differ slightly from the official adaptor output.
- The app runs the combined graph in a separate ONNX Runtime session for CTC alignment after Sherpa transcription. This repeats audio feature extraction and the audio graph inference and loads a second copy of the graph weights.

This package was validated on Windows CPU. Android device memory use and timing have not been measured. These results cover one Mandarin sample and do not establish broader recognition accuracy.
