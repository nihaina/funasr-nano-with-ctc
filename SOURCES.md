# Sources and pinned revisions

## Full Fun-ASR-Nano checkpoint

- ModelScope: `FunAudioLLM/Fun-ASR-Nano-2512`
- Complete `model.pt` revision: `db823224e5c2510001b4a3d3ed97f430bd52ac88`
- Complete `model.pt` size: `2127426538` bytes
- Complete `model.pt` SHA-256: `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`
- Complete ModelScope config revision: `3140` bytes, SHA-256 `daed38ea6484f5650fb32cbd9069b9aa13880acaf2bcb1f0bf4be2712837917c`
- Official CTC vocabulary `multilingual.tiktoken` revision: `9e733102544707cd890655071ee3f66269355165`
- CTC vocabulary SHA-256: `747979631e813193436aabcff7c1c235d37de8097b71c563ec8b63b7a515c718`

`model.pt` contains 914 audio encoder tensors, 36 audio adaptor tensors, 84 CTC decoder tensors, 2 CTC projection tensors, and 311 Qwen3 language-model tensors.

## Qwen3 tokenizer

The six Qwen tokenizer/config files are from `FunAudioLLM/Fun-ASR-Nano-2512/Qwen3-0.6B` at revision `c819b4dcbf5f76bc86f9cf488213606ca1832715`.

| File | SHA-256 |
| --- | --- |
| `config.json` | `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd` |
| `generation_config.json` | `2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2` |
| `merges.txt` | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` |
| `tokenizer.json` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `tokenizer_config.json` | `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101` |
| `vocab.json` | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |

## Component exporter

`tools/audio_features.py`, `tools/adaptor.py`, `tools/nano.py`, and `tools/torch_model.py` are derived from [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) commit `b944a685cac33bf6a6c9eed564dfa49b5a4f770b`, primarily `scripts/sense-voice/rknn/`. The component ONNX graphs use the complete official checkpoint, including the audio adaptor and CTC branch.

`tools/export_qwen3_decoder.py` exports separate prefill and one-token decode graphs from the official Qwen3-0.6B tensors. The graphs use FP32 inputs, weights, and logits so they run with CPU ONNX Runtime. Prefill and decode refer to the same named external weight files. `tools/export_embed_tokens.py` exports the full Qwen3 token embedding matrix as FP32 ONNX. The autoregressive generation loop and chat-template/audio placeholder assembly are implemented in `tools/orchestrator.py`.

The official upstream checkpoint's Qwen tensors are BF16. FP32 casting at export is the only parameter dtype conversion used for the Qwen3 ONNX runtime. The original official checkpoint is not included in the Git repository or release package.

## Sherpa-ONNX shared-encoder CTC package

- Sherpa-ONNX base model: `csukuangfj/sherpa-onnx-funasr-nano-int8-2025-12-30`
- Sherpa-ONNX runtime and model configuration: release `2.0.3`
- CTC checkpoint: [csukuangfj/funasr-nano-with-ctc](https://huggingface.co/csukuangfj/funasr-nano-with-ctc), `model.pt`
- CTC checkpoint SHA-256: `c586602a7782844f923e2dc02a968c8baa0cd58d5eca1e353dc6bb4e0be1be44`
- Its 1,000 tensors match the corresponding tensors in the complete official checkpoint byte-for-byte.
- The published INT8 graph uses the CTC branch exported from the complete official checkpoint. Those verified matching weights are composed with the official INT8 audio encoder and adaptor into `encoder_adaptor.int8.onnx`.
- Sherpa base model: [csukuangfj/sherpa-onnx-funasr-nano-int8-2025-12-30](https://huggingface.co/csukuangfj/sherpa-onnx-funasr-nano-int8-2025-12-30)
- `tools/export_sherpa_shared_ctc.py` preserves the Sherpa model metadata and packages its LLM, embedding, tokenizer, and CTC tokenizer files.
- The combined graph uses `x` as its `[1,T,560]` input and returns Sherpa-compatible `encoder_out` `[1,T,1024]` plus `ctc_logits` `[1,T,60515]`.
