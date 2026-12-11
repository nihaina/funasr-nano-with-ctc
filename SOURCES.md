# Sources and model revision

## Official checkpoint

- ModelScope repository: `FunAudioLLM/Fun-ASR-Nano-2512`
- `model.pt` file revision: `db823224e5c2510001b4a3d3ed97f430bd52ac88`
- `model.pt` size: `2127426538` bytes
- `model.pt` SHA-256: `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`
- `multilingual.tiktoken` file revision: `9e733102544707cd890655071ee3f66269355165`
- `multilingual.tiktoken` SHA-256: `747979631e813193436aabcff7c1c235d37de8097b71c563ec8b63b7a515c718`

The ONNX export keeps the official audio encoder, CTC transformer decoder, and CTC projection weights. It removes the LLM and audio adaptor keys and instantiates the matching CTC branch. CTC alignment consumes the exact transcript tokens from the official `multilingual.tiktoken` vocabulary.

## Exporter implementation

The model modules in `tools/` are based on `k2-fsa/sherpa-onnx` commit `b944a685cac33bf6a6c9eed564dfa49b5a4f770b`, under `scripts/sense-voice/rknn/`:

- `adaptor.py`
- `nano.py`
- `torch_model.py`

The export configuration and dynamic axes follow `scripts/sense-voice/export_onnx_nano.py` at the same commit. This repository adds an explicit checkpoint path, pinned metadata, FP32/PyTorch parity checks, and the transcript-conditioned CTC Viterbi alignment utility.

Sherpa-ONNX code is licensed under Apache-2.0. Fun-ASR model weights remain subject to the terms published by the official model owner.
