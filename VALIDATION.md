# Validation record

## Official checkpoint

- ModelScope model: `FunAudioLLM/Fun-ASR-Nano-2512`
- `model.pt` revision: `db823224e5c2510001b4a3d3ed97f430bd52ac88`
- `model.pt` SHA-256: `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`
- Checkpoint size: 2,127,426,538 bytes
- PyTorch: 2.5.1+cpu
- ONNX opset: 13
- ONNX Runtime: 1.20.1 CPUExecutionProvider

## Audio and transcript

The local-only fixture was `zh.wav` from the CTC model package at [csukuangfj/funasr-nano-with-ctc](https://huggingface.co/csukuangfj/funasr-nano-with-ctc/tree/main), 16 kHz mono, 5.592 seconds. It is not included in this repository or the release. The supplied transcript was `开饭时间早上九点至下午五点`.

## FP32

- Fbank/LFR input: `[1, 93, 560]`
- CTC logits: `[1, 93, 60515]`
- Maximum absolute difference from official-checkpoint PyTorch CTC logits: `0.00010204315185546875`
- Mean absolute difference: `0.000007392196494038217`
- Frame argmax mismatches: `0`
- Forced-alignment tokens: `13`
- NumPy Viterbi token/frame spans exactly matched `torchaudio.functional.forced_align` on the same logits and target IDs.

## INT8

- Model size: 263,532,101 bytes
- CTC logits shape: `[1, 93, 60515]`
- Forced-alignment tokens: `13`
- One token boundary moved by one 60 ms CTC frame compared with FP32 on this fixture.

This record covers one short Mandarin sample. It does not represent multilingual, long-form, Android-device, or hardware-accelerated evaluation.
