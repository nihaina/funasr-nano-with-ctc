# Fun-ASR-Nano Full ONNX Export

This repository exports and packages the **complete official Fun-ASR-Nano-2512 checkpoint** as ONNX components. The package includes speech recognition, the Qwen3-0.6B language model, CTC forced alignment, and the matching tokenizers. The Python runtime joins the components and runs the Qwen3 KV-cache loop.

The exported checkpoint is the complete official ModelScope `FunAudioLLM/Fun-ASR-Nano-2512` `model.pt`, revision `db823224e5c2510001b4a3d3ed97f430bd52ac88`, 2,127,426,538 bytes, SHA-256 `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`. The package retains every trained encoder, adaptor, CTC, and Qwen3 language-model weight.

## Download

Download every `funasr-nano-full-onnx.7z.###` volume and `SHA256SUMS-volumes.txt` from the [latest release](https://github.com/nihaina/funasr-nano-with-ctc/releases/latest). Verify the volume hashes, place all volumes in one directory, and extract the first volume with 7-Zip.

```powershell
Get-FileHash .\funasr-nano-full-onnx.7z.001 -Algorithm SHA256
Get-FileHash .\funasr-nano-full-onnx.7z.002 -Algorithm SHA256
7z x .\funasr-nano-full-onnx.7z.001
```

Compare both hashes with `SHA256SUMS-volumes.txt` from the release before extracting.

The extracted directory contains `models/`, `assets/`, and `SHA256SUMS.txt`. The final file lists hashes for every model and tokenizer file. The Qwen decoder uses one external weight file per tensor. Keep all files in `models/` together with their original filenames.

## Run speech recognition and alignment

Requirements are Python 3.12, PyTorch 2.5.1, Transformers 4.57.6, ONNX 1.22, ONNX Runtime 1.20.1, NumPy, `kaldi-native-fbank`, `soundfile`, and `tiktoken`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/orchestrator.py path\to\audio-16khz.wav --package path\to\extracted\package
```

The runtime returns Fun-ASR text and CTC token alignment spans with start and end times in seconds. It processes one 16 kHz audio file per invocation. Options include `--language Chinese`, `--hotword 热词`, `--threads 4`, and `--max-new-tokens 512`.

To align a known transcript without running Qwen3, use the CTC branch directly:

```powershell
python tools/validate_ctc_onnx.py `
  --model path\to\extracted\package\models\ctc_decoder.onnx `
  --vocab path\to\extracted\package\assets\multilingual.tiktoken `
  --audio path\to\audio-16khz.wav `
  --text '已知转写文本'
```

## Package components

| Component | ONNX interface | Purpose |
| --- | --- | --- |
| `audio_encoder.onnx` | `[1,T,560] → [1,T,512]` | SenseVoice audio encoder |
| `audio_adaptor.onnx` | `[1,T,512] → [1,T,1024]` | Projects audio features into Qwen3 embeddings |
| `qwen3_prefill.fp32.onnx` | `[1,S,1024] → logits + KV cache` | Runs the initial prompt and audio embeddings |
| `qwen3_decode.fp32.onnx` | one token + KV cache → logits + updated cache | Autoregressive Qwen3 generation |
| `qwen3_embed_tokens.fp32.onnx` | token IDs → `[1,S,1024]` | Embeds the next generated token |
| `ctc_decoder.onnx` | `[1,T,512] → [1,T,60515]` | Predicts text-conditioned token alignment |

The Qwen3 prefill and decode graphs share one set of FP32 external weights. `models/` also contains the Qwen embedding matrix. `assets/` contains the official `multilingual.tiktoken` CTC vocabulary and the six Qwen3 tokenizer/config files.

## Export from the official checkpoint

Download the complete source model from the pinned ModelScope revision and the Qwen tokenizer files listed in `SOURCES.md`.

```powershell
modelscope download --model FunAudioLLM/Fun-ASR-Nano-2512 --revision db823224e5c2510001b4a3d3ed97f430bd52ac88 --local_dir build/official
Get-FileHash .\build\official\model.pt -Algorithm SHA256
```

Export audio and CTC components:

```powershell
python tools/export_audio_components.py --checkpoint build/official/model.pt --output-dir build/models
python tools/export_ctc_onnx.py --checkpoint build/official/model.pt --output-dir build/ctc-only
```

Export the Qwen3 prefill/decode graphs and share their FP32 external weights:

```powershell
python tools/export_qwen3_decoder.py `
  --checkpoint build/official/model.pt `
  --config assets/qwen3-tokenizer/config.json `
  --output-dir build/models `
  --dtype fp32 `
  --share-external-weights
python tools/export_embed_tokens.py `
  --checkpoint build/official/model.pt `
  --output build/models/qwen3_embed_tokens.fp32.onnx
```

The checkpoint is converted from BF16 to FP32 for the Qwen3 ONNX decoder. The final FP32 decoder package is about 2.38 GB of external weights. Keep the prefill graph, decode graph, and shared external files together.

## Validation

The complete runtime was exercised on the Mandarin sample `zh.wav` from the upstream CTC package. It produced `开饭时间早上九点至下午五点。` and aligned 13 CTC tokens. Audio encoder/adaptor/CTC output parity, Qwen decoder prefill/decode and KV-cache checks, and exact upstream checkpoint revisions are recorded in `VALIDATION.md`.

## Sources and model terms

See [SOURCES.md](SOURCES.md) for upstream repositories, pinned revisions, file hashes, and Sherpa-ONNX exporter provenance. The official ModelScope card has no machine-readable model-license field. Review the upstream model terms before using or redistributing the checkpoint-derived weights. The repository's Apache-2.0 code license does not replace upstream model terms.
