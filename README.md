# Fun-ASR-Nano CTC Forced Aligner ONNX

将通义实验室官方 Fun-ASR-Nano checkpoint 中训练好的 CTC 分支导出为 ONNX，并用它把已知转写文本强制对齐到音频，输出逐 token 起止时间。

此 ONNX 包含音频编码器和 CTC 对齐分支。它不包含生成转写文本的 Qwen LLM。先用 ASR 得到文本，再把音频、文本和本仓库的 ONNX 交给对齐工具。

## 模型与验证

官方完整 checkpoint 来自 [FunAudioLLM/Fun-ASR-Nano-2512](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512)。本仓库使用的 `model.pt` 是官方文件 revision `db823224e5c2510001b4a3d3ed97f430bd52ac88`，大小 2,127,426,538 字节，SHA-256 为 `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`。它包含 LLM、audio adaptor、CTC decoder 和 CTC head。本导出保留 audio encoder 与 CTC 分支。

模型 I/O 使用 Sherpa-ONNX 的 Kaldi Fbank 与 LFR 前端。

| 名称 | 类型与形状 | 说明 |
| --- | --- | --- |
| `x` | float32 `[1, T, 560]` | 80-bin Fbank，拼接 7 帧，每 6 帧移动一次 |
| `logits` | float32 `[1, T, 60515]` | CTC 逐帧输出，blank ID 为 60514 |

每个输出帧对应 60 ms。对齐器把转写文本用同一官方 checkpoint 的 `multilingual.tiktoken` 编码，再用 CTC Viterbi 找出最可能的帧路径。它返回 tokenizer token 的起止帧和秒数。它不会自行生成转写文本，也不会把 token 时间合并成字幕句子。

| 资源 | 大小 |
| --- | ---: |
| FP32 `funasr_nano_ctc.onnx` | 约 1.03 GB |
| INT8 `funasr_nano_ctc.int8.onnx` | 约 264 MB |
| `multilingual.tiktoken` | 907,395 字节 |

FP32 ONNX 使用官方完整权重导出。5.592 秒中文样音的 FP32 logits 与 PyTorch CTC 分支逐帧比较，最大绝对误差为 `1.02e-4`，平均绝对误差为 `7.39e-6`，93 帧的 CTC 最优类别全部一致。指定文本生成的 13 个 token 时间段与官方 PyTorch `forced_align` 路径逐项一致。导出器另提供动态 MatMul INT8 量化版本。同一测试中，INT8 成功对齐 13 个 token，有一个边界相对 FP32 移动了一个 60 ms 帧。

## 下载模型

从 [GitHub Releases](https://github.com/nihaina/funasr-nano-with-ctc/releases/latest) 下载对应的 ONNX 文件和 `SHA256SUMS.txt`。仓库把脚本和 tokenizer 保存在 Git，ONNX 权重放在 Release 资源中。

```powershell
Get-FileHash .\funasr_nano_ctc.onnx -Algorithm SHA256
```

把实际值与 `SHA256SUMS.txt` 比较后使用模型。

## 导出

参考环境为 Python 3.12、PyTorch 2.5.1、ONNX 1.22.0、ONNX Runtime 1.20.1。`kaldi-native-fbank` 提取与模型训练时相同约定的声学特征。无需安装完整 FunASR Python 推理栈。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install modelscope
modelscope download --model FunAudioLLM/Fun-ASR-Nano-2512 --revision db823224e5c2510001b4a3d3ed97f430bd52ac88 --local_dir build/official
```

检查下载到的官方 `model.pt` 是否与此导出记录一致：

```powershell
Get-FileHash .\build\official\model.pt -Algorithm SHA256
```

导出 FP32 和动态量化 INT8 两种模型：

```powershell
python tools/export_ctc_onnx.py --checkpoint build/official/model.pt --output-dir build/export
```

只导出 FP32 时加 `--skip-int8`。完整 checkpoint 约 2.13 GB，导出需要临时磁盘空间来保存 FP32 ONNX。

## 强制对齐

使用 16 kHz 音频、对应转写文本和模型：

```powershell
python tools/validate_ctc_onnx.py `
  --model build/export/funasr_nano_ctc.onnx `
  --vocab assets/multilingual.tiktoken `
  --audio path/to/audio-16khz.wav `
  --text '需要对齐的转写文本' `
  --output build/alignment.json
```

JSON 中的 `alignment` 数组按官方 tokenizer 的 token 顺序给出 `token_id`、`start_frame`、`end_frame`、`start_time` 和 `end_time`。最后一帧结束时间可能按 60 ms 帧粒度略晚于音频的精确采样终点。传入的文本应与音频内容匹配，CTC 对齐会强制匹配该文本。

用原始官方 checkpoint 同时运行 PyTorch 参考分支并检查 ONNX logits：

```powershell
python tools/validate_ctc_onnx.py `
  --model build/export/funasr_nano_ctc.onnx `
  --checkpoint build/official/model.pt `
  --vocab assets/multilingual.tiktoken `
  --audio path/to/audio-16khz.wav `
  --text '需要对齐的转写文本' `
  --output build/alignment-and-parity.json
```

## 来源

- 模型权重与文本分词词表来自通义实验室在 ModelScope 的 Fun-ASR-Nano 官方仓库。
- ONNX 导出所用的 CTC PyTorch 模块源自 [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，文件及固定 commit 见 [SOURCES.md](SOURCES.md)。本仓库代码按 Apache-2.0 许可发布。
- 官方 ModelScope 模型卡没有填写机器可读的 license 字段。使用或重新分发模型权重时，请查阅上游模型卡当前公布的使用条款。本仓库的代码许可证不替代模型权重条款。

验证详情见 [VALIDATION.md](VALIDATION.md)。样音用于本地验证，没有随 Release 重新分发。

## English

This repository exports the trained CTC branch from the official Fun-ASR-Nano checkpoint and provides Viterbi forced alignment for a supplied transcript. It does not contain the Qwen LLM transcription branch. Run ASR separately, then pass the audio and its transcript to the aligner. See the commands above and `SOURCES.md` for pinned checkpoint, vocabulary, and exporter provenance.
