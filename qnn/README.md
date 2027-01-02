# Fun-ASR-Nano on Snapdragon Android devices

[32 vs 64 weights per scale on Android](block-size.md) · 64 remains the default.

## [Block INT8 model](https://github.com/nihaina/funasr-nano-with-ctc/releases/tag/qnn-int8-v1.0.0)

Quantized 8-second Fun-ASR-Nano audio encoder for Android arm64. Use `libfunasr_encoder_int8.so` alongside the [v1.1.0 INT8 package](https://github.com/nihaina/funasr-nano-with-ctc/releases/tag/v1.1.0). Weights are stored as block INT8 and expanded during on-device HTP compilation. Requires FP16-capable HTP. Tested on SM8650. The device BIN is specific to the model, hardware and QAIRT runtime.

Based on [Fun-ASR-Nano-2512](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) by FunAudioLLM. [Build guide](https://github.com/nihaina/funasr-nano-with-ctc/blob/main/qnn/README.md).

Run `bash qnn/build_int8.sh /absolute/path/to/export` after the masked export below. The packer processes 278 projection tensors in the converted graph. Run with the same funmask input names and shapes as the previous version, with attention bias −120 for the padded tail. For an existing cache, use a new model digest to avoid reusing a different binary.

## Earlier FP16 package

**On-device FP16 compilation**

Download [libfunasr_encoder_fp16.so](https://github.com/nihaina/funasr-nano-with-ctc/releases/download/qnn-sm8650-v1.0.0/libfunasr_encoder_fp16.so) and the [v1.1.0 INT8 components](https://github.com/nihaina/funasr-nano-with-ctc/releases/tag/v1.1.0). The library is an 8-second arm64 model for QAIRT 2.40.0.251030. It needs a compatible HTP runtime with floating-point support. The release retains its original tag. Only SM8650 has been tested on hardware.

Before loading the library, verify its [SHA-256](SHA256SUMS.txt) in private storage. Create the HTP backend and device with their default hardware settings. Compose the funmask graph with QnnModel_composeGraphs, use finalization optimization level 3, finalize the graph and save the context using QnnContext_getBinary. Verify the context by reloading it and running inference. Cache it per device, model digest and QAIRT version. Keep the generated BIN local to the device. The temporary SO can then be removed. Use a padding bias of -10000.

The 840.28 MiB library preserves the source weights until HTP compilation so the backend can perform its own FP16 conversion. Converting the weights earlier changed transcriptions on both test recordings. The on-device context was 448.14 MiB on SM8650. The 68 segments across the two recordings below matched the original SM8650 FP16 context for generated IDs, CTC frames and all 164 subtitles, including their timestamps.

**Earlier SM8650 contexts**

The following results are from the earlier device-specific contexts. The audio adaptor, Qwen3 decoder, tokenizers and CTC alignment still run on the CPU. Keep the ONNX encoder for CPU fallback.

| QNN context | Size | Padding bias | Median encoder time per segment | Reference CER |
| --- | ---: | ---: | ---: | ---: |
| encoder8_mask.bin (FP16) | 448.07 MiB | -10000 | 17.26 ms | 16.49% |
| encoder8_wmask.bin (W8A16) | 230.84 MiB | -120 | 34.32 ms | 17.26% |
| CPU INT8 baseline | | | 148.74 ms | 15.79% |

Those contexts targeted SM8650 (HTP v75, SoC model 57), QAIRT 2.40.0.251030. Tests used one Android 15 phone. Other SoCs and runtime versions have not been validated. Use a QNN runtime from your device integration or the Qualcomm SDK.

**Host integration**

Use mono 16 kHz audio. Limit each window to 128000 samples before feature extraction. The Android test selected low speech probability cuts between 4 and 8 seconds and kept the final shorter window. Extract 80-bin filterbanks with a 10 ms shift, no dither, Hamming windows and snip_edges disabled. Stack seven frames every six frames to get n rows, with 1 <= n <= 133. Pad very short clips to 1040 samples first.

All graph inputs and outputs are contiguous float32 tensors. Load graph funmask using the QNN HTP backend.

| Tensor | Shape | Values |
| --- | --- | --- |
| fbank | 1 × 133 × 560 | Stack real rows first, zero-fill the tail. |
| attention_bias | 1 × 1 × 1 × 133 | Use zero for valid keys and the padding bias above for the rest. |
| frame_mask | 1 × 133 × 1 | Use one for valid rows and zero for padding. |
| encoder_out | 1 × 133 × 512 | Pass only the first n rows to the adaptor and CTC. |

Use ceil(n/8) audio tokens. Each of the 70 attention blocks masks padded keys before Softmax and masks invalid values before the temporal convolution. Padding without these masks raised FP16 CER to 22.08% on the same reference set.

**Rebuild**

Use the original audio_encoder.onnx from the [v1.0.0 FP32 package](https://github.com/nihaina/funasr-nano-with-ctc/releases/tag/v1.0.0). Run the following commands from the repository root. The export was tested with Python 3.12, onnx 1.22.0, onnxruntime 1.28.0 and numpy 2.1.3. The calibration step also uses kaldi-native-fbank 1.23.3 and soundfile.

~~~sh
python qnn/export.py models/audio_encoder.onnx graphs
python qnn/calibration.py /path/to/mono-16k.wav samples
~~~

Use a long representative recording for calibration. The script takes 16 windows from the first 16 of 24 evenly spaced offsets. Calibration inputs and resulting quantization parameters vary with the recording. Generate the sample list with paths readable on the build host.

In the Linux x86-64 Qualcomm QAIRT 2.40.0.251030 Python 3.10 environment, set QNN_SDK_ROOT to the SDK directory and ANDROID_NDK_ROOT to Android NDK r28c. To build the Android library, only the export step is needed before running this command.

~~~sh
bash qnn/android.sh graphs
~~~

To rebuild the earlier SM8650 contexts, run one of the following commands. The second command also builds the quantized variant.

~~~sh
bash qnn/compile.sh graphs
bash qnn/compile.sh graphs samples/calmask.txt
~~~

The compiler creates a new directory for each run. HTP settings and the model input layouts are recorded in the JSON files and compile.sh. Paths and toolchain versions can affect the binary representation.

**Measurements**

Encoder times are medians from 3 runs of a 137.82-second multilingual recording with 22 identical input segments. The host enabled HTP performance mode. The separate CER test used 24 multilingual clips concatenated with one-second gaps (291.97 seconds, 46 segments, one run). We normalized text with NFKC and case folding and counted Unicode letters, numbers and combining marks. The 1286-character reference yielded 203 CPU errors, 212 FP16 errors and 222 W8A16 errors.

In a separate warm test on the shorter recording, preparing one segment ahead while generating the current segment on four CPU threads reduced median time from 12.85 to 11.85 seconds across four runs per configuration. Input windows, generated IDs, CTC frame boundaries and final subtitles matched between serial and pipelined FP16 runs. This comparison uses a single HTP context. Device load and temperature affect results.
