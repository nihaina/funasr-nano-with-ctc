# Fun-ASR-Nano · INT8 block-size comparison on Android

**Keep the 64-weight release default.** Blocks of 32 lower the relative L2 error of the packed projection weights from 0.6943% to 0.5977%. The paired transcription test did not show a consistent accuracy or latency advantage. The smaller blocks increased the weight library size by about 6%. The local HTP context size was unchanged for each window.

The packer uses one little-endian FP32 scale per block of signed INT8 weights. The scale is the maximum absolute weight divided by 127, with a scale of one for an all-zero block. Each weight is rounded to the nearest integer and clipped to [−127, 127]. This costs 8.5 bits per weight at 64 and 9 bits at 32, excluding unpacked parameters and the wrapper. The values are expanded for graph composition. Both configurations use the same FP16 HTP path.

## Results

| Window (s) | Weights per scale | Library MiB | Device BIN MiB | Segments | Chinese CER | Japanese CER | English WER | Median ms per segment, runs A / B |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| 8 | 64 | 229.07 | 447.22 | 113 | 83/799 (10.39%) | 94/1168 (8.05%) | 40/525 (7.62%) | 726.53 / 675.26 |
| 8 | 32 | 242.08 | 447.22 | 113 | 83/799 (10.39%) | 94/1168 (8.05%) | 42/525 (8.00%) | 649.33 / 750.79 |

[Raw counts, file digests and timings](block-size.json). Errors include insertions, substitutions and deletions. Lower is better. Weight error measures the L2 norm of reconstruction error divided by the L2 norm of the original converted matrices.

## Test protocol

- One Snapdragon 8 Gen 3 (SM8650), Android 15, arm64. QAIRT 2.40.0.251030 conversion tools and QNN 2.53.0.261127 runtime. Each library compiled on this phone, reopened and processed the full test set. This was a single-lane measurement with automatic language selection and no hotwords.
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs) test subset, 24 clips each for Mandarin, Japanese and English. Previously extracted speech spans with padding were joined in recording order, giving 609.485 s of mono 16 kHz PCM. Each clip starts a new recognition sequence. Overlong clips use a low Silero VAD probability cut within the second half of the permitted window. All PCM samples were accounted for. The paired variants used exactly the same boundaries.
- For each window two runs were made with reversed execution order. Both runs returned identical transcriptions per build. Join the segment outputs per recording, with spaces in English, and apply NFKC and lowercase. Count letters and digits for Chinese and Japanese, and alphanumeric words with internal apostrophes for English. Ignore punctuation. Keep numerals as transcribed.
- Timings include PCM feature extraction, the HTP encoder, the CPU audio adaptor and full CPU text generation with CTC alignment using the v1.1.0 INT8 components and four CPU threads. No alignment errors were reported. The encoding stage alone had medians of 23.11 / 23.01 ms for 64 and 23.05 / 23.41 ms for 32, including the features and adaptor.
- Timings exclude compilation, model loading, segmentation and user interface work. No frequency lock was applied. Results describe these clips and this device only. They are too small a sample to rank configurations in general.

## Reproduce the packing

Prepare the [masked floating-point graph](README.md) and the QAIRT SDK environment first. Use distinct clean working directories for the two conversions. The optional final argument is 64 by default.

```sh
bash /path/to/repo/qnn/build_int8.sh /path/to/graphs 64
bash /path/to/repo/qnn/build_int8.sh /path/to/graphs 32
```

For an existing unquantized converter output, run `python qnn/pack_htp.py plain/funmask packed/funmask --block 32` in a workspace with a separate output directory.

Use an isolated output directory and compile a new device context per library. Both the default and experimental packing scripts reproduced the weight payloads and generated C++ used for the comparison. The 32-weight binaries are local test artifacts. The Android app continues to verify the published 64-weight release by SHA-256.
