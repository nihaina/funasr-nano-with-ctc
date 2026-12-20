#!/usr/bin/env bash
# Use QAIRT 2.40.0.251030 with Python 3.10 and Android NDK r28c on x86-64 Linux.
set -euo pipefail
: "${QNN_SDK_ROOT:?Set QNN_SDK_ROOT to qairt/2.40.0.251030}"
: "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT to the Android NDK}"
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$ANDROID_NDK_ROOT:$PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
model=$(realpath "$1/masked.onnx")
work=$(mktemp -d "$PWD/android-8s.XXXXXXXX")
cd "$work"
# Preserve source weights. The HTP backend applies FP16 math during on-device compilation.
qnn-onnx-converter -i "$model" -o funmask.cpp \
  --input_layout fbank NFC --input_layout attention_bias NHWC --input_layout frame_mask NFC \
  --no_simplification --preserve_io
qnn-model-lib-generator -c funmask.cpp -b funmask.bin -t aarch64-android \
  -l funasr_encoder_fp16 -o lib
cd lib/aarch64-android
pwd
sha256sum libfunasr_encoder_fp16.so
