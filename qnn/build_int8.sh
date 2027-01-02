#!/usr/bin/env bash
# Run in the QAIRT 2.40 Linux environment with Android NDK r28c.
set -eu
: "${QNN_SDK_ROOT:?Set QNN_SDK_ROOT}"
: "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT}"
export PATH="$ANDROID_NDK_ROOT:$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
scripts=$(cd "$(dirname "$0")" && pwd)
input=$(realpath "$1")
block="${2:-64}"
case "$block" in 32|64) ;; *) echo "Block must be 32 or 64" >&2; exit 2 ;; esac
mkdir -p plain "packed-$block"
cd plain
qnn-onnx-converter -i "$input/masked.onnx" -o funmask.cpp --input_layout fbank NFC \
 --input_layout attention_bias NHWC --input_layout frame_mask NFC --no_simplification --preserve_io
cd "../packed-$block"
python "$scripts/pack_htp.py" ../plain/funmask funmask --count 278 --block "$block"
qnn-model-lib-generator -c funmask.cpp -b funmask.bin -t aarch64-android -l funasr_encoder_int8 -o lib
sha256sum lib/aarch64-android/libfunasr_encoder_int8.so
