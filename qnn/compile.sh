#!/usr/bin/env bash
# Run in the QAIRT 2.40.0.251030 x86-64 Linux Python 3.10 environment.
# Input directory contains masked.onnx from export.py. Optional second argument
# is an absolute calibration list for the W8A16 encoder.
set -euo pipefail
: "${QNN_SDK_ROOT:?Set QNN_SDK_ROOT to qairt/2.40.0.251030}"
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
scripts=$(cd "$(dirname "$0")" && pwd)
model=$(realpath "$1/masked.onnx")
calibration=${2:-}
if [[ -n "$calibration" ]]; then calibration=$(realpath "$calibration"); fi
work=$(mktemp -d "$PWD/htp-8s.XXXXXXXX")
cp "$scripts"/mhtp.json "$scripts"/mbackend.json "$work"/
cd "$work"
qairt-converter -i "$model" -o funmask.dlc \
  --source_model_input_layout fbank NFC --desired_input_layout fbank NFC \
  --source_model_output_layout encoder_out NFC --desired_output_layout encoder_out NFC \
  --onnx_skip_simplification \
  --source_model_input_layout attention_bias NHWC --desired_input_layout attention_bias NHWC \
  --source_model_input_layout frame_mask NFC --desired_input_layout frame_mask NFC
compile_graph() {
  qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
    --dlc_path "$1" --config_file mbackend.json --binary_file "$2" --output_dir . --log_level info
}
compile_graph funmask.dlc encoder8_mask
if [[ -n "$calibration" ]]; then
  qairt-quantizer --input_dlc funmask.dlc --output_dlc qmask.dlc --input_list "$calibration" \
    --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32 --use_per_row_quantization --preserve_io_datatype
  compile_graph qmask.dlc encoder8_wmask
fi
echo "$work"
sha256sum *.bin
