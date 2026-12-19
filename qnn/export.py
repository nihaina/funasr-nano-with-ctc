"""Generate the 8-second static Fun-ASR-Nano encoder with padding masks."""
import argparse
import hashlib
from pathlib import Path
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

SOURCE_SHA256 = "7e170a4f95dd69231def9f4de566e86892ee95e938f849d73ab5d5d4cbd44e0c"
FRAMES = ((8 * 16000 + 80) // 160 - 7) // 6 + 1

def export(source, dest):
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Unsupported encoder, SHA-256 {digest}")
    dest.mkdir(parents=True, exist_ok=True)
    static = dest / "static.onnx"
    masked = dest / "masked.onnx"
    if static.exists() or masked.exists():
        raise FileExistsError("Choose a fresh output directory")
    options = ort.SessionOptions()
    options.add_free_dimension_override_by_name("frames", FRAMES)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 3
    options.optimized_model_filepath = str(static)
    session = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].shape != [1, FRAMES, 560] or session.get_outputs()[0].shape != [1, FRAMES, 512]:
        raise ValueError("Unexpected fixed tensor size")
    del session
    model = onnx.load(static)
    graph = model.graph
    graph.input.extend([
        helper.make_tensor_value_info("attention_bias", TensorProto.FLOAT, [1, 1, 1, FRAMES]),
        helper.make_tensor_value_info("frame_mask", TensorProto.FLOAT, [1, FRAMES, 1]),
    ])
    nodes = []
    attention = convolution = 0
    for node in graph.node:
        if node.op_type == "Softmax":
            # Prevent padded keys from contributing to real queries.
            name = node.name + "_masked"
            nodes.append(helper.make_node("Add", [node.input[0], "attention_bias"], [name], name=name+"_add"))
            node.input[0] = name
            attention += 1
        if node.op_type == "Transpose" and node.input[0].endswith("Split_output_2"):
            # Mask V on the FSMN branch before the depthwise temporal convolution.
            name = node.name + "_valid"
            nodes.append(helper.make_node("Mul", [node.input[0], "frame_mask"], [name], name=name+"_mul"))
            node.input[0] = name
            convolution += 1
        nodes.append(node)
    if (attention, convolution) != (70, 70):
        raise ValueError(f"Unexpected graph structure {attention}, {convolution}")
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, masked)
    del model, graph, nodes
    onnx.checker.check_model(str(masked))
    print(masked, FRAMES, attention, convolution)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest)
