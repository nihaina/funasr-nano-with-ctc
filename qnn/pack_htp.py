"""Pack QAIRT's static projection weights as symmetric block INT8.

Run on the unchanged, unquantized qnn-onnx-converter C++/tar outputs.
On-device graph composition expands each block into float. The HTP backend
compiles an FP16 context. Activations and masks are never INT8 calibrated.
"""

import argparse
import io
import re
import tarfile
from pathlib import Path

import numpy as np

BLOCK = 64
HEADER = """
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
static void* expand_weight(const void* data, unsigned int size) {
    // Keep addresses valid through graph finalization. dlclose releases the storage.
    static std::vector<std::unique_ptr<float[]>> store;
    const uint8_t* src = static_cast<const uint8_t*>(data);
    std::unique_ptr<float[]> value(new float[size]);
    for (unsigned int i = 0; i < size; i += 64, src += 68) {
        float scale;
        std::memcpy(&scale, src, sizeof(scale));
        auto* q = reinterpret_cast<const int8_t*>(src + 4);
        for (int k = 0; k < 64; ++k) value[i + k] = scale * q[k];
    }
    float* ptr = value.get();
    store.emplace_back(std::move(value));
    return ptr;
}
"""


def pack(source, dest, expected):
    text = source.with_suffix(".cpp").read_text()
    replacements = {}
    with (
        tarfile.open(source.with_suffix(".bin"), "r") as old,
        tarfile.open(dest.with_suffix(".bin"), "w", format=tarfile.USTAR_FORMAT) as new,
    ):
        for entry in old:
            assert entry.isfile() and entry.name.endswith(".raw")
            data = old.extractfile(entry).read()
            key = entry.name[:-4]
            dims = re.search(r"dimensions_" + re.escape(key) + r"\[\]\s*=\s*\{([^}]+)\}", text)
            if dims and len(dims[1].split(",")) == 2 and len(data) >= 512 * 512 * 4:
                w = np.frombuffer(data, "<f4").reshape(-1, BLOCK)
                scale = np.abs(w).max(1, keepdims=True) / np.float32(127)
                scale[scale == 0] = 1
                q = np.clip(np.rint(w / scale), -127, 127).astype("i1")
                data = np.concatenate([scale.astype("<f4").view("u1"), q.view("u1")], axis=1).tobytes()
                replacements[key] = w.size
                entry.size = len(data)
            new.addfile(entry, io.BytesIO(data))
    if len(replacements) != expected:
        raise ValueError((len(replacements), expected))

    def replace(m):
        key = m.group(1)
        if key not in replacements:
            return m.group()
        n = replacements.pop(key)
        return f".data=expand_weight(BINVARSTART({key}), {n}), .dataSize={n * 4}"

    text = re.sub(r"\.data=BINVARSTART\((\w+)\),\s*\.dataSize=BINLEN\(\1\)", replace, text)
    if replacements:
        raise ValueError(list(replacements)[:3])
    dest.with_suffix(".cpp").write_text(HEADER + text)
    print(dest, expected, "INT8 matrices")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--count", type=int, default=281)
    args = p.parse_args()
    pack(args.source, args.destination, args.count)
