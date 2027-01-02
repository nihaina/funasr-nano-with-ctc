"""Pack QAIRT's static projection weights as symmetric block INT8.

Run on the unchanged, unquantized qnn-onnx-converter C++/tar outputs.
On-device graph composition expands each block into float. The HTP backend
compiles an FP16 context. The default release uses 64 weights per scale.
Use --block 32 for the paired experiment. Activations and masks stay floating point.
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
    for (unsigned int i = 0; i < size; i += @BLOCK@, src += @STRIDE@) {
        float scale;
        std::memcpy(&scale, src, sizeof(scale));
        auto* q = reinterpret_cast<const int8_t*>(src + 4);
        for (int k = 0; k < @BLOCK@; ++k) value[i + k] = scale * q[k];
    }
    float* ptr = value.get();
    store.emplace_back(std::move(value));
    return ptr;
}
"""


def pack(source, dest, expected, block=BLOCK):
    if block not in (32, 64):
        raise ValueError("Use 32 or 64 weights per scale")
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
                if not data or len(data) % (block * 4):
                    raise ValueError(f"Unaligned projection {key} for block={block}")
                w = np.frombuffer(data, "<f4").reshape(-1, block)
                if not np.isfinite(w).all():
                    raise ValueError(f"Non-finite weight in {key}")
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
    header = HEADER.replace("@BLOCK@", str(block)).replace("@STRIDE@", str(block + 4))
    dest.with_suffix(".cpp").write_text(header + text)
    print(dest, expected, "INT8 matrices, block", block)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--count", type=int, default=278)
    p.add_argument("--block", type=int, choices=(32, 64), default=BLOCK)
    args = p.parse_args()
    pack(args.source, args.destination, args.count, args.block)
