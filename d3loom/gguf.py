"""GGUF v3 reader for the two hash-verified D3 files, including fused projections."""

import math
import struct

import numpy as np


def directory(path):
    with path.open("rb") as f:

        def unpack(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(unpack("Q")[0]).decode()

        def skip(kind):
            if kind == 8:
                f.seek(unpack("Q")[0], 1)
            elif kind == 9:
                dtype, length = unpack("IQ")
                for _ in range(length):
                    skip(dtype)
            else:
                f.seek((1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)[kind], 1)

        magic, version, count, metadata = unpack("4sIQQ")
        if (magic, version) != (b"GGUF", 3):
            raise ValueError("expected GGUF v3")
        for _ in range(metadata):
            string()
            skip(unpack("I")[0])
        entries = {}
        for _ in range(count):
            name = string()
            dims = unpack("Q" * unpack("I")[0])
            dtype, offset = unpack("IQ")
            values = math.prod(dims)
            size = {0: values * 4, 1: values * 2, 8: values // 32 * 34}[dtype]
            entries[name] = (offset, size)
        return (f.tell() + 31) // 32 * 32, entries


def load(gpu, path, codes=None):
    start, entries = directory(path)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=start)
    first = 0
    weights = {}
    if codes is not None:
        # Conversion scatters D3's 255 rows into an otherwise zero LM matrix.
        # Gather full Q8_0 blocks in model code order, with no requantization.
        stride = 2048 // 32 * 34
        offset, size = entries.pop("output.weight")
        if offset != 0 or size != stride * 248320 or len(set(codes)) != 255:
            raise ValueError("unexpected D3 readout")
        weights["readout"] = gpu.upload(data[:size].reshape(-1, stride)[codes])
        first = size
    base = gpu.upload(data[first:])
    for name, (offset, size) in entries.items():
        if offset < first or offset + size > data.size:
            raise ValueError(f"bad tensor extent for {name}")
        weights[name] = base + offset - first
    return weights
