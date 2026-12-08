"""Measure a checked 4 MiB PJRT upload and readback on the phone."""

import json
from statistics import median
from time import perf_counter_ns

import jax
import numpy as np


def main():
    device, = jax.devices("mali")
    source = np.arange(4 * 1024**2 // 4, dtype=np.float32)
    uploads = []
    readbacks = []
    for index in range(23):
        start = perf_counter_ns()
        value = jax.device_put(source, device).block_until_ready()
        uploaded = perf_counter_ns()
        received = np.asarray(value)
        returned = perf_counter_ns()
        if not np.array_equal(received, source):
            raise RuntimeError("Mali readback differs from the uploaded tensor")
        if index >= 3:
            uploads.append((uploaded - start) / 1e6)
            readbacks.append((returned - uploaded) / 1e6)
        value.delete()
    print(json.dumps({"upload_ms": median(uploads), "readback_ms": median(readbacks),
                      "measured_calls": len(uploads)}))


if __name__ == "__main__":
    main()
