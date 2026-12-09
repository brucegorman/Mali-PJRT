"""On-phone, resident FP32 stem dW microbenchmark using the timestamp worker."""

import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np


def main():
    output = Path(sys.argv[1])
    device, = jax.devices("mali")
    jax.config.update("jax_enable_compilation_cache", False)
    rng = np.random.default_rng(47)
    count = 16 * 32 * 32
    dy = rng.standard_normal((count, 16), dtype=np.float32) * np.float32(0.02)
    x = rng.standard_normal((count, 9, 3), dtype=np.float32)
    expected = x.reshape(count, 27).T @ dy

    @jax.jit
    def weight_grad(y, columns):
        return jnp.matmul(y.T, columns, preferred_element_type=jnp.float32).T

    jobs = {}
    for width in (27, 36):
        columns = x if width == 27 else np.pad(x, ((0, 0), (0, 0), (0, 1)))
        values = jax.block_until_ready(jax.device_put((dy, columns.reshape(count, width)), device))
        graph = weight_grad.lower(*values)
        (output / f"stem-dw-{width}.mlir").write_text(graph.as_text(), encoding="utf-8")
        compiled = graph.compile()
        actual = np.asarray(compiled(*values).block_until_ready()).reshape(9, width // 9, 16)
        actual_unpadded = actual[:, :3].reshape(27, 16)
        np.testing.assert_allclose(actual_unpadded, expected, atol=1e-4, rtol=1e-4)
        if width == 36:
            assert not np.any(actual[:, 3])
        print("PAD4_ISOLATED_REFERENCE " + json.dumps({"width": width, "max_abs_error":
              float(np.max(np.abs(actual_unpadded - expected))), "shape_mnk": [16, width, count]}), flush=True)
        jobs[width] = (compiled, values)

    for repeat in range(1, 8):
        for width in ((27, 36) if repeat % 2 else (36, 27)):
            compiled, values = jobs[width]
            print(f"PAD4_ISOLATED_BEGIN {width} {repeat}", flush=True)
            begin = time.perf_counter_ns()
            compiled(*values).block_until_ready()
            print(f"PAD4_ISOLATED_END {width} {repeat} {time.perf_counter_ns() - begin}", flush=True)


if __name__ == "__main__":
    main()
