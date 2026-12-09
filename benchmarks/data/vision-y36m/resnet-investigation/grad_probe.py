from pathlib import Path
from statistics import median
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from vision_models import conv

jax.config.update("jax_platforms", "mali,cpu")
jax.config.update("jax_enable_compilation_cache", False)
mali, = jax.devices("mali")
cpu, = jax.devices("cpu")
output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=True)
compiler = os.environ["MALI_IREE_COMPILER"]
os.environ["RESNET_REAL_IREE_COMPILER"] = compiler
os.environ["RESNET_COMPILER_PYTHON"] = str(Path(os.environ["PYTHONHOME"]) / "bin/python3.11")

def design(batch, kind, split):
    stride, output_channels = (2, 32) if kind == "dX" else (1, 16)
    shape = ((batch,32,32,16), (3,3,16,output_channels),
             (batch,32//stride,32//stride,output_channels))

    def f(x, w, dy):
        if kind == "dX":
            return jax.vjp(lambda x: conv(x, w, jnp.float32, stride=stride, split_standard=split), x)[1](dy)[0]
        return jax.vjp(lambda w: conv(x, w, jnp.float32, stride=stride, split_standard=split), w)[1](dy)[0]

    return f, shape

rows = []
for batch in (2, 16):
    for kind in ("dX", "dW"):
        native, shapes = design(batch, kind, False)
        split, _ = design(batch, kind, True)
        rng = np.random.default_rng(50 + batch)
        params = tuple(rng.standard_normal(dims, dtype=np.float32) * np.float32(0.15) for dims in shapes)
        expected = jax.device_get(jax.jit(native)(*jax.device_put(params, cpu)))
        operands = jax.block_until_ready(jax.device_put(params, mali))
        funcs = {}
        metrics = {}
        for name, f in (("split", split), ("native", native)):
            lowered = jax.jit(f).lower(*operands)
            path = output / f"{kind}-b{batch}-{name}.mlir"
            path.write_text(lowered.as_text())
            os.environ["RESNET_COMPILE_TEXT"] = str(path)
            os.environ["MALI_IREE_COMPILER"] = os.environ["RESNET_COMPILER_SHIM"] if name == "native" else compiler
            funcs[name] = lowered.compile()
            out = jax.device_get(funcs[name](*operands))
            np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
            metrics[name] = {"wall_ms": [], "max_abs_error": float(np.max(np.abs(out - expected)))}
        for name in ("split", "native", "native", "split"):
            start = time.perf_counter()
            for _ in range(6):
                funcs[name](*operands).block_until_ready()
            metrics[name]["wall_ms"].append((time.perf_counter() - start)*1000/6)
        row = {"batch": batch, "gradient": kind, "shapes": shapes, "cases": metrics,
               "split_over_native": median(metrics["split"]["wall_ms"]) / median(metrics["native"]["wall_ms"])}
        print(json.dumps(row), flush=True)
        rows.append(row)
        (output / "grad-probes.json").write_text(json.dumps(rows, indent=2) + "\n")
