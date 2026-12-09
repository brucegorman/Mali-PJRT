"""Compile and run the dependent dispatch chain on the phone."""
import argparse
import os
from pathlib import Path
import sys
import time


def chain():
    import jax
    import jax.numpy as jnp
    p = argparse.ArgumentParser()
    p.add_argument("length", type=int)
    p.add_argument("elements", type=int)
    p.add_argument("graph", type=Path)
    p.add_argument("--samples", type=int, default=21)
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    def graph(x):
        for _ in range(args.length):
            x = jax.lax.optimization_barrier(x * x + jnp.float32(0.125))
        return x

    state = jnp.full((args.elements,), 0.25, dtype=jnp.float32)
    jax.block_until_ready(state)
    lowered = jax.jit(graph).lower(state)
    args.graph.write_text(lowered.as_text(), encoding="utf-8")
    if "AUDIT_FLOW_FILE" in os.environ:
        os.environ["AUDIT_REAL_COMPILER"] = os.environ["MALI_IREE_COMPILER"]
        os.environ["MALI_IREE_COMPILER"] = os.environ["AUDIT_COMPILER_SHIM"]
        os.environ["RESNET_COMPILER_PYTHON"] = str(Path(os.environ["PYTHONHOME"]) / "bin/python3.11")
    execute = lowered.compile()
    for _ in range(3):
        state = execute(state).block_until_ready()
    if args.interactive:
        print("CHAIN_READY", flush=True)
    for step in range(1, args.samples + 1):
        if args.interactive and not sys.stdin.readline():
            return
        print(f"RESNET_BEGIN {step}", flush=True)
        start = time.perf_counter_ns()
        state = execute(state).block_until_ready()
        elapsed = time.perf_counter_ns() - start
        print(f"RESNET_END {step} {elapsed}", flush=True)


if __name__ == "__main__":
    if sys.argv.pop(1) != "chain":
        raise ValueError("Expected the chain subcommand")
    chain()
