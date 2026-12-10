"""Calibrate Mali-G57 GPU_ACTIVE counter rate on a continuous fori_loop GEMM workload."""

import argparse
import json
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np


def wait_line(proc, prefix):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Sampler exited unexpectedly while waiting for {prefix}")
        line = line.strip()
        if line.startswith(prefix):
            return line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampler", required=True)
    parser.add_argument("--counters-out", required=True)
    parser.add_argument("--iters", type=int, default=160)
    parser.add_argument("--interval-ms", type=int, default=100)
    args = parser.parse_args()

    jax.config.update("jax_platforms", "mali")
    dev, = jax.devices("mali")
    rng = np.random.default_rng(42)
    a = jax.device_put(rng.standard_normal((2048, 1024)).astype(np.float32).astype(np.float16), dev)
    b = jax.device_put(rng.standard_normal((1024, 1024)).astype(np.float32).astype(np.float16), dev)
    jax.block_until_ready((a, b))

    def run_loop(x, y):
        def body(_, acc):
            return acc + jnp.matmul(x, y, preferred_element_type=jnp.float32)[:1, :1]
        return jax.lax.fori_loop(0, args.iters, body, jnp.zeros((1, 1), dtype=jnp.float32))

    fn = jax.jit(run_loop).lower(a, b).compile()
    fn(a, b).block_until_ready()

    sampler = subprocess.Popen(
        [args.sampler, "--interval-ms", str(args.interval_ms), "--ack", "--out", args.counters_out],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        wait_line(sampler, "READY")
        sampler.stdin.write("MARK calib_start\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK calib_start")

        t0_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        t0 = time.perf_counter()
        out = fn(a, b).block_until_ready()
        wall_s = time.perf_counter() - t0
        t1_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)

        sampler.stdin.write("MARK calib_end\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK calib_end")
        sampler.stdin.write("QUIT\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK quit")
        rc = sampler.wait(timeout=10)
        if rc != 0:
            raise RuntimeError(f"Sampler exited with code {rc}")
    finally:
        if sampler.poll() is None:
            sampler.kill()

    flops = 2 * 2048 * 1024 * 1024 * args.iters
    result = {
        "device": dev.device_kind,
        "m": 2048,
        "n": 1024,
        "k": 1024,
        "iters": args.iters,
        "wall_s": wall_s,
        "boot_start_s": t0_ns * 1e-9,
        "boot_end_s": t1_ns * 1e-9,
        "effective_gflops": flops / wall_s / 1e9,
        "checksum": float(np.asarray(out)[0, 0]),
    }
    print("CALIB_RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
