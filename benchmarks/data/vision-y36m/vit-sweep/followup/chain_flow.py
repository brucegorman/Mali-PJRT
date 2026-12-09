"""Replace the microbenchmark input with a pre-partitioned Flow graph."""
import os
from pathlib import Path
import subprocess
import sys


def graph(template, n, width):
    # Clone the single compiler-generated dispatch at each dependent call site.
    # Removing the global optimization barriers lets Stream use one submission.
    text = template.replace("256", str(width))
    lines = text.splitlines()
    call = next(i for i, line in enumerate(lines) if " = flow.dispatch " in line)
    barrier = call + 1
    assert " = util.optimization_barrier " in lines[barrier]
    result = [lines[call].replace("%1 = ", f"%{i} = ").replace("(%0)", f"(%{i-1})")
              for i in range(1, n + 1)]
    suffix = "\n".join(lines[barrier+1:]).replace("%3 = hal.tensor.export %2", f"%{n+1} = hal.tensor.export %{n}")
    suffix = suffix.replace("util.return %3 ", f"util.return %{n+1} ")
    return "\n".join([*lines[:call], *result, suffix]) + "\n"


if __name__ == "__main__":
    _, original, *flags = sys.argv
    compiler = os.environ["AUDIT_REAL_COMPILER"]
    path = Path(os.environ["AUDIT_FLOW_FILE"])
    flags = [f for f in flags if not f.startswith("--iree-input-type=")]
    raise SystemExit(subprocess.run([os.environ["MALI_GLIBC_LOADER"], "--library-path", os.environ["MALI_GLIBC_LIBRARIES"],
                                    compiler, str(path), "--compile-from=flow", *flags], check=False).returncode)
