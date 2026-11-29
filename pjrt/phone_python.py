"""Run a Python command with a private Android Mali worker."""

from contextlib import contextmanager
import os
from pathlib import Path
import select
import subprocess
import sys
import uuid


@contextmanager
def ready_worker(package):
    socket_name = f"mali-pjrt-{uuid.uuid4().hex}"
    environment = {**os.environ, "MALI_PJRT_SOCKET": socket_name}
    worker = subprocess.Popen([str(package / "mali_worker"), socket_name],
                              stdout=subprocess.PIPE, text=True, env=environment)
    try:
        if not select.select([worker.stdout], [], [], 5)[0]:
            raise TimeoutError("Mali worker did not become ready")
        if worker.stdout.readline().strip() != "READY":
            raise RuntimeError("Mali worker stopped before becoming ready")
        yield worker, environment
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        worker.stdout.close()


def main():
    package = Path(__file__).resolve().parent
    command = [os.environ["MALI_GLIBC_LOADER"], "--library-path",
               os.environ["MALI_GLIBC_LIBRARIES"],
               str(Path(os.environ["PYTHONHOME"]) / "bin/python3.11"), *sys.argv[1:]]
    with ready_worker(package) as (_, environment):
        status = subprocess.run(command, env=environment).returncode
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
