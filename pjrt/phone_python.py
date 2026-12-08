"""Run a Python command with a private Android Mali worker."""

from contextlib import contextmanager
import os
from pathlib import Path
import select
import signal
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
        environment["MALI_WORKER_PID"] = str(worker.pid)
        yield worker, environment
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        worker.stdout.close()


def run_worker(package, command, disconnect=False, async_probe=False, timeout=90):
    with ready_worker(package) as (worker, environment):
        pass_fds = ()
        if disconnect:
            pass_fds = (worker.stdout.fileno(),)
            command = [*command, "--disconnect-client", str(worker.pid), str(pass_fds[0])]
        if async_probe:
            command = [*command, str(worker.pid)]
        subprocess.run(command, check=True, timeout=30 if disconnect else timeout,
                       env=environment, pass_fds=pass_fds)
        expected_exit = -signal.SIGKILL if disconnect else 0
        if worker.wait(timeout=5) != expected_exit:
            raise RuntimeError("Mali worker did not shut down cleanly")


def main():
    package = Path(__file__).resolve().parent
    command = [os.environ["MALI_GLIBC_LOADER"], "--library-path",
               os.environ["MALI_GLIBC_LIBRARIES"],
               str(Path(os.environ["PYTHONHOME"]) / "bin/python3.11"), *sys.argv[1:]]
    with ready_worker(package) as (worker, environment):
        status = subprocess.run(command, env=environment).returncode
        if status == 0 and "MALI_ALLOCATOR_STATS" in environment:
            try:
                status = worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Some scripts do not open a Mali client. The context closes the idle worker.
                pass
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main())
