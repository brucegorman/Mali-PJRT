"""Package a built PJRT backend and its offline dependencies for Android arm64."""

import argparse
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
BUNDLE = "jax-mali-android-arm64"
ASSETS = (
    "ubuntu-base.tar.gz",
    "python.tar.gz",
    "iree_base_compiler-3.11.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
    "jax-0.6.1-py3-none-any.whl",
    "jaxlib-0.6.1-cp311-cp311-manylinux2014_aarch64.whl",
    "ml_dtypes-0.5.1-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    "mpmath-1.3.0-py3-none-any.whl",
    "numpy-2.2.6-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    "opt_einsum-3.4.0-py3-none-any.whl",
    "scipy-1.15.3-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    "sympy-1.14.0-py3-none-any.whl",
)
PACKAGE_FILES = (
    "mali_worker", "abi_smoke", "run_on_phone.sh", "iree-lld.sh", "phone_python.py", "smoke.py",
    "training_fixture.py", "jax_plugins/mali/__init__.py", "jax_plugins/mali/libpjrt_mali.so",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "build/phone-assets")
    parser.add_argument("--package", type=Path, default=ROOT / "build/pjrt")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / f"{BUNDLE}.tar")
    args = parser.parse_args()

    files = {
        "install.sh": SOURCE / "install_phone.sh",
        "mali-python": SOURCE / "mali-python.sh",
        **{f"assets/{name}": args.assets / name for name in ASSETS},
        **{f"pjrt/{name}": args.package / name for name in PACKAGE_FILES},
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        parser.error("Build the PJRT backend and prepare the phone assets first. Missing files:\n"
                     + "\n".join(missing))

    output = args.output.resolve()
    if output in {path.resolve() for path in files.values()}:
        parser.error("The output archive must differ from all input files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tar", delete=False) as temporary:
        archive_path = Path(temporary.name)
    try:
        with tarfile.open(archive_path, "w") as archive:
            for name, path in files.items():
                archive.add(path, arcname=f"{BUNDLE}/{name}", recursive=False)
        archive_path.replace(output)
    finally:
        archive_path.unlink(missing_ok=True)
    print(f"{output} ({output.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
