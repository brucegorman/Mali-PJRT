#!/system/bin/sh
set -eu

package="$(CDPATH= cd "$(dirname "$0")" && pwd)"
workspace="$(dirname "$package")"
glibc="$workspace/glibc/usr/lib/aarch64-linux-gnu"
python_home="$workspace/python"
export PYTHONHOME="$python_home"
export PYTHONPATH="$package:$workspace/site-packages"
export TMPDIR="$workspace/tmp"
export JAX_PLATFORMS=mali
export MALI_GLIBC_LOADER="$glibc/ld-linux-aarch64.so.1"
export MALI_GLIBC_LIBRARIES="$glibc:$python_home/lib"
export MALI_IREE_COMPILER="$workspace/site-packages/iree/compiler/_mlir_libs/iree-compile"
export IREE_LLVM_EMBEDDED_LINKER_PATH="${IREE_LLVM_EMBEDDED_LINKER_PATH:-$package/iree-lld.sh}"

if [ "${1:-}" = --python ]; then
    shift
    set -- "$package/phone_python.py" "$@"
elif [ "${1:-}" = --script ]; then
    shift
else
    cd "$package"
    set -- "$package/smoke.py" "$@"
fi
chmod 700 "$package/mali_worker" "$package/iree-lld.sh"
exec "$glibc/ld-linux-aarch64.so.1" --library-path "$glibc:$python_home/lib" \
    "$python_home/bin/python3.11" "$@"
