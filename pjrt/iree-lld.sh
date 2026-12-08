#!/system/bin/sh
set -eu

# The manylinux IREE wheel's linker needs the bundled glibc interpreter.
exec "$MALI_GLIBC_LOADER" --library-path "$MALI_GLIBC_LIBRARIES" \
    "${MALI_IREE_COMPILER%/*}/iree-lld" "$@"
