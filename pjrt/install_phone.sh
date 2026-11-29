#!/system/bin/sh
set -eu

cd "$(dirname "$0")"
root="$PWD"
if [ "$(uname -m)" != aarch64 ] || [ "$(getprop ro.build.version.sdk)" -lt 29 ]; then
    printf 'This bundle requires arm64 Android API 29 or newer.\n' >&2
    exit 1
fi

if [ ! -f site-packages/.installed ]; then
    if ! mkdir .install-lock; then
        printf 'The install directory is locked: %s/.install-lock\n' "$root" >&2
        exit 1
    fi
    trap 'rmdir .install-lock' EXIT
    trap 'exit 1' HUP INT TERM
    mkdir -p glibc tmp
    tar -xzf assets/ubuntu-base.tar.gz -C glibc usr/lib/aarch64-linux-gnu
    tar -xzf assets/python.tar.gz
    glibc="$root/glibc/usr/lib/aarch64-linux-gnu"
    python_home="$root/python"
    PYTHONHOME="$python_home" TMPDIR="$root/tmp" \
        "$glibc/ld-linux-aarch64.so.1" --library-path "$glibc:$python_home/lib" \
        "$python_home/bin/python3.11" -m pip --isolated --disable-pip-version-check install \
        --no-index --no-cache-dir --no-compile --no-deps --upgrade \
        --target "$root/site-packages" "$root"/assets/*.whl
    touch site-packages/.installed
fi

chmod 700 mali-python
/system/bin/sh pjrt/run_on_phone.sh
printf 'Run your script with: %s/mali-python model.py\n' "$root"
