#!/system/bin/sh
set -eu

root="$(CDPATH= cd "$(dirname "$0")" && pwd)"
if [ ! -f "$root/site-packages/.installed" ]; then
    printf 'Install this bundle first with: sh "%s/install.sh"\n' "$root" >&2
    exit 1
fi
exec /system/bin/sh "$root/pjrt/run_on_phone.sh" --python "$@"
