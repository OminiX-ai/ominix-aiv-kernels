#!/usr/bin/env bash
# Run from a sourced CANN environment. Requires aarch64, g++, cc and Python 3.
# All host test binaries live in an isolated temporary directory.
set -euo pipefail
if (( $# < 1 || $# > 4 )); then
    echo "usage: $0 BASELINE_DIR [DEVICE [TRIALS [GROUP]]]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")/.." && pwd)
base=$(cd "$1" && pwd)
device=${2:-0}
trials=${3:-11}
group=${4:-all}
cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}
if [[ ! -f "$cann/include/acl/acl.h" ]]; then
    echo "Source CANN set_env.sh before running this test." >&2
    exit 2
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ominix-compare.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

build_runtime() {
    local dir=$1 label=$2
    python3 - "$dir" "$label" <<'PY'
import hashlib, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
header = (root / "include/ominix_aiv_elf.h").read_text()
c = bytes.fromhex("".join(re.findall(r"0x([a-fA-F0-9]{2})", header)))
rust = (root / "prebuilt/dav-c220-vec/ominix_aiv_kernels.elf").read_bytes()
if c != rust or not rust.startswith(b"\x7fELF"):
    sys.exit(f"ELF mismatch in {root}")
print(f"{sys.argv[2]}  {hashlib.sha256(rust).hexdigest()}", file=sys.stderr)
PY
    "${CC:-cc}" -std=c11 -O3 -fPIC -shared -I"$dir/include" \
        "$dir/c/ominix_aiv_runtime.c" -ldl -lpthread -o "$tmp/$label.so"
}
build_runtime "$base" baseline
build_runtime "$here" candidate
"${CXX:-g++}" -O2 -std=c++17 -I"$here/include" "$here/tests/test_aiv_c.cpp" \
    "$tmp/candidate.so" -ldl -lpthread -o "$tmp/suite"
"$tmp/suite" "$device" >"$tmp/suite.log" 2>&1 || { cat "$tmp/suite.log" >&2; exit 1; }
grep '28 PASSED, 0 FAILED' "$tmp/suite.log" >&2 || { cat "$tmp/suite.log" >&2; exit 1; }
"${CXX:-g++}" -O2 -std=c++17 -Wall -Wextra -I"$here/include" -I"$cann/include" \
    "$here/tests/compare_aiv.cpp" -L"$cann/lib64" -lascendcl -ldl -o "$tmp/compare"
"$tmp/compare" "$device" "$tmp/baseline.so" "$tmp/candidate.so" "$trials" "$group"
