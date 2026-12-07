#!/usr/bin/env bash
# Prove a built `infront` wheel installs into a clean Python environment,
# reports the release version, and passes the Python test suite.
#
#   scripts/check_wheel.sh VERSION WHEEL
set -euo pipefail

[[ $# -eq 2 ]] || { echo "usage: $0 VERSION WHEEL" >&2; exit 2; }
version=${1#v}
wheel=$(realpath "$2")
repo=$(realpath "$(dirname "$0")/..")

fail() { echo "wheel: $*" >&2; exit 1; }

venv=$(mktemp -d)
trap 'rm -rf -- "$venv"' EXIT
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet "$wheel"

reported=$("$venv/bin/python" -c 'import infront; print(infront.__version__)')
[[ $reported == "$version" ]] || fail "infront reports $reported, release is $version"

"$venv/bin/python" -m unittest discover -s "$repo/infront-py/tests" -p 'test_*.py' -v

echo "$wheel"
