#!/bin/sh
set -eu

bench_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
python=
for candidate in python3.13 python3.12 python3.11 python3.10; do
    if command -v "$candidate" >/dev/null 2>&1; then
        python=$candidate
        break
    fi
done
if [ -z "$python" ]; then
    echo "Install Python 3.10–3.13 first." >&2
    exit 1
fi

venv="$bench_dir/.venv"
if [ ! -x "$venv/bin/python" ]; then
    "$python" -m venv "$venv"
fi
if [ "$(uname -s)" = Linux ]; then
    set -- --extra-index-url "${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
else
    set --
fi
"$venv/bin/python" -m pip install --disable-pip-version-check -r "$bench_dir/requirements.txt" "$@"
echo "Pass --python \"$venv/bin/python\" to modurl-benches."
