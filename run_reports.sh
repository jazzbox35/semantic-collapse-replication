#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then python=python3; fi
export MPLBACKEND=Agg
exec "$python" "$root/run_reports.py" "$@"
