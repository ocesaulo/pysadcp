#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cd "$REPO_ROOT"

echo "Checking editable install resolution"
python -c "import pysadcp; import pathlib; print(pathlib.Path(pysadcp.__file__).resolve())"

echo "Running fast tests"
python -m pytest -m "not integration" -q

echo "Running integration smoke tests"
python -m pytest -m integration -q

echo "Running representative L1 smoke cases"
python scripts/dev/smoke_l1_cases.py
