#!/usr/bin/env bash

set -euo pipefail

ENV_NAME="${1:-pysadcp-dev}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="$REPO_ROOT/environment.dev.yml"
CODAS_DIR="$REPO_ROOT/adcpcode/programs/codas3"
PYCURRENTS_DIR="$REPO_ROOT/adcpcode/programs/pycurrents"

if [ ! -d "$CODAS_DIR" ]; then
    echo "Error: CODAS3 sources not found at: $CODAS_DIR" >&2
    echo "Please ensure vendored CODAS3 sources are available (e.g., via git submodules or a full repository checkout) before running this script." >&2
    exit 1
fi

if [ ! -d "$PYCURRENTS_DIR" ]; then
    echo "Error: pycurrents sources not found at: $PYCURRENTS_DIR" >&2
    echo "Please ensure vendored pycurrents sources are available (e.g., via git submodules or a full repository checkout) before running this script." >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found on PATH"
    exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Updating existing conda environment: $ENV_NAME"
    conda env update -n "$ENV_NAME" -f "$ENV_FILE"
else
    echo "Creating conda environment: $ENV_NAME"
    conda env create -f "$ENV_FILE" -n "$ENV_NAME"
fi

echo "Building CODAS3 into environment: $ENV_NAME"
pushd "$CODAS_DIR" >/dev/null
conda run -n "$ENV_NAME" ./waf configure --python_env
conda run -n "$ENV_NAME" ./waf build
conda run -n "$ENV_NAME" ./waf install
popd >/dev/null

echo "Installing vendored pycurrents in editable mode"
conda run -n "$ENV_NAME" python -m pip install -e "$PYCURRENTS_DIR"

echo "Installing pysadcp in editable mode"
conda run -n "$ENV_NAME" python -m pip install -e "$REPO_ROOT"

echo
echo "Environment is ready. Activate it with:"
echo "  conda activate $ENV_NAME"
