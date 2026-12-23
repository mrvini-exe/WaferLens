#!/usr/bin/env bash
# Create .venv-quark with CPU-only wheels. Needs the main .venv, whose pip does
# the installing, so the system package python3-venv is not required.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv --without-pip .venv-quark
pip_install=(.venv/bin/python -m pip --python .venv-quark/bin/python install --resume-retries 20)
# torch first and on its own: the CPU index is slow for packages it lacks.
"${pip_install[@]}" --index-url https://download.pytorch.org/whl/cpu torch
"${pip_install[@]}" -r python/requirements-quark.txt
.venv-quark/bin/python -c "import quark, onnx; print('quark', quark.__version__, 'onnx', onnx.__version__)"
