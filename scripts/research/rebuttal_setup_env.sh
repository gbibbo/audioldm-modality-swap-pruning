#!/usr/bin/env bash
# REBUTTAL-7536 job environment: the project's frozen CPython 3.10.20 + poetry.lock (docs/environment_report.md), built on a
# GPUQ machine. Same recipe as the Lightning Studio, no pin relaxed. Used as: gpuq add ... --setup "bash scripts/research/rebuttal_setup_env.sh"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x .venv/bin/python ]; then
  uv python install 3.10.20
  uv venv --seed --python 3.10.20 .venv
fi
.venv/bin/pip -q install "poetry==1.8.3" "setuptools==75.8.0"
POETRY_VIRTUALENVS_CREATE=false VIRTUAL_ENV="$PWD/.venv" .venv/bin/poetry install --no-interaction --no-ansi
bash scripts/research/install_blas_fix.sh
.venv/bin/python - <<'PY'
import torch, transformers, sys
print("env:", sys.version.split()[0], "torch", torch.__version__, "cuda build", torch.version.cuda, "transformers", transformers.__version__,
      "cuda available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.__version__.startswith("1.13.1"), torch.__version__
assert transformers.__version__ == "4.30.2"
PY
