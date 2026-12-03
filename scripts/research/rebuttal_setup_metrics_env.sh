#!/usr/bin/env bash
# REBUTTAL-7536 scoring environment on a GPUQ machine (Kaggle CPU): the frozen .venv-metrics pin set
# docs/sa3/metrics_requirements.txt (torch 2.2.2+cpu, transformers 4.30.2, librosa 0.11.0, numpy 1.26.4), the environment
# recorded in every committed xsev scorer provenance (e.g. configs/research/xsev_dense_192_control_result.json).
# No pin is relaxed; a resolution failure fails the job. Used as:
#   gpuq add ... --gpu CPU --setup "bash scripts/research/rebuttal_setup_metrics_env.sh"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x .venv-metrics/bin/python ]; then
  uv python install 3.10.20
  uv venv --python 3.10.20 .venv-metrics
fi
uv pip install --python .venv-metrics/bin/python -r docs/sa3/metrics_requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
OPENBLAS_CORETYPE=Haswell .venv-metrics/bin/python - <<'PY'
import sys, numpy, torch, transformers, librosa
v = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
     "librosa": librosa.__version__, "numpy": numpy.__version__, "threads": torch.get_num_threads()}
print("metrics env:", v, flush=True)
assert (v["torch"], v["transformers"], v["librosa"], v["numpy"]) == ("2.2.2+cpu", "4.30.2", "0.11.0", "1.26.4"), v
PY
