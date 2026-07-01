#!/usr/bin/env bash
# Benchmark TRT engines on CIFAR-10 val set.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

[[ -f "${REPO_ROOT}/.orin_env/paths.sh" ]] && source "${REPO_ROOT}/.orin_env/paths.sh"
if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  conda activate orin-tinynas 2>/dev/null || true
fi
cd "${REPO_ROOT}"
PYTHON="${PYTHON:-python3}"

"${PYTHON}" -c "import torch, torchvision" 2>/dev/null || "${PYTHON}" -m pip install -q torch torchvision

"${PYTHON}" benchmark/run_suite.py \
  --artifacts "${REPO_ROOT}/artifacts" \
  --engines "${REPO_ROOT}/engines" \
  --output "${REPO_ROOT}/results/benchmark.json" \
  "$@"

echo "Done. See results/benchmark.json"
