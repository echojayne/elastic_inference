#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${OFA_BASE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
STAMP="${OFA_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${BASE_DIR}/assets/logs/${STAMP}"
mkdir -p "${LOG_DIR}"

if [[ -z "${RAN_BENCHMARK_ASSET_ROOT:-}" && -n "${AI_RAN_BENCHMARK_ROOT:-}" ]]; then
  export RAN_BENCHMARK_ASSET_ROOT="${AI_RAN_BENCHMARK_ROOT}"
fi
: "${RAN_BENCHMARK_ASSET_ROOT:?Set RAN_BENCHMARK_ASSET_ROOT to the benchmark asset root}"
: "${STRUJEPA_ROOT:?Set STRUJEPA_ROOT to the StruJEPA checkout}"
export AI_RAN_BENCHMARK_ROOT="${AI_RAN_BENCHMARK_ROOT:-${RAN_BENCHMARK_ASSET_ROOT}}"
export PYTHONPATH="${BASE_DIR}/core:${BASE_DIR}/train:${BASE_DIR}/eval:${STRUJEPA_ROOT}:${PYTHONPATH:-}"

CONFIGS=(
  "${BASE_DIR}/configs/adafortitran_ofa.yaml"
  "${BASE_DIR}/configs/ammse_ofa.yaml"
  "${BASE_DIR}/configs/itransformer_ofa.yaml"
  "${BASE_DIR}/configs/wifo_small_ofa.yaml"
  "${BASE_DIR}/configs/wifo_base_ofa.yaml"
)

for config in "${CONFIGS[@]}"; do
  name="$(basename "${config}" .yaml)"
  echo "=== train ${name} ===" | tee -a "${LOG_DIR}/driver.log"
  python "${BASE_DIR}/train/train_ofa.py" --config "${config}" 2>&1 | tee "${LOG_DIR}/${name}_train.log"
  echo "=== eval ${name} ===" | tee -a "${LOG_DIR}/driver.log"
  python "${BASE_DIR}/eval/evaluate_ofa.py" --config "${config}" --checkpoint-kind last 2>&1 | tee "${LOG_DIR}/${name}_eval.log"
done

echo "=== plot OFA with selected ablation ===" | tee -a "${LOG_DIR}/driver.log"
python "${BASE_DIR}/eval/plot_with_ofa.py" \
  --ofa-points "${BASE_DIR}/assets/performance/all/adafortitran/adafortitran_ofa_points.csv" \
  --ofa-points "${BASE_DIR}/assets/performance/all/ammse/ammse_ofa_points.csv" \
  --ofa-points "${BASE_DIR}/assets/performance/all/itransformer/itransformer_ofa_points.csv" \
  --ofa-points "${BASE_DIR}/assets/performance/all/wifo_small/wifo_small_ofa_points.csv" \
  --ofa-points "${BASE_DIR}/assets/performance/all/wifo_base/wifo_base_ofa_points.csv" \
  2>&1 | tee "${LOG_DIR}/plot_with_ofa.log"

echo "finished ${STAMP}" | tee -a "${LOG_DIR}/driver.log"
