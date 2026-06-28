#!/usr/bin/env bash
set -euo pipefail

BASELINE_ROOT=${DYNABERT_BASELINE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
: "${STRUJEPA_ROOT:?Set STRUJEPA_ROOT to the StruJEPA checkout}"
if [[ -z "${RAN_BENCHMARK_ASSET_ROOT:-}" && -n "${AI_RAN_BENCHMARK_ROOT:-}" ]]; then
  export RAN_BENCHMARK_ASSET_ROOT="${AI_RAN_BENCHMARK_ROOT}"
fi
: "${RAN_BENCHMARK_ASSET_ROOT:?Set RAN_BENCHMARK_ASSET_ROOT to the benchmark asset root}"
CONFIG_DIR=${DYNABERT_CONFIG_DIR:-${BASELINE_ROOT}/configs}
RUN_TAG=${DYNABERT_RUN_TAG:-20260524}
LOG_DIR=${DYNABERT_LOG_DIR:-${BASELINE_ROOT}/assets/logs/${RUN_TAG}}
SELECTED_SOURCE=${DYNABERT_SELECTED_SOURCE:-${SELECTED_ABLATION_SOURCE_ROOT:-${RAN_BENCHMARK_ASSET_ROOT}/selected_ablation_clean_plots_20260517}}
PLOT_DIR=${DYNABERT_PLOT_DIR:-${BASELINE_ROOT}/assets/performance/generated/selected_ablation_with_dynabert/${RUN_TAG}}

export PYTHONPATH="${BASELINE_ROOT}/core:${BASELINE_ROOT}/train:${BASELINE_ROOT}/eval:${STRUJEPA_ROOT}:${PYTHONPATH:-}"
export AI_RAN_BENCHMARK_ROOT=${AI_RAN_BENCHMARK_ROOT:-${RAN_BENCHMARK_ASSET_ROOT}}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p "${LOG_DIR}" "${PLOT_DIR}"
cd "${STRUJEPA_ROOT}"

log() {
  echo "$(date -Is) $*" | tee -a "${LOG_DIR}/driver.log"
}

config_output_dir() {
  python - "$1" <<'PY'
import os
import sys
from pathlib import Path
import yaml
payload = yaml.safe_load(os.path.expandvars(Path(sys.argv[1]).read_text()))
print(payload["training"]["output_dir"])
PY
}

run_train() {
  local name="$1"
  local config="$2"
  local out_dir
  out_dir=$(config_output_dir "${config}")
  mkdir -p "${out_dir}"
  if [[ -f "${out_dir}/dynabert_last.pt" && "${DYNABERT_FORCE:-0}" != "1" ]]; then
    log "SKIP train ${name}: ${out_dir}/dynabert_last.pt exists"
    return 0
  fi
  log "START train ${name}"
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -u "${BASELINE_ROOT}/train/train_dynabert.py" \
    --config "${config}" 2>&1 | tee "${LOG_DIR}/${name}_train.log"
  local status=${PIPESTATUS[0]}
  if [[ "${status}" -ne 0 ]]; then
    log "FAILED train ${name} status=${status}"
    exit "${status}"
  fi
  log "DONE train ${name}"
}

run_eval() {
  local name="$1"
  local config="$2"
  local out_dir
  out_dir=$(config_output_dir "${config}")
  local eval_dir="${out_dir}/eval"
  mkdir -p "${eval_dir}"
  log "START eval ${name}"
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -u "${BASELINE_ROOT}/eval/evaluate_dynabert.py" \
    --config "${config}" \
    --checkpoint "${out_dir}/dynabert_last.pt" \
    --selected-source-dir "${SELECTED_SOURCE}" \
    --output-dir "${eval_dir}" 2>&1 | tee "${LOG_DIR}/${name}_eval.log"
  local status=${PIPESTATUS[0]}
  if [[ "${status}" -ne 0 ]]; then
    log "FAILED eval ${name} status=${status}"
    exit "${status}"
  fi
  log "DONE eval ${name}"
}

CONFIGS=(
  "adafortitran:${CONFIG_DIR}/adafortitran_dynabert.yaml"
  "ammse:${CONFIG_DIR}/ammse_dynabert.yaml"
  "itransformer:${CONFIG_DIR}/itransformer_dynabert.yaml"
  "wifo_small:${CONFIG_DIR}/wifo_small_dynabert.yaml"
  "wifo_base:${CONFIG_DIR}/wifo_base_dynabert.yaml"
)

POINT_ARGS=()
for item in "${CONFIGS[@]}"; do
  name="${item%%:*}"
  config="${item#*:}"
  run_train "${name}" "${config}"
  run_eval "${name}" "${config}"
  out_dir=$(config_output_dir "${config}")
  case "${name}" in
    adafortitran) points="${out_dir}/eval/adafortitran_dynabert_points.csv" ;;
    ammse) points="${out_dir}/eval/ammse_dynabert_points.csv" ;;
    itransformer) points="${out_dir}/eval/itransformer_dynabert_points.csv" ;;
    wifo_small) points="${out_dir}/eval/wifo_small_dynabert_points.csv" ;;
    wifo_base) points="${out_dir}/eval/wifo_base_dynabert_points.csv" ;;
    *) log "unknown task name ${name}"; exit 2 ;;
  esac
  POINT_ARGS+=(--dynabert-points "${points}")
done

log "START plot"
python -u "${BASELINE_ROOT}/eval/plot_with_dynabert.py" \
  --selected-source-dir "${SELECTED_SOURCE}" \
  --output-dir "${PLOT_DIR}" \
  "${POINT_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/plot_with_dynabert.log"
status=${PIPESTATUS[0]}
if [[ "${status}" -ne 0 ]]; then
  log "FAILED plot status=${status}"
  exit "${status}"
fi
log "DONE plot ${PLOT_DIR}"
log "ALL DONE"
