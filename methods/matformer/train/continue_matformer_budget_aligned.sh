#!/usr/bin/env bash
set -euo pipefail

ROOT="${MATFORMER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNS_ROOT="${ROOT}/assets/runs/all"
RESULTS_ROOT="${ROOT}/assets/performance/all"
LOG_DIR="${ROOT}/assets/logs"
QUEUE_LOG="${LOG_DIR}/matformer_budget_aligned_continue.log"
PYTHONPATH="${ROOT}/core:${PYTHONPATH:-}"
export PYTHONPATH

mkdir -p "${LOG_DIR}"

ts() {
  date -Is
}

run_train() {
  local name="$1"
  local config="$2"
  local target_epochs="$3"
  local run_dir="$4"
  local train_log="${run_dir}/continue_budget_aligned.log"
  local resume="${run_dir}/matformer_last.pt"

  echo "$(ts) START ${name}_continue target_epochs=${target_epochs} resume=${resume}" | tee -a "${QUEUE_LOG}"
  if [[ ! -f "${resume}" ]]; then
    echo "$(ts) ERROR missing resume checkpoint: ${resume}" | tee -a "${QUEUE_LOG}"
    exit 1
  fi

  python -m matformer_baseline.train \
    --config "${config}" \
    --epochs "${target_epochs}" \
    --resume-checkpoint "${resume}" \
    >> "${train_log}" 2>&1

  echo "$(ts) DONE ${name}_continue" | tee -a "${QUEUE_LOG}"
}

run_eval() {
  local name="$1"
  local config="$2"
  local run_dir="$3"
  local eval_log="${run_dir}/eval_budget_aligned.log"

  echo "$(ts) START ${name}_eval" | tee -a "${QUEUE_LOG}"
  python -m matformer_baseline.evaluate \
    --config "${config}" \
    >> "${eval_log}" 2>&1
  echo "$(ts) DONE ${name}_eval" | tee -a "${QUEUE_LOG}"
}

run_plot() {
  echo "$(ts) START plot_matformer_with_selected" | tee -a "${QUEUE_LOG}"
  mkdir -p "${RESULTS_ROOT}/plots"
  python "${ROOT}/eval/plot_matformer_with_selected.py" \
    > "${RESULTS_ROOT}/plots/plot_budget_aligned.log" 2>&1
  echo "$(ts) DONE plot_matformer_with_selected" | tee -a "${QUEUE_LOG}"

  echo "$(ts) START plot_four_method_baselines" | tee -a "${QUEUE_LOG}"
  : "${STRUJEPA_ROOT:?Set STRUJEPA_ROOT to the StruJEPA checkout}"
  python "${STRUJEPA_ROOT}/scripts/plot_four_method_baselines.py" \
    > "${RESULTS_ROOT}/plots/plot_four_method_budget_aligned.log" 2>&1
  echo "$(ts) DONE plot_four_method_baselines" | tee -a "${QUEUE_LOG}"
}

echo "$(ts) QUEUE MatFormer budget-aligned continuation" | tee -a "${QUEUE_LOG}"

run_train "itransformer" "${ROOT}/configs/itransformer.yaml" 200 "${RUNS_ROOT}/itransformer_matformer"
run_eval "itransformer" "${ROOT}/configs/itransformer.yaml" "${RUNS_ROOT}/itransformer_matformer"

run_train "ammse" "${ROOT}/configs/ammse.yaml" 300 "${RUNS_ROOT}/ammse_matformer"
run_eval "ammse" "${ROOT}/configs/ammse.yaml" "${RUNS_ROOT}/ammse_matformer"

run_train "adafortitran" "${ROOT}/configs/adafortitran.yaml" 200 "${RUNS_ROOT}/adafortitran_matformer"
run_eval "adafortitran" "${ROOT}/configs/adafortitran.yaml" "${RUNS_ROOT}/adafortitran_matformer"

run_train "wifo_small" "${ROOT}/configs/wifo_small.yaml" 10 "${RUNS_ROOT}/wifo_small_matformer"
run_eval "wifo_small" "${ROOT}/configs/wifo_small.yaml" "${RUNS_ROOT}/wifo_small_matformer"

run_train "wifo_base" "${ROOT}/configs/wifo_base.yaml" 10 "${RUNS_ROOT}/wifo_base_matformer"
run_eval "wifo_base" "${ROOT}/configs/wifo_base.yaml" "${RUNS_ROOT}/wifo_base_matformer"

run_plot

echo "$(ts) QUEUE complete" | tee -a "${QUEUE_LOG}"
