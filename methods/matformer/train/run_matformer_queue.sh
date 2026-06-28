#!/usr/bin/env bash
set -euo pipefail

ROOT="${MATFORMER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNS_ROOT="${ROOT}/assets/runs/all"
RESULTS_ROOT="${ROOT}/assets/performance/all"
LOG_ROOT="${ROOT}/assets/logs"
export PYTHONPATH="${ROOT}/core:${PYTHONPATH:-}"

QUEUE_LOG="${LOG_ROOT}/matformer_queue.log"
mkdir -p "${LOG_ROOT}" "${RESULTS_ROOT}/plots"

log() {
  echo "$(date -Is) $*" | tee -a "${QUEUE_LOG}"
}

yaml_value() {
  local config_path="$1"
  local dotted_key="$2"
  python - "${config_path}" "${dotted_key}" <<'PY'
from pathlib import Path
import sys
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
value = config
for part in sys.argv[2].split("."):
    value = value[part]
print(value)
PY
}

training_complete() {
  local config_path="$1"
  local train_dir="$2"
  python - "${config_path}" "${train_dir}" <<'PY'
from pathlib import Path
import json
import sys
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
train_dir = Path(sys.argv[2])
history_path = train_dir / "train_history.json"
if not (train_dir / "matformer_last.pt").exists() or not history_path.exists():
    raise SystemExit(1)
text = history_path.read_text().strip()
try:
    payload = json.loads(text)
except json.JSONDecodeError:
    payload = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload.append(json.loads(line))
        except json.JSONDecodeError:
            pass
history = payload.get("history", payload) if isinstance(payload, dict) else payload
target = int(config["training"]["epochs"])
completed = 0
for row in history if isinstance(history, list) else []:
    if isinstance(row, str):
        try:
            row = json.loads(row)
        except json.JSONDecodeError:
            continue
    if not isinstance(row, dict):
        continue
    completed = max(completed, int(row.get("epoch", 0)))
raise SystemExit(0 if completed >= target else 1)
PY
}

run_one() {
  local name="$1"
  local config_path="$2"
  local train_dir
  local eval_dir

  train_dir="$(yaml_value "${config_path}" "training.output_dir")"
  eval_dir="$(yaml_value "${config_path}" "evaluation.output_dir")"
  mkdir -p "${train_dir}" "${eval_dir}"

  log "START ${name}_train config=${config_path}"
  if [[ "${MATFORMER_FORCE_TRAIN:-0}" != "1" ]] && training_complete "${config_path}" "${train_dir}"; then
    log "SKIP ${name}_train completed checkpoint exists"
  else
    python -u -m matformer_baseline.train \
      --config "${config_path}" \
      --device cuda \
      2>&1 | tee "${train_dir}/train.log"
  fi
  log "DONE ${name}_train"

  log "START ${name}_eval"
  python -u -m matformer_baseline.evaluate \
    --config "${config_path}" \
    --device cuda \
    2>&1 | tee "${train_dir}/eval.log"
  log "DONE ${name}_eval"
}

log "QUEUE MatFormer baseline"
run_one "itransformer" "${ROOT}/configs/itransformer.yaml"
run_one "ammse" "${ROOT}/configs/ammse.yaml"
run_one "adafortitran" "${ROOT}/configs/adafortitran.yaml"
run_one "wifo_small" "${ROOT}/configs/wifo_small.yaml"
run_one "wifo_base" "${ROOT}/configs/wifo_base.yaml"

log "START plot_matformer_with_selected"
python -u "${ROOT}/eval/plot_matformer_with_selected.py" 2>&1 | tee "${RESULTS_ROOT}/plots/plot.log"
log "DONE plot_matformer_with_selected"
log "QUEUE complete"
