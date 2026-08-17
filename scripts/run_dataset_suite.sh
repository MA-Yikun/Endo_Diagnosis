#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/VisCom-HDD-1/HuaWei_Endo_Project/classification_project"
LOG_ROOT="${PROJECT_ROOT}/automation_logs"

mkdir -p "${LOG_ROOT}"
cd "${PROJECT_ROOT}"

MODELS=("resnet50" "dinov2" "gastronet")
MODES=("frozen" "unfrozen")

dataset_gpu_pairs=(
  "galar_anatomy:0"
  "galar_disease:1"
  "anomalies_combined:2"
)

model_output_dir() {
  case "$1" in
    resnet50) echo "resnet50" ;;
    dinov2) echo "dinov2_vitb14" ;;
    gastronet) echo "gastronet_vits" ;;
    *)
      echo "Unsupported model alias: $1" >&2
      return 1
      ;;
  esac
}

run_single_experiment() {
  local dataset="$1"
  local gpu_id="$2"
  local model_alias="$3"
  local mode="$4"

  local cfg="configs/${dataset}_${model_alias}_${mode}.yaml"
  local model_dir
  model_dir="$(model_output_dir "${model_alias}")"
  local ckpt="outputs/${dataset}/${model_dir}/${mode}/best.pth"

  echo "[Start] dataset=${dataset} gpu=${gpu_id} model=${model_alias} mode=${mode}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python train.py --config "${cfg}"

  if [[ ! -f "${ckpt}" ]]; then
    echo "[Error] Missing checkpoint after training: ${ckpt}" >&2
    return 1
  fi

  echo "[Eval] dataset=${dataset} gpu=${gpu_id} model=${model_alias} mode=${mode}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python eval.py --checkpoint "${ckpt}" --split test
  echo "[Done] dataset=${dataset} gpu=${gpu_id} model=${model_alias} mode=${mode}"
}

run_dataset_pipeline() {
  local dataset="$1"
  local gpu_id="$2"

  for model_alias in "${MODELS[@]}"; do
    for mode in "${MODES[@]}"; do
      run_single_experiment "${dataset}" "${gpu_id}" "${model_alias}" "${mode}"
    done
  done
}

pids=()

for pair in "${dataset_gpu_pairs[@]}"; do
  dataset="${pair%%:*}"
  gpu_id="${pair##*:}"
  log_file="${LOG_ROOT}/${dataset}.log"

  (
    echo "[Worker] dataset=${dataset} gpu=${gpu_id}"
    run_dataset_pipeline "${dataset}" "${gpu_id}"
  ) > "${log_file}" 2>&1 &

  pids+=("$!")
  echo "[Launched] dataset=${dataset} gpu=${gpu_id} pid=$! log=${log_file}"
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ "${status}" -ne 0 ]]; then
  echo "[Finished] one or more dataset workers failed" >&2
  exit "${status}"
fi

echo "[Finished] all dataset workers completed successfully"
