#!/usr/bin/env bash
# MISSFormer Synapse 后台测试入口；每次只测试调用者明确选择的一个权重。
set -Eeuo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 公共数据根目录：test.py 会自行追加 test_vol_h5。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/Synapse}"
PYTHON_BIN="${PYTHON_BIN:-python}"
# 必须显式指定权重，例如 CKPT=/path/epoch_399.pth bash sh/start_test_synapse.sh。
CKPT="${CKPT:-}"
SEED="${SEED:-1234}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-24}"
MAX_EPOCHS="${MAX_EPOCHS:-400}"
BASE_LR="${BASE_LR:-0.05}"
DETERMINISTIC="${DETERMINISTIC:-1}"
# 1 保存 NIfTI，0 仅计算原作者指标；原作者测试程序未实现 PNG 导出。
SAVE_NIFTI="${SAVE_NIFTI:-1}"

command -v "${PYTHON_BIN}" >/dev/null
command -v nohup >/dev/null
[[ -n "${CKPT}" && -s "${CKPT}" && -f "${CKPT}" ]] || { echo "[ERROR] Set CKPT to an existing weight file" >&2; exit 1; }
[[ -d "${DATA_ROOT}/test_vol_h5" ]] || { echo "[ERROR] Missing: ${DATA_ROOT}/test_vol_h5" >&2; exit 1; }
[[ -s lists/lists_Synapse/test_vol.txt ]] || { echo "[ERROR] Missing test_vol.txt" >&2; exit 1; }
[[ "${IMG_SIZE}" == 224 && "${SAVE_NIFTI}" =~ ^[01]$ && "${DETERMINISTIC}" =~ ^[01]$ ]] || { echo "[ERROR] Invalid input size or flag" >&2; exit 1; }
[[ "${SEED}" =~ ^[0-9]+$ && "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ && "${MAX_EPOCHS}" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] Invalid numeric setting" >&2; exit 1; }
"${PYTHON_BIN}" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || { echo "[ERROR] CUDA unavailable" >&2; exit 1; }
CKPT="$(realpath "${CKPT}")"
DATA_ROOT="$(realpath "${DATA_ROOT}")"
CKPT_DIR="$(dirname "${CKPT}")"
CKPT_NAME="$(basename "${CKPT}")"

# 原版 test.py 仅识别 best_model.pth 或 epoch_(max_epochs-1).pth。
# 保留真实权重名称，不将末轮权重伪装成 best_model；自动推导 epoch 文件的参数。
if [[ "${CKPT_NAME}" =~ ^epoch_([0-9]+)\.pth$ ]]; then
  MAX_EPOCHS="$((10#${BASH_REMATCH[1]} + 1))"
elif [[ "${CKPT_NAME}" != best_model.pth ]]; then
  echo "[ERROR] Original test.py supports best_model.pth or epoch_N.pth only" >&2; exit 1
fi

# 为每次测试创建独立目录；仅链接权重与原始列表，不复制权重或更改训练产物。
# 在测试目录运行原入口，以隔离原代码硬编码的 ./test_log 与 predictions。
RUN_ID="test_Synapse_$(date +%F_%H%M%S)_$$_${RANDOM}"
mkdir -p "${CKPT_DIR}/test_results"
RUN_DIR="$(mktemp -d "${CKPT_DIR}/test_results/${RUN_ID}_XXXXXX")"
ln -s "${CKPT}" "${RUN_DIR}/${CKPT_NAME}"
ln -s "${PROJECT_DIR}/lists" "${RUN_DIR}/lists"
LOG_FILE="${RUN_DIR}/test.log"
PID_FILE="${RUN_DIR}/test.pid"
CMD=("${PYTHON_BIN}" -u "${PROJECT_DIR}/test.py" --dataset Synapse --volume_path "${DATA_ROOT}" --output_dir "${RUN_DIR}" --num_classes 9 --seed "${SEED}" --img_size "${IMG_SIZE}" --batch_size "${BATCH_SIZE}" --max_epochs "${MAX_EPOCHS}" --base_lr "${BASE_LR}" --deterministic "${DETERMINISTIC}")
if [[ "${SAVE_NIFTI}" == 1 ]]; then CMD+=(--is_savenii); fi
{ printf 'CKPT=%s\nRUN_DIR=%s\n' "${CKPT}" "${RUN_DIR}"; printf 'COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'; } | tee "${LOG_FILE}"

# 后台进程使用独立测试目录，避免历史日志与预测结果被覆盖。
cd "${RUN_DIR}"
nohup env CUDA_VISIBLE_DEVICES=0 RUN_ID="${RUN_ID}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_DIR=${RUN_DIR}"
# 不执行 wait；启动成功不等同于测试通过。
