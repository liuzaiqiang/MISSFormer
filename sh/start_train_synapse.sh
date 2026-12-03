#!/usr/bin/env bash
# MISSFormer Synapse 后台训练入口；不改变原作者的网络及优化策略。
set -Eeuo pipefail

# 运行路径以脚本所在项目为准，不受调用者当前工作目录影响。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 公共数据根目录：项目上四级；train.py 自行追加 train_npz，故这里不能重复追加。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/Synapse}"
# 默认使用已激活的 Python 环境，也可显式指定解释器绝对路径。
PYTHON_BIN="${PYTHON_BIN:-python}"
# 以下保留当前 train.py 的默认配置；当前 Python 入口硬编码 GPU 0。
SEED="${SEED:-1234}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-24}"
MAX_EPOCHS="${MAX_EPOCHS:-400}"
BASE_LR="${BASE_LR:-0.05}"
DETERMINISTIC="${DETERMINISTIC:-1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_out}"

# 在后台启动前检查解释器、训练目录、列表和参数。
command -v "${PYTHON_BIN}" >/dev/null
command -v nohup >/dev/null
[[ -d "${DATA_ROOT}/train_npz" ]] || { echo "[ERROR] Missing: ${DATA_ROOT}/train_npz" >&2; exit 1; }
[[ -s lists/lists_Synapse/train.txt ]] || { echo "[ERROR] Missing train.txt" >&2; exit 1; }
for n in "${BATCH_SIZE}" "${MAX_EPOCHS}"; do [[ "${n}" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] Invalid positive integer: ${n}" >&2; exit 1; }; done
[[ "${IMG_SIZE}" == 224 ]] || { echo "[ERROR] Only 224 is exposed until other sizes are audited" >&2; exit 1; }
[[ "${DETERMINISTIC}" =~ ^[01]$ && "${SEED}" =~ ^[0-9]+$ ]] || { echo "[ERROR] Invalid seed/deterministic" >&2; exit 1; }
[[ "${BASE_LR}" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || { echo "[ERROR] Invalid BASE_LR" >&2; exit 1; }
"${PYTHON_BIN}" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || { echo "[ERROR] CUDA unavailable" >&2; exit 1; }
DATA_ROOT="$(realpath "${DATA_ROOT}")"

# 使用核心超参数拼接目录；每次任务再使用唯一运行目录，避免覆盖历史权重。
RUN_ID="train_Synapse_$(date +%F_%H%M%S)_$$_${RANDOM}"
RUN_PARENT="${OUTPUT_ROOT}/Synapse/MISSFormer/imgSize_${IMG_SIZE}/bs_${BATCH_SIZE}/lr_${BASE_LR}/maxepo_${MAX_EPOCHS}/seed_${SEED}/deterministic_${DETERMINISTIC}"
mkdir -p "${RUN_PARENT}" "${PROJECT_DIR}/logs"
RUN_DIR="$(mktemp -d "${RUN_PARENT}/${RUN_ID}_XXXXXX")"
RUN_DIR="$(realpath "${RUN_DIR}")"
LOG_FILE="${PROJECT_DIR}/logs/train_Synapse_MISSFormer_imgSize_${IMG_SIZE}_bs_${BATCH_SIZE}_lr_${BASE_LR}_maxepo_${MAX_EPOCHS}_seed_${SEED}_$(basename "${RUN_DIR}").log"
PID_FILE="${RUN_DIR}/train.pid"

# 输出命令及配置；原作者的 trainer 仍在 RUN_DIR 写入 log.txt 和 checkpoint。
CMD=("${PYTHON_BIN}" -u train.py --dataset Synapse --root_path "${DATA_ROOT}" --output_dir "${RUN_DIR}" --num_classes 9 --n_gpu 1 --seed "${SEED}" --img_size "${IMG_SIZE}" --batch_size "${BATCH_SIZE}" --max_epochs "${MAX_EPOCHS}" --base_lr "${BASE_LR}" --deterministic "${DETERMINISTIC}")
{ printf 'RUN_DIR=%s\n' "${RUN_DIR}"; printf 'COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'; } | tee "${LOG_FILE}"

# nohup 忽略终端挂断，关闭标准输入，合并标准输出和错误，保存真实 Python 进程 PID。
nohup env CUDA_VISIBLE_DEVICES=0 RUN_ID="${RUN_ID}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_DIR=${RUN_DIR}"
# 不执行 wait；启动成功不等同于训练验收通过。
