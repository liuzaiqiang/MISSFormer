#!/usr/bin/env bash
# MISSFormer Synapse 后台测试入口；每次只测试调用者明确选择的一个权重。
set -Eeuo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 公共数据根目录：test.py 会自行追加 test_vol_h5。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/Synapse}"
# CONDA_BASE 可指定服务器已有 base；默认由 conda info --base 检测。
# CONDA_ENV_NAME 指向独立 MISSFormer 环境，避免误用 EMCAD 的依赖。
CONDA_ENV_NAME="${CONDA_ENV_NAME:-MISSFormer}"
CONDA_BASE="${CONDA_BASE:-}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -z "${CONDA_BASE}" ]]; then CONDA_BASE="$(conda info --base)"; fi
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
# 默认测试权重从项目上四级共享 pretrained_pth/MISSFormer 读取；训练完成后显式 CKPT 指定权重更可靠。
CKPT="${CKPT:-${PROJECT_DIR}/../../../../pretrained_pth/MISSFormer/missformer_synapse.pth}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
# SEED 固定随机初始化和采样过程；不同种子需要独立记录，不能按测试集最优值挑选。
SEED="${SEED:-1234}"
# IMG_SIZE=224 对应桥接层硬编码的 56/28/14/7 尺寸；不能直接设成352。
IMG_SIZE="${IMG_SIZE:-224}"
# BATCH_SIZE 是单卡每次更新的切片数；默认24保留作者设置，显存不足时显式调整并记录。
BATCH_SIZE="${BATCH_SIZE:-24}"
# MAX_EPOCHS 是完整遍历训练集的轮数；原作者默认400，末轮保存 epoch_399.pth。
MAX_EPOCHS="${MAX_EPOCHS:-400}"
# BASE_LR 是请求学习率；原训练入口对部分非24批量按比例缩放，目录记录实际学习率。
BASE_LR="${BASE_LR:-0.05}"
# DETERMINISTIC=1 启用 cuDNN 确定性配置，0允许 benchmark；不保证跨设备位级一致。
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

# 指定实际权重文件，允许任意名称；独立测试目录位于该权重所在目录。
RUN_ID="test_Synapse_$(date +%F_%H%M%S)_$$_${RANDOM}"
TEST_OUTPUT_ROOT="${TEST_OUTPUT_ROOT:-${CKPT_DIR}/test_results}"
# 共享默认权重目录不写入实验结果；输出保存到项目内，保护公共权重。
if [[ "${CKPT}" == "$(realpath -m "${PROJECT_DIR}/../../../../pretrained_pth")/"* ]]; then
  TEST_OUTPUT_ROOT="${PROJECT_DIR}/test_results/MISSFormer"
fi
mkdir -p "${TEST_OUTPUT_ROOT}"
RUN_DIR="$(mktemp -d "${TEST_OUTPUT_ROOT}/${RUN_ID}_XXXXXX")"
LOG_FILE="${RUN_DIR}/test.log"
PID_FILE="${RUN_DIR}/test.pid"
CMD=("${PYTHON_BIN}" -u "${PROJECT_DIR}/test.py" --dataset Synapse --volume_path "${DATA_ROOT}" --checkpoint "${CKPT}" --run_dir "${RUN_DIR}" --num_classes 9 --seed "${SEED}" --img_size "${IMG_SIZE}" --batch_size "${BATCH_SIZE}" --max_epochs "${MAX_EPOCHS}" --base_lr "${BASE_LR}" --deterministic "${DETERMINISTIC}")
if [[ "${SAVE_NIFTI}" == 1 ]]; then CMD+=(--is_savenii); fi
{ printf 'CKPT=%s\nRUN_DIR=%s\n' "${CKPT}" "${RUN_DIR}"; printf 'COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'; } | tee "${LOG_FILE}"

# 后台进程使用独立测试目录，避免历史日志与预测结果被覆盖。
nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" RUN_ID="${RUN_ID}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_DIR=${RUN_DIR}"
# 不执行 wait；启动成功不等同于测试通过。
