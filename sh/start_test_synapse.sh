#!/usr/bin/env bash
# MISSFormer Synapse 后台测试入口；每次只测试调用者明确选择的一个权重。
set -Eeuo pipefail
# 项目根目录由脚本本身的位置计算，不依赖调用命令时所在的目录。进入该目录后，原作者使用的相对 Python 模块和文件列表路径才能稳定解析。上四级路径均以这个根目录为基准，而不是以 sh/ 文件夹为基准。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 前置检查失败时还没有独立运行目录，统一追加到项目级预检日志。
file_preflight_error() {
  mkdir -p "${PROJECT_DIR}/logs"
  printf '[%s] [FILE_LOAD] FAILED preflight path=%q reason=%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "${PROJECT_DIR}/logs/file_load_preflight.log" >&2
}

# 公共数据根目录：test.py 会自行追加 test_vol_h5。
# 数据集根目录默认指向公共 Synapse 文件夹，训练或测试 Python 入口会在其下自动拼接相应子目录。显式设置时应传入 Synapse 根目录而不是 train_npz 或 test_vol_h5，避免重复拼接。不会复制或修改公共数据。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/Synapse}"
# 显式指定完整H5目录，与训练脚本VOLUME_PATH一致；默认仍使用公共Synapse根目录下test_vol_h5。
VOLUME_PATH="${VOLUME_PATH:-${DATA_ROOT}/test_vol_h5}"
# 两个服务器配置独立设置：base 定位 conda.sh，PREFIX 定位完整虚拟环境。
# 允许在脚本顶部修改默认值，或者运行时通过环境变量覆盖；默认对应本模型，不使用 transunet 环境。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/MISSFormer}"
[[ -r "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || { file_preflight_error "${CONDA_BASE}/etc/profile.d/conda.sh" "Conda initialization file unavailable"; exit 1; }
[[ -d "${CONDA_ENV_PREFIX}/conda-meta" ]] || { file_preflight_error "${CONDA_ENV_PREFIX}" "Conda environment unavailable"; exit 1; }
source "${CONDA_BASE}/etc/profile.d/conda.sh" || { file_preflight_error "${CONDA_BASE}/etc/profile.d/conda.sh" "Conda source failed"; exit 1; }
conda activate "${CONDA_ENV_PREFIX}" || { file_preflight_error "${CONDA_ENV_PREFIX}" "Conda activation failed"; exit 1; }
PYTHON_BIN="${CONDA_ENV_PREFIX}/bin/python"
[[ -x "${PYTHON_BIN}" ]] || { echo "[ERROR] Missing environment Python: ${PYTHON_BIN}" >&2; exit 1; }
echo "[INFO] CONDA_BASE=${CONDA_BASE} CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX}"

# 默认测试权重从项目上四级共享 pretrained_pth/MISSFormer 读取；训练完成后显式 CKPT 指定权重更可靠。
# 测试权重为完整分割 state_dict，不是任意编码器权重。默认共享文件名仅是工程约定，需要实际存在；正式实验应显式提供本次训练的 checkpoint 文件，以避免误测其他实验。加载采用 strict=True，不跳过不匹配参数。
CKPT="${CKPT:-${PROJECT_DIR}/../../../../pretrained_pth/MISSFormer/missformer_synapse.pth}"
# 用于选择物理 GPU 编号，默认0。若设置为1，程序只能看到物理第二张卡，而 Python 中的 cuda:0 表示第一张可见卡；本脚本按单卡训练配置使用，不能将多个编号同时传入并误认为已启用多卡。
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
# 控制是否输出原图、真实标签和预测体的 NIfTI 文件。设置0可以减少磁盘开销但不会生成对应体数据，设置1便于后续可视化。此选项不改变模型预测或指标。现有 NIfTI spacing 是作者名义设置，并非经核验的真实医学空间。
SAVE_NIFTI="${SAVE_NIFTI:-1}"

command -v "${PYTHON_BIN}" >/dev/null
command -v nohup >/dev/null
[[ -n "${CKPT}" && -s "${CKPT}" && -f "${CKPT}" ]] || { file_preflight_error "${CKPT}" "Checkpoint missing, empty or not a regular file"; exit 1; }
[[ -d "${VOLUME_PATH}" ]] || { file_preflight_error "${VOLUME_PATH}" "Test volume directory missing"; exit 1; }
[[ -s lists/lists_Synapse/test_vol.txt ]] || { file_preflight_error "${PROJECT_DIR}/lists/lists_Synapse/test_vol.txt" "Test split list missing or empty"; exit 1; }
[[ "${IMG_SIZE}" == 224 && "${SAVE_NIFTI}" =~ ^[01]$ && "${DETERMINISTIC}" =~ ^[01]$ ]] || { echo "[ERROR] Invalid input size or flag" >&2; exit 1; }
[[ "${SEED}" =~ ^[0-9]+$ && "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ && "${MAX_EPOCHS}" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] Invalid numeric setting" >&2; exit 1; }
"${PYTHON_BIN}" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || { echo "[ERROR] CUDA unavailable" >&2; exit 1; }
CKPT="$(realpath "${CKPT}")"
DATA_ROOT="$(realpath -m "${DATA_ROOT}")"
VOLUME_PATH="$(realpath "${VOLUME_PATH}")"
CKPT_DIR="$(dirname "${CKPT}")"
CKPT_NAME="$(basename "${CKPT}")"

# 指定实际权重文件，允许任意名称；独立测试目录位于该权重所在目录。
# 独立测试目录使用服务器本地时间戳 YYYYMMDDHHMMSS，不附加随机数或PID；已存在则拒绝覆盖。

if [[ "${CKPT}" == "$(realpath -m "${PROJECT_DIR}/../../../../pretrained_pth")/"* ]]; then
  DEFAULT_TEST_OUTPUT_ROOT="${PROJECT_DIR}/test_results/MISSFormer"
else
  DEFAULT_TEST_OUTPUT_ROOT="${CKPT_DIR}/test_results"
fi
# 用户显式指定输出位置时优先使用；默认不向共享权重目录写结果。
TEST_OUTPUT_ROOT="${TEST_OUTPUT_ROOT:-${DEFAULT_TEST_OUTPUT_ROOT}}"
mkdir -p "${TEST_OUTPUT_ROOT}"
RUN_ID="test_Synapse_$(date +%Y%m%d%H%M%S)"
RUN_DIR="${TEST_OUTPUT_ROOT}/${RUN_ID}"
mkdir -- "${RUN_DIR}"
# 后台输出日志记录参数、命令、Python 标准输出和错误栈。训练总日志位于项目根目录 logs；测试总日志位于独立测试目录。关闭 Xshell 不影响普通 nohup 任务输出日志，除非服务器本身停止任务。
LOG_FILE="${RUN_DIR}/test.log"
# 保存后台 Python 进程编号的独立文件。它只记录启动时的进程身份，不证明任务仍在运行；停止任务前应核对 ps 输出以及对应命令和运行目录，避免因系统复用 PID 误杀其他科研任务。
PID_FILE="${RUN_DIR}/test.pid"
# Bash 数组用于构造实际执行命令，每个选项和值保持独立元素，避免路径中有空格时发生意外拆分。参数通过数组展开传给 Python，不能在 Shell 里声明后就认为已经生效，仍应检查 Python 解析逻辑与最终日志。
CMD=("${PYTHON_BIN}" -u "${PROJECT_DIR}/test.py" --dataset Synapse --volume_path "${DATA_ROOT}" --test_volume_dir "${VOLUME_PATH}" --checkpoint "${CKPT}" --run_dir "${RUN_DIR}" --num_classes 9 --seed "${SEED}" --img_size "${IMG_SIZE}" --batch_size "${BATCH_SIZE}" --max_epochs "${MAX_EPOCHS}" --base_lr "${BASE_LR}" --deterministic "${DETERMINISTIC}")
if [[ "${SAVE_NIFTI}" == 1 ]]; then CMD+=(--is_savenii); fi
# 只记录与本次实验有关的配置，不转储整个环境（避免泄露无关环境变量）。
export CONDA_BASE CONDA_ENV_PREFIX
export RUN_PURPOSE="${RUN_PURPOSE:-single_run}"
export LAUNCH_LOG_FILE="${LOG_FILE}"
{
  printf 'START_TIME=%s\n' "$(date --iso-8601=seconds)"
  printf 'DATASET=Synapse\nMODEL=MISSFormer\n'
  printf '[FILE_LOAD] SUCCESS conda_source path=%q\n' "${CONDA_BASE}/etc/profile.d/conda.sh"
  printf '[FILE_LOAD] SUCCESS conda_activate path=%q\n' "${CONDA_ENV_PREFIX}"
  for key in RUN_ID RUN_PURPOSE QUEUE_DIR PROJECT_DIR RUN_DIR LOG_FILE PID_FILE CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN CUDA_VISIBLE_DEVICES DATA_ROOT VOLUME_PATH CKPT TEST_OUTPUT_ROOT SEED IMG_SIZE BATCH_SIZE MAX_EPOCHS BASE_LR DETERMINISTIC SAVE_NIFTI; do
    printf '%s=%q\n' "${key}" "${!key-}"
  done
  printf 'COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'
} | tee "${RUN_DIR}/launch_params.txt" "${LOG_FILE}"

# 后台进程使用独立测试目录，避免历史日志与预测结果被覆盖。
nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" RUN_ID="${RUN_ID}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
printf 'PID=%s\n' "${PID}" | tee -a "${RUN_DIR}/launch_params.txt" "${LOG_FILE}"
echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_DIR=${RUN_DIR}"
# 不执行 wait；启动成功不等同于测试通过。
