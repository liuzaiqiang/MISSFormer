#!/usr/bin/env bash
# MISSFormer Synapse 后台训练入口；不改变原作者的网络及优化策略。
set -Eeuo pipefail

# 运行路径以脚本所在项目为准，不受调用者当前工作目录影响。
# 项目根目录由脚本本身的位置计算，不依赖调用命令时所在的目录。进入该目录后，原作者使用的相对 Python 模块和文件列表路径才能稳定解析。上四级路径均以这个根目录为基准，而不是以 sh/ 文件夹为基准。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

# 前置检查失败时还没有独立运行目录，统一追加到项目级预检日志。
file_preflight_error() {
  mkdir -p "${PROJECT_DIR}/logs"
  printf '[%s] [FILE_LOAD] FAILED preflight path=%q reason=%s\n' "$(date --iso-8601=seconds)" "$1" "$2" | tee -a "${PROJECT_DIR}/logs/file_load_preflight.log" >&2
}

# 公共数据根目录：项目上四级；train.py 自行追加 train_npz，故这里不能重复追加。
# 数据集根目录默认指向公共 Synapse 文件夹，训练或测试 Python 入口会在其下自动拼接相应子目录。显式设置时应传入 Synapse 根目录而不是 train_npz 或 test_vol_h5，避免重复拼接。不会复制或修改公共数据。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/Synapse}"
# 默认使用已激活的 Python 环境，也可显式指定解释器绝对路径。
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

# 以下保留当前 train.py 的默认配置；当前 Python 入口硬编码 GPU 0。
# SEED 固定随机初始化和采样过程；不同种子需要独立记录，不能按测试集最优值挑选。
SEED="${SEED:-1234}"
# TopN 开关：1=每轮Dice筛选+候选完整测试；0=每轮Dice筛选并只保存best.pth。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
# 榜单最大容量。满榜后必须严格超过最低Dice；被淘汰的权重删除，但历史指标保留。
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
# 入榜门槛为百分数（84.10表示84.10%）；默认0不把EMCAD的门槛强加给MISSFormer。
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0}"
# 1额外保留固定末轮权重用于原作者协议；0严格仅保留榜单或best.pth。
SYNAPSE_SAVE_FINAL="${SYNAPSE_SAVE_FINAL:-1}"
# 完整测试病例目录：默认公共数据根下test_vol_h5，允许独立覆盖。
VOLUME_PATH="${VOLUME_PATH:-${DATA_ROOT}/test_vol_h5}"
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
# 训练产生的 checkpoint、config.json、TensorBoard事件文件及作者原始 log.txt 都留在当前项目内，默认 model_pth。公共 pretrained_pth 只用于读取共享权重，不能把每次训练产物写回公共权重目录。目录中记录真正生效的学习率。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# 物理GPU编号由该变量控制，Python 内部使用映射后的逻辑 cuda:0。
# 用于选择物理 GPU 编号，默认0。若设置为1，程序只能看到物理第二张卡，而 Python 中的 cuda:0 表示第一张可见卡；本脚本按单卡训练配置使用，不能将多个编号同时传入并误认为已启用多卡。
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

# 在后台启动前检查解释器、训练目录、列表和参数。
command -v "${PYTHON_BIN}" >/dev/null
command -v nohup >/dev/null
[[ -d "${DATA_ROOT}/train_npz" ]] || { file_preflight_error "${DATA_ROOT}/train_npz" "Training data directory missing"; exit 1; }
[[ -d "${VOLUME_PATH}" ]] || { file_preflight_error "${VOLUME_PATH}" "Test volume directory missing"; exit 1; }
[[ -s lists/lists_Synapse/test_vol.txt ]] || { file_preflight_error "${PROJECT_DIR}/lists/lists_Synapse/test_vol.txt" "Test split list missing or empty"; exit 1; }
"${PYTHON_BIN}" -c 'from synapse_candidate_selection import validate_topk_config; import sys; validate_topk_config(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3])); assert sys.argv[4] in ("0","1")' "${SYNAPSE_TOPK_ENABLED}" "${SYNAPSE_TOPK_SIZE}" "${SYNAPSE_TOPK_DICE_THRESHOLD}" "${SYNAPSE_SAVE_FINAL}"
[[ -s lists/lists_Synapse/train.txt ]] || { file_preflight_error "${PROJECT_DIR}/lists/lists_Synapse/train.txt" "Training split list missing or empty"; exit 1; }
for n in "${BATCH_SIZE}" "${MAX_EPOCHS}"; do [[ "${n}" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] Invalid positive integer: ${n}" >&2; exit 1; }; done
[[ "${IMG_SIZE}" == 224 ]] || { echo "[ERROR] Only 224 is exposed until other sizes are audited" >&2; exit 1; }
[[ "${DETERMINISTIC}" =~ ^[01]$ && "${SEED}" =~ ^[0-9]+$ ]] || { echo "[ERROR] Invalid seed/deterministic" >&2; exit 1; }
[[ "${BASE_LR}" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || { echo "[ERROR] Invalid BASE_LR" >&2; exit 1; }
"${PYTHON_BIN}" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || { echo "[ERROR] CUDA unavailable" >&2; exit 1; }
DATA_ROOT="$(realpath "${DATA_ROOT}")"

# 使用核心超参数拼接目录；每次任务再使用唯一运行目录，避免覆盖历史权重。
# 训练目录最后一级为服务器本地时间戳 YYYYMMDDHHMMSS；日志与运行标识使用同一时间戳，不再追加随机数或PID。
mkdir -p "${PROJECT_DIR}/logs"
RUN_DIR="$("${PYTHON_BIN}" "${PROJECT_DIR}/experiment_paths.py" "${OUTPUT_ROOT}" "${IMG_SIZE}" "${BATCH_SIZE}" "${MAX_EPOCHS}" "${BASE_LR}" "${SEED}" "${DETERMINISTIC}")"
RUN_DIR="$(realpath "${RUN_DIR}")"
RUN_ID="train_Synapse_$(basename "${RUN_DIR}")"
# 后台输出日志记录参数、命令、Python 标准输出和错误栈。训练总日志位于项目根目录 logs；测试总日志位于独立测试目录。关闭 Xshell 不影响普通 nohup 任务输出日志，除非服务器本身停止任务。
LOG_FILE="${PROJECT_DIR}/logs/train_Synapse_MISSFormer_imgSize_${IMG_SIZE}_bs_${BATCH_SIZE}_lr_${BASE_LR}_maxepo_${MAX_EPOCHS}_seed_${SEED}_$(basename "${RUN_DIR}").log"
# 保存后台 Python 进程编号的独立文件。它只记录启动时的进程身份，不证明任务仍在运行；停止任务前应核对 ps 输出以及对应命令和运行目录，避免因系统复用 PID 误杀其他科研任务。
PID_FILE="${RUN_DIR}/train.pid"

# 输出命令及配置；原作者的 trainer 仍在 RUN_DIR 写入 log.txt 和 checkpoint。
# Bash 数组用于构造实际执行命令，每个选项和值保持独立元素，避免路径中有空格时发生意外拆分。参数通过数组展开传给 Python，不能在 Shell 里声明后就认为已经生效，仍应检查 Python 解析逻辑与最终日志。
CMD=("${PYTHON_BIN}" -u train.py --dataset Synapse --root_path "${DATA_ROOT}" --volume_path "${VOLUME_PATH}" --synapse_topk_enabled "${SYNAPSE_TOPK_ENABLED}" --synapse_topk_size "${SYNAPSE_TOPK_SIZE}" --synapse_topk_dice_threshold "${SYNAPSE_TOPK_DICE_THRESHOLD}" --synapse_save_final "${SYNAPSE_SAVE_FINAL}" --output_dir "${OUTPUT_ROOT}" --run_dir "${RUN_DIR}" --num_classes 9 --n_gpu 1 --seed "${SEED}" --img_size "${IMG_SIZE}" --batch_size "${BATCH_SIZE}" --max_epochs "${MAX_EPOCHS}" --base_lr "${BASE_LR}" --deterministic "${DETERMINISTIC}")
# 只记录与本次实验有关的配置，不转储整个环境（避免泄露无关环境变量）。
export CONDA_BASE CONDA_ENV_PREFIX
export RUN_PURPOSE="${RUN_PURPOSE:-single_run}"
export LAUNCH_LOG_FILE="${LOG_FILE}"
{
  printf 'START_TIME=%s\n' "$(date --iso-8601=seconds)"
  printf 'DATASET=Synapse\nMODEL=MISSFormer\n'
  printf '[FILE_LOAD] SUCCESS conda_source path=%q\n' "${CONDA_BASE}/etc/profile.d/conda.sh"
  printf '[FILE_LOAD] SUCCESS conda_activate path=%q\n' "${CONDA_ENV_PREFIX}"
  for key in RUN_ID RUN_PURPOSE QUEUE_DIR PROJECT_DIR RUN_DIR LOG_FILE PID_FILE CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN CUDA_VISIBLE_DEVICES DATA_ROOT VOLUME_PATH OUTPUT_ROOT SEED IMG_SIZE BATCH_SIZE MAX_EPOCHS BASE_LR DETERMINISTIC SYNAPSE_TOPK_ENABLED SYNAPSE_TOPK_SIZE SYNAPSE_TOPK_DICE_THRESHOLD SYNAPSE_SAVE_FINAL; do
    printf '%s=%q\n' "${key}" "${!key-}"
  done
  printf 'COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'
} | tee "${RUN_DIR}/launch_params.txt" "${LOG_FILE}"

# nohup 忽略终端挂断，关闭标准输入，合并标准输出和错误，保存真实 Python 进程 PID。
nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" RUN_ID="${RUN_ID}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
printf 'PID=%s\n' "${PID}" | tee -a "${RUN_DIR}/launch_params.txt" "${LOG_FILE}"
echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_DIR=${RUN_DIR}"
# 不执行 wait；启动成功不等同于训练验收通过。
