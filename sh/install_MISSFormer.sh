#!/usr/bin/env bash
# Linux x86_64 / RTX3090Ti；原作者 Python3.6.13、PyTorch1.8.0、CUDA11.1.1。
# 仅建立独立 MISSFormer 环境，默认后台执行；不修改现有 EMCAD 环境。
set -Eeuo pipefail
# 定位安装脚本绝对路径，以便 nohup 子进程重新调用同一个脚本。父进程只负责分配日志目录和启动子进程，真正的安装过程在内部 --foreground 分支执行。
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
# 环境名可覆盖，但不得覆盖已有环境。
# 独立环境默认完整路径为 CONDA_BASE/envs/MISSFormer；训练测试使用同一 CONDA_ENV_PREFIX。已有目标目录时拒绝覆盖。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/MISSFormer}"
# 可以手动指定已安装的 Conda base 路径；默认自动检测。

# 官方 README 的版本；配套 torchvision 与 CUDA 构建严格匹配。
# 作者公开README指定Python3.6.13，因此优先选择该版本。Python3.6已经停止维护，旧包可能因镜像或系统兼容性安装失败，不能直接把更高版本当作等价复现。
PYTHON_VERSION="${PYTHON_VERSION:-3.6.13}"
# PyTorch CUDA wheel 版本使用作者1.8.0对应cu111构建，包含CUDA运行时所需组件。不能将普通CPU构建当作GPU环境；服务器实际驱动与CUDA可用性须通过安装后的计算测试确认。
TORCH_VERSION="${TORCH_VERSION:-1.8.0+cu111}"
# torchvision必须与PyTorch版本匹配，1.8.0对应0.9.0系列。当前工程使用其中的数据转换与归一化功能，版本错配可能造成import异常，甚至改变数据预处理行为。
VISION_VERSION="${VISION_VERSION:-0.9.0+cu111}"
# 官方历史wheel索引地址，用于获取特定CUDA版本的旧构建。允许在调用时显式替换为可信镜像；安装脚本不会修改全局pip配置。
TORCH_WHEELS="${TORCH_WHEELS:-https://download.pytorch.org/whl/torch_stable.html}"
# 日志位于 sh/logs 下，每次安装独立，避免覆盖历史。
# 安装过程与训练日志区分开，默认位于项目sh/logs中。安装子进程的stdout和stderr保存到install.log，保存环境清单以便未来在其他服务器复现。
LOG_ROOT="${INSTALL_LOG_ROOT:-${PROJECT_DIR}/sh/logs}"
if [[ "${1:-}" != --foreground ]]; then
  mkdir -p "${LOG_ROOT}"
  RUN_LOG_DIR="$(mktemp -d "${LOG_ROOT}/install_MISSFormer_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
  nohup env RUN_LOG_DIR="${RUN_LOG_DIR}" bash "${SCRIPT_PATH}" --foreground > "${RUN_LOG_DIR}/install.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "${RUN_LOG_DIR}/installer.pid"
  printf 'PID=%s\nLOG=%s/install.log\n' "$!" "${RUN_LOG_DIR}"
  exit 0
fi
shift
: "${RUN_LOG_DIR:?Start the installer without --foreground}"
trap 's=$?; echo "[FAILED] line=$LINENO exit=$s"; exit "$s"' ERR
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
[[ -r "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || { echo "[ERROR] Invalid CONDA_BASE: ${CONDA_BASE}" >&2; exit 1; }
[[ "${CONDA_ENV_PREFIX}" == /* && "${CONDA_ENV_PREFIX}" != "${CONDA_BASE}" ]] || { echo "[ERROR] Set an independent absolute CONDA_ENV_PREFIX" >&2; exit 1; }
source "${CONDA_BASE}/etc/profile.d/conda.sh"
# 拒绝覆盖已有环境；此处只检测名称，不删除任何文件。
if [[ -e "${CONDA_ENV_PREFIX}" ]]; then
  echo "[ERROR] Environment prefix already exists: ${CONDA_ENV_PREFIX}"; exit 1
fi
command -v nvidia-smi
nvidia-smi --query-gpu=name,driver_version --format=csv
echo '[STEP 1] Create environment'
conda create -y --prefix "${CONDA_ENV_PREFIX}" "python=${PYTHON_VERSION}" pip
conda activate "${CONDA_ENV_PREFIX}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg
echo '[STEP 2] Install original PyTorch CUDA wheel'
python -m pip install 'pip==21.3.1' 'setuptools==59.6.0' 'wheel==0.37.1'
python -m pip install "torch==${TORCH_VERSION}" "torchvision==${VISION_VERSION}" -f "${TORCH_WHEELS}"
echo '[STEP 3] Install Python 3.6 compatible project dependencies'
# 作者没有完整锁定这些依赖；以下为兼容性候选版本，不宣称是作者原始环境。
# imgaug 0.2.9 保留原数据集调用的 SegmentationMapOnImage 及 get_arr_int 接口。
python -m pip install 'numpy==1.19.5' 'scipy==1.5.4' 'h5py==3.1.0' 'SimpleITK==2.1.1.2' 'MedPy==0.4.0' 'imgaug==0.2.9' 'scikit-image==0.17.2' 'opencv-python==4.5.5.64' 'Pillow==8.4.0' 'einops==0.4.1' 'tensorboardX==2.5.1' 'protobuf==3.19.6' 'tqdm==4.64.1'
python -m pip check
echo '[STEP 4] Import and real GPU check'
cd "${PROJECT_DIR}"
python - <<'PY'
import torch, torchvision, numpy, scipy, h5py, imgaug, SimpleITK, medpy, einops, tensorboardX
from networks.MISSFormer import MISSFormer
from datasets.dataset_synapse import augment_seg
import imgaug.augmenters as iaa
import numpy as np
im, mask = augment_seg(iaa.Noop(), np.zeros((16,16), dtype=np.float32), np.zeros((16,16), dtype=np.int32))
assert mask.shape == (16,16)
print(torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.cuda.is_available()
assert torch.version.cuda == '11.1'
for index in range(torch.cuda.device_count()):
    dev = torch.device('cuda', index)
    model = torch.nn.Conv2d(1, 4, 3).to(dev)
    model(torch.randn(1, 1, 32, 32, device=dev)).square().mean().backward()
    torch.cuda.synchronize(dev)
    print(torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
PY
python -m pip freeze > "${RUN_LOG_DIR}/pip-freeze.txt"
conda list --explicit > "${RUN_LOG_DIR}/conda-explicit.txt"
echo "[INSTALL SUCCESS] conda activate ${CONDA_ENV_PREFIX}"
