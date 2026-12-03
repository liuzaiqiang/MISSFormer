#!/usr/bin/env bash
# MISSFormer Synapse 多种子连续训练调度器；仅调度，不改变网络、损失、数据划分或 TopN。
# 用法：bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 队列默认 nohup 后台运行；每个 seed 复用 start_train_synapse.sh，并等待真实训练进程退出。
set -Eeuo pipefail

# 以脚本位置而非调用者目录定位项目，允许从任意目录调用。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/run_seed_queue.sh"
LAUNCHER="${SCRIPT_DIR}/start_train_synapse.sh"

# 仅内部后台子进程使用 --queue-worker；普通用户无需设置此参数。
if [[ "${1:-}" == --queue-worker ]]; then
  QUEUE_WORKER=1
  shift
else
  QUEUE_WORKER=0
fi
if (( $# < 2 )) || [[ "${1,,}" != synapse ]]; then
  echo '用法: bash sh/run_seed_queue.sh synapse <seed1> [seed2 ...]' >&2
  exit 2
fi
shift
# 预先校验全部种子：NumPy 的种子必须在 [0, 2^32-1] 范围内；拒绝重复实验编号。
SEEDS=()
for requested_seed in "$@"; do
  if [[ ! "${requested_seed}" =~ ^[0-9]{1,10}$ ]] || (( 10#${requested_seed} > 4294967295 )); then
    echo "[ERROR] Invalid seed: ${requested_seed}" >&2; exit 2
  fi
  seed_value=$((10#${requested_seed}))
  for existing_seed in "${SEEDS[@]}"; do
    [[ "${existing_seed}" != "${seed_value}" ]] || { echo "[ERROR] Duplicate seed: ${seed_value}" >&2; exit 2; }
  done
  SEEDS+=("${seed_value}")
done

# 0=单个 seed 失败即停止；1=记录失败后继续。任何失败都会使队列最终退出码非零。
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
[[ "${CONTINUE_ON_ERROR}" =~ ^[01]$ ]] || { echo '[ERROR] CONTINUE_ON_ERROR must be 0 or 1' >&2; exit 2; }
# Conda、GPU、超参数、TopN 由已有启动器读取；队列不覆盖其默认值。
# 调用时传入 CONDA_BASE、CONDA_ENV_PREFIX、CUDA_VISIBLE_DEVICES 等环境变量即可统一覆盖。
RUN_PURPOSE="${RUN_PURPOSE:-multi_seed}"
[[ -r "${LAUNCHER}" ]] || { echo "[ERROR] Missing launcher: ${LAUNCHER}" >&2; exit 2; }

if (( QUEUE_WORKER == 0 )); then
  mkdir -p "${PROJECT_DIR}/logs"
  QUEUE_DIR="$(mktemp -d "${PROJECT_DIR}/logs/seed_queue_synapse_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
  # 总日志与状态文件独立于每个 seed 的训练日志和权重目录。
  printf 'QUEUED\n' > "${QUEUE_DIR}/status"
  nohup env QUEUE_DIR="${QUEUE_DIR}" CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR}" RUN_PURPOSE="${RUN_PURPOSE}" \
    bash "${SCRIPT_PATH}" --queue-worker synapse "${SEEDS[@]}" > "${QUEUE_DIR}/queue.log" 2>&1 < /dev/null &
  QUEUE_PID=$!
  printf '%s\n' "${QUEUE_PID}" > "${QUEUE_DIR}/queue.pid"
  printf '[QUEUE] PID=%s\n[QUEUE] LOG=%s/queue.log\n[QUEUE] STATUS=%s/status\n' "${QUEUE_PID}" "${QUEUE_DIR}" "${QUEUE_DIR}"
  exit 0
fi

: "${QUEUE_DIR:?Internal queue directory missing}"
ACTIVE_WORKER_PID=""
# EXIT 记录最终状态；训练失败、启动失败或用户停止均不能伪装成成功。
finish_queue() {
  local rc=$?
  if (( rc == 0 )); then printf 'SUCCESS\n' > "${QUEUE_DIR}/status"
  elif (( rc == 130 )); then printf 'STOPPED\n' > "${QUEUE_DIR}/status"
  else printf 'FAILED exit_code=%s\n' "${rc}" > "${QUEUE_DIR}/status"; fi
  echo "[QUEUE] exit_code=${rc} time=$(date '+%F %T')"
}
stop_queue() {
  trap '' INT TERM
  echo "[QUEUE] stop requested, worker=${ACTIVE_WORKER_PID:-none}"
  if [[ -n "${ACTIVE_WORKER_PID}" ]]; then
    kill -TERM "${ACTIVE_WORKER_PID}" 2>/dev/null || true
    wait "${ACTIVE_WORKER_PID}" 2>/dev/null || true
  fi
  exit 130
}
trap finish_queue EXIT
trap stop_queue INT TERM
printf 'RUNNING\n' > "${QUEUE_DIR}/status"
printf 'seed\tstatus\texit_code\trun_dir\ttrain_log\n' > "${QUEUE_DIR}/results.tsv"
echo "[QUEUE] dataset=Synapse seeds=${SEEDS[*]} purpose=${RUN_PURPOSE} continue_on_error=${CONTINUE_ON_ERROR}"

# 单独 subshell 隔离每个启动器的变量、Conda 激活、exit 和 trap；不复制任何训练命令。
# source 后 PID 是当前 worker 的真实子进程，因此 wait 能取得 Python 的真实退出码，而不是启动脚本退出码。
run_one_seed() {
  trap - EXIT
  PID=""; RUN_DIR=""; LOG_FILE=""
  export SEED="$1"
  stop_seed() {
    trap '' INT TERM
    if [[ "${PID:-}" =~ ^[0-9]+$ ]]; then
      kill -TERM "${PID}" 2>/dev/null || true
      wait "${PID}" 2>/dev/null || true
    fi
    exit 130
  }
  record_seed() {
    local rc=$?
    local state=FAILED
    if (( rc == 0 )); then state=SUCCESS; elif (( rc == 130 )); then state=STOPPED; fi
    printf '%s\t%s\t%s\t%s\t%s\n' "${SEED}" "${state}" "${rc}" "${RUN_DIR:-}" "${LOG_FILE:-}" >> "${QUEUE_DIR}/results.tsv"
  }
  trap stop_seed INT TERM
  trap record_seed EXIT
  source "${LAUNCHER}"
  [[ "${PID:-}" =~ ^[0-9]+$ ]] || { echo '[ERROR] launcher did not return valid PID' >&2; exit 3; }
  echo "[QUEUE] seed=${SEED} train_pid=${PID} run_dir=${RUN_DIR} train_log=${LOG_FILE}"
  if wait "${PID}"; then exit 0; else exit "$?"; fi
}

FAILED_SEEDS=()
for requested_seed in "${SEEDS[@]}"; do
  echo "[QUEUE] START seed=${requested_seed} time=$(date '+%F %T')"
  # 后台 worker 便于队列的 TERM trap 转发停止信号；队列仍会同步 wait，绝不并行训练多个种子。
  run_one_seed "${requested_seed}" &
  ACTIVE_WORKER_PID=$!
  if wait "${ACTIVE_WORKER_PID}"; then
    echo "[QUEUE] SUCCESS seed=${requested_seed} time=$(date '+%F %T')"
    ACTIVE_WORKER_PID=""
  else
    rc=$?
    ACTIVE_WORKER_PID=""
    FAILED_SEEDS+=("${requested_seed}:${rc}")
    echo "[QUEUE] FAILED seed=${requested_seed} exit_code=${rc}"
    if [[ "${CONTINUE_ON_ERROR}" == 0 ]]; then exit "${rc}"; fi
  fi
done
if (( ${#FAILED_SEEDS[@]} )); then
  echo "[QUEUE] failed seeds: ${FAILED_SEEDS[*]}"
  exit 1
fi
echo '[QUEUE] all seeds completed'
