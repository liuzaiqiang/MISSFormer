#!/usr/bin/env bash
# MISSFormer Synapse 多种子串行训练及测试。复用原启动器，不改变模型、优化器、TopN。
# 用法：bash sh/run_seed_queue.sh synapse 2222 3407 5678
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/run_seed_queue.sh"
TRAIN_LAUNCHER="${SCRIPT_DIR}/start_train_synapse.sh"
TEST_LAUNCHER="${SCRIPT_DIR}/start_test_synapse.sh"

# 内部后台子进程入口；外部直接执行时不需要这个参数。
QUEUE_WORKER=0
if [[ "${1:-}" == --queue-worker ]]; then QUEUE_WORKER=1; shift; fi
if (( $# < 2 )) || [[ "${1,,}" != synapse ]]; then
  echo '用法: bash sh/run_seed_queue.sh synapse <seed1> [seed2 ...]' >&2; exit 2
fi
shift
SEEDS=()
for requested_seed in "$@"; do
  if [[ ! "${requested_seed}" =~ ^[0-9]{1,10}$ ]] || (( 10#${requested_seed} > 4294967295 )); then
    echo "[ERROR] Invalid seed: ${requested_seed}" >&2; exit 2
  fi
  seed_value=$((10#${requested_seed}))
  # 允许重复 seed，按输入顺序逐项执行；各次运行仍创建独立实验目录。
  SEEDS+=("${seed_value}")
done

# 0=任意训练/测试失败即停止；1=继续后续种子，最终仍返回失败状态。
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 1=训练完成后自动运行独立测试并等待；0=仅连续训练（保留训练内部TopN评估）。
QUEUE_RUN_TEST="${QUEUE_RUN_TEST:-1}"
# final=固定末轮（默认，避免按测试指标挑权重）；ranked=显式选择当前种子榜首或best.pth。
QUEUE_TEST_CHECKPOINT="${QUEUE_TEST_CHECKPOINT:-final}"
# 同一队列所有种子固定使用同一张物理GPU；不同GPU的独立队列可同时运行。
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
RUN_PURPOSE="${RUN_PURPOSE:-multi_seed}"
[[ "${CONTINUE_ON_ERROR}" =~ ^[01]$ && "${QUEUE_RUN_TEST}" =~ ^[01]$ ]] || { echo '[ERROR] invalid queue switch' >&2; exit 2; }
[[ "${QUEUE_TEST_CHECKPOINT}" == final || "${QUEUE_TEST_CHECKPOINT}" == ranked ]] || { echo '[ERROR] checkpoint policy must be final or ranked' >&2; exit 2; }
[[ "${CUDA_VISIBLE_DEVICES}" =~ ^(0|[1-9][0-9]*)$ ]] || { echo '[ERROR] queue requires one numeric physical GPU index' >&2; exit 2; }
if [[ "${QUEUE_RUN_TEST}" == 1 && "${QUEUE_TEST_CHECKPOINT}" == final && "${SYNAPSE_SAVE_FINAL:-1}" == 0 ]]; then
  echo '[ERROR] final test requires SYNAPSE_SAVE_FINAL=1; explicitly use ranked or disable standalone test' >&2; exit 2
fi
[[ -r "${TRAIN_LAUNCHER}" && -r "${TEST_LAUNCHER}" ]] || { echo '[ERROR] missing launcher' >&2; exit 2; }
command -v flock >/dev/null || { echo '[ERROR] flock required (util-linux)' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES CONTINUE_ON_ERROR QUEUE_RUN_TEST QUEUE_TEST_CHECKPOINT RUN_PURPOSE

if (( QUEUE_WORKER == 0 )); then
  mkdir -p "${PROJECT_DIR}/logs"
  # GPU编号区分不同显卡的队列；时间戳精确到秒，不使用随机后缀。
  QUEUE_DIR="${PROJECT_DIR}/logs/seed_queue_synapse_gpu_${CUDA_VISIBLE_DEVICES}_$(date +%Y%m%d%H%M%S)"
  mkdir -- "${QUEUE_DIR}"
  printf 'QUEUED\n' > "${QUEUE_DIR}/status"
  nohup env QUEUE_DIR="${QUEUE_DIR}" bash "${SCRIPT_PATH}" --queue-worker synapse "${SEEDS[@]}" > "${QUEUE_DIR}/queue.log" 2>&1 < /dev/null &
  QUEUE_PID=$!
  printf '%s\n' "${QUEUE_PID}" > "${QUEUE_DIR}/queue.pid"
  printf '[QUEUE] PID=%s\n[QUEUE] LOG=%s/queue.log\n[QUEUE] STATUS=%s/status\n' "${QUEUE_PID}" "${QUEUE_DIR}" "${QUEUE_DIR}"
  exit 0
fi

: "${QUEUE_DIR:?Internal queue directory missing}"
ACTIVE_WORKER_PID=""
finish_queue() {
  local rc=$?
  if (( rc == 0 )); then printf 'SUCCESS\n' > "${QUEUE_DIR}/status"
  elif (( rc == 130 )); then printf 'STOPPED\n' > "${QUEUE_DIR}/status"
  else printf 'FAILED exit_code=%s\n' "${rc}" > "${QUEUE_DIR}/status"; fi
  echo "[QUEUE] exit_code=${rc} time=$(date '+%F %T')"
}
stop_queue() {
  trap '' INT TERM
  if [[ -n "${ACTIVE_WORKER_PID}" ]]; then
    kill -TERM "${ACTIVE_WORKER_PID}" 2>/dev/null || true
    wait "${ACTIVE_WORKER_PID}" 2>/dev/null || true
  fi
  exit 130
}
trap finish_queue EXIT
trap stop_queue INT TERM
# flock 在队列整个生命周期持有锁；同项目同GPU的第二条队列拒绝运行，而不同GPU不冲突。
# 锁文件不删除，避免不同进程锁住不同inode。它不是GPU全局锁，独立脚本/其他项目不受限制。
exec 9>"${PROJECT_DIR}/logs/.seed_queue_gpu_${CUDA_VISIBLE_DEVICES}.lock"
flock -n 9 || { echo "[ERROR] another queue holds GPU ${CUDA_VISIBLE_DEVICES}" >&2; exit 75; }
printf 'RUNNING\n' > "${QUEUE_DIR}/status"
printf 'seed\tstatus\texit_code\ttrain_dir\ttrain_log\tcheckpoint\ttest_dir\ttest_log\tphase\n' > "${QUEUE_DIR}/results.tsv"
echo "[QUEUE] dataset=Synapse seeds=${SEEDS[*]} gpu=${CUDA_VISIBLE_DEVICES} purpose=${RUN_PURPOSE} test=${QUEUE_RUN_TEST} policy=${QUEUE_TEST_CHECKPOINT}"

run_one_seed() {
  trap - EXIT
  PID=""; RUN_DIR=""; LOG_FILE=""
  TRAIN_DIR=""; TRAIN_LOG=""; TEST_DIR=""; TEST_LOG=""; SELECTED_CKPT=""
  PHASE=train
  export SEED="$1"
  stop_seed() {
    trap '' INT TERM
    if [[ "${PID:-}" =~ ^[0-9]+$ ]]; then
      kill -TERM "${PID}" 2>/dev/null || true
      wait "${PID}" 2>/dev/null || true
      PID=""
    fi
    exit 130
  }
  record_seed() {
    local rc=$? state=FAILED
    # 启动器在写PID/日志时异常退出也不能留下仍在运行的子进程。
    if [[ "${PID:-}" =~ ^[0-9]+$ ]]; then
      kill -TERM "${PID}" 2>/dev/null || true
      wait "${PID}" 2>/dev/null || true
    fi
    if [[ "${PHASE}" == train ]]; then TRAIN_DIR="${RUN_DIR:-}"; TRAIN_LOG="${LOG_FILE:-}"; fi
    if [[ "${PHASE}" == test ]]; then TEST_DIR="${RUN_DIR:-}"; TEST_LOG="${LOG_FILE:-}"; fi
    if (( rc == 0 )); then state=SUCCESS; elif (( rc == 130 )); then state=STOPPED; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${SEED}" "${state}" "${rc}" "${TRAIN_DIR}" "${TRAIN_LOG}" "${SELECTED_CKPT}" "${TEST_DIR}" "${TEST_LOG}" "${PHASE}" >> "${QUEUE_DIR}/results.tsv"
  }
  wait_task() {
    local rc=0
    [[ "${PID:-}" =~ ^[0-9]+$ ]] || { echo '[ERROR] launcher did not return valid PID' >&2; return 3; }
    echo "[QUEUE] seed=${SEED} phase=${PHASE} pid=${PID} run_dir=${RUN_DIR} log=${LOG_FILE}"
    wait "${PID}" || rc=$?
    PID=""
    return "${rc}"
  }
  trap stop_seed INT TERM
  trap record_seed EXIT
  # source 使 nohup 启动的真实 Python PID 归属于当前 worker，wait 可获得真实退出码。
  source "${TRAIN_LAUNCHER}"
  TRAIN_DIR="${RUN_DIR}"; TRAIN_LOG="${LOG_FILE}"
  wait_task
  if [[ "${QUEUE_RUN_TEST}" == 0 ]]; then PHASE=done; exit 0; fi
  PHASE=select_checkpoint
  # 仅使用当前 seed 的权重目录，不回退到共享预训练权重、不跨seed挑选。
  if [[ "${QUEUE_TEST_CHECKPOINT}" == final ]]; then
    SELECTED_CKPT="${TRAIN_DIR}/epoch_$((MAX_EPOCHS - 1)).pth"
  elif [[ "${SYNAPSE_TOPK_ENABLED}" == 1 ]]; then
    MANIFEST="${TRAIN_DIR}/synapse_topk_manifest.json"
    if SELECTED_CKPT="$("${PYTHON_BIN}" -c 'import json, os, sys; root=sys.argv[1]; entries=json.load(open(os.path.join(root,"synapse_topk_manifest.json")))["entries"]; assert entries,"empty TopN board"; name=entries[0]["checkpoint"]; assert os.path.basename(name)==name; print(os.path.join(root,name))' "${TRAIN_DIR}")"; then
      echo "[FILE_LOAD] SUCCESS topk_manifest path=${MANIFEST}"
    else
      echo "[FILE_LOAD] FAILED topk_manifest path=${MANIFEST}" >&2; exit 4
    fi
  else
    SELECTED_CKPT="${TRAIN_DIR}/best.pth"
  fi
  [[ -s "${SELECTED_CKPT}" && -f "${SELECTED_CKPT}" ]] || { echo "[ERROR] selected checkpoint missing: ${SELECTED_CKPT}" >&2; exit 4; }
  # 将训练实际使用的配置显式传递给测试脚本（包括独立体数据目录）。
  export CONDA_BASE CONDA_ENV_PREFIX DATA_ROOT VOLUME_PATH IMG_SIZE BATCH_SIZE MAX_EPOCHS BASE_LR DETERMINISTIC
  export CKPT="${SELECTED_CKPT}"
  PHASE=test
  RUN_DIR=""; LOG_FILE=""
  source "${TEST_LAUNCHER}"
  TEST_DIR="${RUN_DIR}"; TEST_LOG="${LOG_FILE}"
  wait_task
  PHASE=done
  exit 0
}

FAILED_SEEDS=()
for requested_seed in "${SEEDS[@]}"; do
  echo "[QUEUE] START seed=${requested_seed} time=$(date '+%F %T')"
  run_one_seed "${requested_seed}" &
  ACTIVE_WORKER_PID=$!
  if wait "${ACTIVE_WORKER_PID}"; then
    echo "[QUEUE] SUCCESS seed=${requested_seed} time=$(date '+%F %T')"
    ACTIVE_WORKER_PID=""
  else
    rc=$?; ACTIVE_WORKER_PID=""
    FAILED_SEEDS+=("${requested_seed}:${rc}")
    echo "[QUEUE] FAILED seed=${requested_seed} exit_code=${rc}"
    if [[ "${CONTINUE_ON_ERROR}" == 0 ]]; then exit "${rc}"; fi
  fi
done
if (( ${#FAILED_SEEDS[@]} )); then
  echo "[QUEUE] failed seeds: ${FAILED_SEEDS[*]}"; exit 1
fi
echo '[QUEUE] all seeds completed'
