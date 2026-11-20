#!/usr/bin/env bash
# Four-rank teacher slot trace using the same production workload as the unprofiled runner.
set -euo pipefail
if [[ ( $# != 2 && $# != 3 ) || ( "$2" != sequential && "$2" != prefetch ) ]]; then
    printf 'Usage: %s EXPERIMENT_DIR sequential|prefetch [RUN_TAG]\n' "$0" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
root="$(realpath -m "$1")"
mode="$2"
tag="${3:-}"
[[ -z "${tag}" || "${tag}" =~ ^[a-zA-Z0-9_-]+$ ]] || { printf 'Invalid run tag\n' >&2; exit 2; }
label="nsys_${mode}${tag:+_${tag}}"
python="${OPENMOPD_PYTHON:-/home/zst/miniconda3/envs/open_mopd/bin/python}"
export OPENMOPD_NVTX_PATH="${OPENMOPD_NVTX_PATH:-${repo}/../.local/teacher_prefetch_profile}"
if ! PYTHONPATH="${OPENMOPD_NVTX_PATH}${PYTHONPATH:+:${PYTHONPATH}}" "${python}" -c 'import nvtx'; then
    printf 'Python nvtx is missing; set OPENMOPD_NVTX_PATH to an isolated nvtx installation.\n' >&2
    exit 1
fi
mkdir -p "${root}/reports"
command=("${python}" "${repo}/experiments/run_phase4_continuous.py"
    --output "${root}" --label "${label}" --phase train --checkpoint-label "${label}"
    --kv-mib 2048 --entropy-chunk-size 256 --gpu-memory-utilization 0.3
    --share-weights --teacher-slots --teacher-mode "${mode}" --teacher-staging-mib 128
    --reduce-mode async --nsys)
if [[ -n "${OPENMOPD_TEACHER_REPLAY_DIR:-}" ]]; then
    command+=(--teacher-replay-dir "${OPENMOPD_TEACHER_REPLAY_DIR}" --no-checkpoint)
    if [[ "${OPENMOPD_TEACHER_REPLAY_WITH_STUDENT:-0}" == 1 ]]; then
        command+=(--teacher-replay-with-student)
    fi
fi
reproduce="${root}/reports/${label}_reproduce.sh"
[[ ! -e "${reproduce}" ]] || { printf 'Already exists: %s\n' "${reproduce}" >&2; exit 1; }
printf 'export OPENMOPD_NVTX_PATH=%q\n' "${OPENMOPD_NVTX_PATH}" > "${reproduce}"
printf '%q ' "${command[@]}" >> "${reproduce}"
printf '\n' >> "${reproduce}"
"${command[@]}"
collect=("${python}" "${repo}/scripts/local/collect_multi_teacher_nsys.py" "${root}" "${label}")
if [[ -n "${OPENMOPD_TEACHER_REPLAY_DIR:-}" ]]; then collect+=(--replay-only); fi
"${collect[@]}" > "${root}/reports/${label}_collect.log" 2>&1
