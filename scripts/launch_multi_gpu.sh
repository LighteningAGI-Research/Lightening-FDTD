#!/usr/bin/env bash
# Generic multi-GPU (or multi-rank CPU) node launcher for Lightening FDTD.
#
# Starts one detached rank per GPU on THIS node and returns immediately.
# Each rank runs the given command (typically `lfdtd run spec.json --backend gpu`)
# with the typed LFDTD_DISTRIBUTED__* environment consumed by ExecutionConfig.
#
# Usage:
#   launch_multi_gpu.sh JOBDIR RANK0 WORLD MASTER GPULIST [THREADS] -- cmd args...
#     JOBDIR   log / return-code directory (rank<r>.log, rank<r>.rc); also the cmd cwd
#     RANK0    global rank number of this node's first GPU
#     WORLD    total number of ranks across all nodes
#     MASTER   host:port of rank 0's rendezvous (reachable from every node)
#     GPULIST  comma-separated local GPU indices, one rank each (e.g. "0,1,2,3")
#     THREADS  numba/BLAS threads per rank (default 8, or LFDTD_THREADS)
#
# Environment:
#   LFDTD_COMM_TOKEN_FILE  path to a pre-shared 0600 comm token file. REQUIRED when
#                          ranks span multiple nodes; generated inside JOBDIR for a
#                          single-node launch when unset. The secret is never placed
#                          on any command line / argv.
#   LFDTD_HOST             this node's reachable address (default: first hostname -I)
#   LFDTD_BIND_HOST        comm bind address (default 0.0.0.0; use 127.0.0.1 single-node)
#   LFDTD_HALO_P2P         "auto" (default) lists all local GPUs per rank (own first) so
#                          CUDA IPC P2P works; "0" exposes only the rank's own GPU
#   LFDTD_LAUNCH_WAIT      "1" waits for all ranks and exits with the first failure
#   other LFDTD_*          passed through to every rank unchanged
#
# Example (single node, 4 GPUs):
#   scripts/launch_multi_gpu.sh ./job 0 4 "$(hostname -I | awk '{print $1}'):29500" 0,1,2,3 \
#       -- lfdtd run spec.json --backend gpu --out ./out
set -euo pipefail

if [ "$#" -lt 6 ]; then
  sed -n '2,30p' "$0" >&2
  exit 2
fi
JOBDIR=$1; RANK0=$2; WORLD=$3; MASTER=$4; GPUS=$5; shift 5
THR=${LFDTD_THREADS:-8}
if [ "${1:-}" != "--" ]; then THR=$1; shift; fi
[ "${1:-}" = "--" ] || { echo "expected '--' before the command" >&2; exit 2; }
shift
[ "$#" -ge 1 ] || { echo "no command given after '--'" >&2; exit 2; }

mkdir -p "$JOBDIR"
JOBDIR=$(cd "$JOBDIR" && pwd)
MYIP=${LFDTD_HOST:-$(hostname -I 2>/dev/null | awk '{print $1}')}
MYIP=${MYIP:-127.0.0.1}
BIND=${LFDTD_BIND_HOST:-0.0.0.0}
IFS=, read -ra GL <<< "$GPUS"

# --- comm token: file-backed only, never on argv -------------------------------
TOKEN_FILE=${LFDTD_COMM_TOKEN_FILE:-}
if [ -z "$TOKEN_FILE" ]; then
  if [ "$RANK0" -ne 0 ] || [ "$WORLD" -ne "${#GL[@]}" ]; then
    echo "multi-node launch requires a pre-shared LFDTD_COMM_TOKEN_FILE (0600)" >&2
    exit 2
  fi
  TOKEN_FILE="$JOBDIR/comm.token"
  if [ ! -f "$TOKEN_FILE" ]; then
    (umask 077; head -c 32 /dev/urandom > "$TOKEN_FILE")
  fi
fi
if [ "$(stat -c '%a' "$TOKEN_FILE" 2>/dev/null || stat -f '%Lp' "$TOKEN_FILE")" != "600" ]; then
  echo "comm token file must be 0600: $TOKEN_FILE" >&2
  exit 2
fi

# --- GPU visibility (UUID-based when nvidia-smi is available) ------------------
declare -A UUID=()
if command -v nvidia-smi >/dev/null 2>&1; then
  while IFS=, read -r ix uu; do
    UUID[$(echo "$ix" | tr -d ' ')]=$(echo "$uu" | tr -d ' ')
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null || true)
fi
cvd_of() {
  local g=$1 out a
  if [ "${LFDTD_HALO_P2P:-auto}" = "0" ] || [ "${#UUID[@]}" -eq 0 ]; then
    echo "$g"; return
  fi
  out=${UUID[$g]:-$g}
  for a in $(printf '%s\n' "${!UUID[@]}" | sort -n); do
    [ "$a" != "$g" ] && out="$out,${UUID[$a]}"
  done
  echo "$out"
}

# --- optional NUMA binding from sysfs (no hardcoded CPU ranges) ----------------
cpus_of() {
  local id d rest
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  id=$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null \
       | tr 'A-Z' 'a-z' | tr -d ' ') || return 0
  [ -n "$id" ] || return 0
  d=${id%%:*}; rest=${id#*:}
  cat "/sys/bus/pci/devices/${d: -4}:$rest/local_cpulist" 2>/dev/null || true
}

# --- pass through user LFDTD_* settings (identity fields are set per rank) -----
PASS=()
while IFS='=' read -r k v; do
  case "$k" in
    LFDTD_DISTRIBUTED__*|LFDTD_COMM_TOKEN_FILE|LFDTD_HOST|LFDTD_BIND_HOST|LFDTD_THREADS|LFDTD_LAUNCH_WAIT|LFDTD_HALO_P2P) ;;
    LFDTD_*) PASS+=("$k=$v") ;;
  esac
done < <(env)

for i in "${!GL[@]}"; do
  g=${GL[$i]}; r=$((RANK0 + i)); c=$(cpus_of "$g")
  rm -f "$JOBDIR/rank$r.rc"
  CMD=("$@")
  if [ -n "$c" ] && command -v taskset >/dev/null 2>&1; then CMD=(taskset -c "$c" "$@"); fi
  (
    cd "$JOBDIR" || exit 1
    export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
    export NUMBA_NUM_THREADS=$THR OMP_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
    export LFDTD_THREADS=$THR
    if [ -z "${NUMBA_CACHE_DIR:-}" ]; then
      export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/lfdtd_numba_cache"
      mkdir -p "$NUMBA_CACHE_DIR"
    fi
    export CUDA_VISIBLE_DEVICES="$(cvd_of "$g")"
    export LFDTD_DISTRIBUTED__RANK=$r LFDTD_DISTRIBUTED__WORLD=$WORLD
    export LFDTD_DISTRIBUTED__MASTER=$MASTER LFDTD_DISTRIBUTED__HOST=$MYIP
    export LFDTD_DISTRIBUTED__BIND_HOST=$BIND
    export LFDTD_DISTRIBUTED__COMM_TOKEN_FILE=$TOKEN_FILE
    export RC_FILE="$JOBDIR/rank$r.rc"
    for kv in "${PASS[@]}"; do export "${kv?}"; done
    exec setsid nohup bash -c 'rc=0; "$@" || rc=$?; echo "$rc" > "$RC_FILE"' _ "${CMD[@]}"
  ) > "$JOBDIR/rank$r.log" 2>&1 < /dev/null &
  echo "rank $r gpu $g cpus ${c:-any} log $JOBDIR/rank$r.log"
done

if [ "${LFDTD_LAUNCH_WAIT:-0}" = "1" ]; then
  TIMEOUT=${LFDTD_LAUNCH_TIMEOUT:-3600}
  rc=0
  for i in "${!GL[@]}"; do
    r=$((RANK0 + i))
    t=0
    while [ ! -f "$JOBDIR/rank$r.rc" ]; do
      if [ "$t" -ge "$TIMEOUT" ]; then echo "rank $r timed out after ${TIMEOUT}s" >&2; exit 124; fi
      sleep 1; t=$((t + 1))
    done
    rrc=$(cat "$JOBDIR/rank$r.rc" 2>/dev/null || echo 1)
    [ "$rrc" = "0" ] || rc=$rrc
  done
  exit "$rc"
fi
