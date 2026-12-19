# Multi-GPU & multi-node runs

A distributed job splits the domain along x into one block per rank; each rank runs
one process bound to one GPU (or CPU). Ranks rendezvous over a TCP communicator (or
MPI when available) with an HMAC handshake; the halo hot path exchanges raw bytes
after the handshake. Rank 0 owns results and broadcasts the `KernelConfig` digest —
mismatched configurations fail fast on every rank (`E6005`).

GPU backend initialization is fail-fast on every rank: the default CUDA C++ backend
(NVRTC + CUDA Graph) raises a structured `E6003` with actionable hints on CUDA /
NVRTC / OOM / persistent-kernel errors — it never silently degrades to the numba
backend. Escape hatches: `--kernel tpersist=false`, `--precision float32` (VRAM),
or an explicit `--kernel gpu_backend=numba` opt-in fallback.

> The halo transport is auto-selected per neighbor — CUDA IPC D2D when the two GPUs
> are P2P-capable (`cuDeviceCanAccessPeer == 1`), otherwise the same-host shared-memory
> (`shm`) or TCP path. The default is the `shm` halo; the explicit TCP halo is
> `LFDTD_DISTRIBUTED__HALO_SHM=0`. GeForce-class cards report no peer access, so IPC D2D
> cannot activate there; live P2P zero-copy throughput needs P2P-capable datacenter
> hardware.

## The launcher

[`scripts/launch_multi_gpu.sh`](../scripts/launch_multi_gpu.sh) starts one detached
rank per local GPU and returns immediately (logs `rank<r>.log`, exit codes
`rank<r>.rc` in the job directory):

```bash
scripts/launch_multi_gpu.sh JOBDIR RANK0 WORLD MASTER GPULIST [THREADS] -- cmd args...

# single node, 4 GPUs:
scripts/launch_multi_gpu.sh ./job 0 4 "$(hostname -I | awk '{print $1}'):29500" 0,1,2,3 \
    -- lfdtd run spec.json --backend gpu --out ./out
```

- Each rank gets `CUDA_VISIBLE_DEVICES` with its own GPU first (UUID-based when
  `nvidia-smi` is present) so CUDA IPC P2P works; `LFDTD_HALO_P2P=0` exposes only the
  rank's own GPU.
- Optional NUMA binding reads the GPU's `local_cpulist` from sysfs — no hardcoded
  CPU ranges, no site-specific paths.
- `LFDTD_LAUNCH_WAIT=1` waits for all ranks and exits with the first failure
  (`LFDTD_LAUNCH_TIMEOUT` seconds, default 3600).
- Threads per rank default to 8 (`LFDTD_THREADS` or the positional argument).

## Environment contract

Ranks are configured through the typed `ExecutionConfig` env surface (prefix
`LFDTD_`, nested delimiter `__`) — no ad-hoc environment reads in kernel code:

| Variable | Meaning |
|---|---|
| `LFDTD_DISTRIBUTED__RANK` / `__WORLD` | this rank's global index / total ranks |
| `LFDTD_DISTRIBUTED__MASTER` | rank 0 rendezvous `host:port` |
| `LFDTD_DISTRIBUTED__HOST` / `__BIND_HOST` | this node's reachable address / bind address |
| `LFDTD_DISTRIBUTED__COMM_TOKEN_FILE` | shared 0600 comm token file |
| `LFDTD_BACKEND` | `cpu` or `gpu` |
| other `LFDTD_*` | passed through to every rank unchanged |

> **Precedence**: an explicit CLI `--backend` flag always wins; omitted, it falls
> back to `LFDTD_BACKEND` — the same resolution as the Python SDK's
> `ExecutionConfig()`. The launcher example above passes `--backend gpu`
> explicitly, so it does not rely on the environment.

## Comm token & trust boundary

The communicator requires a **0600 token file** for any non-loopback bind; the secret
never appears on a command line / argv. Single-node launches generate
`JOBDIR/comm.token` automatically; multi-node launches must pre-share the same file
(`LFDTD_COMM_TOKEN_FILE`). Every stream performs an HMAC handshake bound to role +
rank + stream index + both nonces, with frame-size limits. After the handshake, halo
exchange is raw bytes **inside the cluster trust boundary** (no per-step MAC) — run
distributed jobs only on trusted intra-cluster networks.

## Multi-node recipe

1. Create one shared token file (0600) and copy it to every node.
2. Pick rank 0's node; note its reachable IP and a free port (the master).
3. On each node, run the launcher with its local GPU list and global `RANK0`
   (node 0: `0`, node 1: `4`, ... for 4 GPUs/node), the same `WORLD` and `MASTER`.
4. Wait for `rank*.rc` files (or `LFDTD_LAUNCH_WAIT=1`); results land in rank 0's
   `--out` directory.
