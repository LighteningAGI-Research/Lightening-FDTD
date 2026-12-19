# GPU & Multi-GPU Guide

Lightening FDTD includes a native CUDA C++ backend (compiled at runtime via NVRTC with CUDA Graph replay) supporting NVIDIA GPUs and Alibaba PPU hardware, as well as multi-GPU domain decomposition across single or multiple nodes.

## Single-GPU setup

### NVIDIA GPUs (CUDA 12 / 13)

Install the `[gpu]` extra and run with `--backend gpu`:

```bash
pip install ".[gpu]"
lfdtd doctor --json                                # verify GPU and NVRTC detection
lfdtd run examples/ring/spec.json --backend gpu    # defaults to float32 on GPU
```

Use `--precision float64` for high-Q resonators or precision studies.

If CUDA/NVRTC initialization fails (for example due to out-of-memory or persistent-kernel limits), `lfdtd` exits immediately with error `E6003` and actionable suggestions:
- Reduce VRAM usage with `--precision float32`
- Disable the persistent kernel with `--kernel tpersist=false`
- Opt into the fallback numba GPU backend explicitly with `--kernel gpu_backend=numba`

### Alibaba PPU (`PPU-ZW810E`)

The CUDA C++ backend supports Alibaba PPU hardware out of the box (CUDA 13 `PPU_SDK`, NumPy 1.26+):

1. Install the base package (`pip install .`) inside an environment providing the PPU `cuda-bindings` and `numba` wheels.
2. Run normally with `--backend gpu`—no extra flags are required.

When a PPU device is detected, `lfdtd` automatically:
- Discovers `libnvrtc.so.13` under `PPU_SDK`
- Applies the bitwise-exact PPU transforms (`ppu_xforms="auto"` → `ctfold,zpack,tmfix,pqpack`)
- Sets `tpersist=false`, `cfssp_arith=true`, and `cfssp_i32=true` (any explicit `--kernel` setting overrides these defaults)

Check detected hardware anytime with `lfdtd doctor --json` (`device_name` and `hardware_profile`). To disable the transforms, pass `--kernel ppu_xforms=off`. See [Schema: `ppu_xforms`](schema.md#native-ppu-transforms-ppu_xforms).

## Multi-GPU domain decomposition

A distributed run partitions the simulation domain along the x-axis, assigning one process per GPU (rank). Rank 0 collects final results and verifies that every rank shares an identical `KernelConfig` digest (`E6005` on mismatch).

Halo exchange transport is chosen automatically per neighbor pair:
- **CUDA IPC D2D** when both GPUs support PCIe P2P (`cuDeviceCanAccessPeer == 1`)
- **Shared memory (`shm`)** on the same host when P2P is unavailable (typical on consumer GeForce cards)
- **TCP** across nodes (or forced on a single host with `LFDTD_DISTRIBUTED__HALO_SHM=0`)

## Launching a multi-GPU job

Use [`scripts/launch_multi_gpu.sh`](../scripts/launch_multi_gpu.sh) to start one rank per local GPU (logs go to `rank<r>.log`, exit codes to `rank<r>.rc`):

```bash
scripts/launch_multi_gpu.sh JOBDIR RANK0 WORLD MASTER GPULIST [THREADS] -- cmd args...

# Example: single node, 4 GPUs
scripts/launch_multi_gpu.sh ./job 0 4 "$(hostname -I | awk '{print $1}'):29500" 0,1,2,3 \
    -- lfdtd run spec.json --backend gpu --out ./out
```

Key launcher behaviors:
- Assigns each rank's GPU via `CUDA_VISIBLE_DEVICES` (using GPU UUIDs when `nvidia-smi` is available) so P2P discovery works cleanly; set `LFDTD_HALO_P2P=0` to isolate each rank to its own GPU.
- Automatically binds NUMA affinity using each GPU's sysfs `local_cpulist` when available.
- Set `LFDTD_LAUNCH_WAIT=1` to block until all ranks finish (controlled by `LFDTD_LAUNCH_TIMEOUT`, default `3600` seconds).
- Default threads per rank is `8` (configurable via `LFDTD_THREADS` or the optional `[THREADS]` argument).

## Distributed environment variables

Ranks read their topology from `ExecutionConfig` environment variables (`LFDTD_` prefix, `__` nesting):

| Variable | Description |
|---|---|
| `LFDTD_DISTRIBUTED__RANK` / `__WORLD` | Global rank index and total rank count |
| `LFDTD_DISTRIBUTED__MASTER` | Rank 0 rendezvous `host:port` |
| `LFDTD_DISTRIBUTED__HOST` / `__BIND_HOST` | Reachable node address and local bind address |
| `LFDTD_DISTRIBUTED__COMM_TOKEN_FILE` | Shared `0600` authentication token file |
| `LFDTD_BACKEND` | Default backend (`cpu` or `gpu`; CLI `--backend` takes precedence) |

## Multi-node setup & network trust

1. Generate one shared `0600` token file (`umask 077 && head -c 32 /dev/urandom | base64 > comm.token`) and copy it to every node (`LFDTD_COMM_TOKEN_FILE`). Single-node runs generate `JOBDIR/comm.token` automatically.
2. Choose rank 0's host IP and an open port as `MASTER`.
3. Run `scripts/launch_multi_gpu.sh` on each node with its local GPU list and starting `RANK0` offset (for example, `0` on node 0 and `4` on node 1 for 4 GPUs per node), using the same `WORLD` and `MASTER`.
4. Wait for completion (`LFDTD_LAUNCH_WAIT=1` or inspect `rank*.rc`); final results are written to rank 0's `--out` directory.

**Network trust boundary:** Non-loopback bindings require a `0600` token file. Each TCP stream authenticates with an HMAC handshake bound to rank, role, stream index, and nonces, then exchanges raw halo buffers at full speed without per-step encryption. Run multi-node jobs only on trusted cluster networks.
