# Lightening FDTD（中文导览）

[English](README.md) · [快速上手](docs/quickstart.md) · [配置参考](docs/schema.md) · [GPU 与多卡](docs/multi-gpu.md) · [边界与限制](docs/limits.md)

**面向集成光路（PIC）的 GPU 加速自托管三维 FDTD 求解器。**

> 完整英文文档见 [`README.md`](README.md) 与 [`docs/`](docs/quickstart.md)。

## 简介

Lightening FDTD 可将 GDSII 版图直接转化为宽带 S 参数，核心采用非均匀三维 FDTD 引擎，支持 CFS-PML 边界、Lorentz/Drude 材料色散与波导端口模式分解。

你既可以在本机通过命令行或 Python SDK 直接读写本地文件运行，也可以在实验室/集群 GPU 节点部署内置的算力服务与浏览器界面。整套引擎、服务端、CLI 与 Web UI 均以 Apache-2.0 协议开源。

## 快速开始

### 1. 安装

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD
pip install .                  # 核心 CLI、Python SDK 与 CPU 引擎
```

按需安装可选组件：

```bash
pip install ".[gpu]"           # NVIDIA CUDA 12/13 运行时
pip install ".[server]"        # 算力服务端与 Web UI
pip install ".[viz]"           # matplotlib 绘图
pip install ".[all]"           # 安装全部组件
```

### 2. 验证环境（CPU 约 15 秒）

```bash
lfdtd doctor --selftest
```

或运行最小直波导示例：

```bash
cd examples/straight_waveguide
python run.py
```

### 3. 仿真你的 GDS 版图

**本地模式**（直接读写本地文件，无需启动服务）：

```bash
lfdtd inspect device.gds
lfdtd scaffold device.gds -o spec.json --res 20
lfdtd validate spec.json
lfdtd run spec.json --out runs
lfdtd results runs --export    # 导出 Touchstone .sNp 与 CSV
```

**远端 GPU 服务模式**（使用同一份配置文件提交到算力节点）：

```bash
# 在算力节点启动服务：
pip install ".[server,gpu]"
lfdtd serve --host 0.0.0.0 --token-file ./token --web

# 在本机提交并等待结果：
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs wait <job_id> --server http://node:8765 --token-file ./token
```

### 4. 交互式 Web 界面

如果更习惯可视化操作，可以直接启动内置浏览器界面：

```bash
pip install ".[server]"
lfdtd serve --web              # 监听 http://127.0.0.1:8765 并在终端打印一次性访问令牌
```

1. 在浏览器打开 `http://127.0.0.1:8765`，粘贴终端打印的访问令牌即可进入；
2. 在**起始页**直接拖入 `.gds` 版图文件（或点击打开最近作业）；
3. 在**建模与运行**页自由切换 2D / 3D / 截面视图，调整波段、网格精度与端口设置，点击**开始运行**；
4. 实时查看逐端口进度，完成后进入**结果与诊断**页查看交互式 S 参数曲线、S 矩阵、场图切片，并一键导出 Touchstone `.sNp` 与 CSV。顶栏右上角可随时切换中/英文与深浅色主题。

如果在远端 GPU 机器上使用，只需在远端启动 `lfdtd serve --web` 并通过 `ssh -L 8765:127.0.0.1:8765 user@gpu-node` 转发端口到本地浏览器即可；详见 [Web UI 指南](docs/web.md) 与 [客户端–服务端指南](docs/client-server.md)。

Python SDK 示例与完整命令行演练见 [快速上手指南](docs/quickstart.md)。

## 内置示例

- [`examples/straight_waveguide`](examples/straight_waveguide/README.md) — 轻量级 CPU 端到端直波导示例（`python run.py`）
- 6 个可直接运行的典型光子器件配置（`examples/<device>/spec.json`），附带 GDS 版图与内置色散材料库 `builtin:palik_v1`：
  `crossing`（波导交叉）、`dc`（定向耦合器）、`mmi`（多模干涉器）、`mode`（模式转换器）、`psr`（偏振分束旋转器）、`ring`（微环谐振腔）。

```bash
lfdtd run examples/ring/spec.json --backend gpu --out runs_ring
```

## 核心特性

- **集成光路物理建模**：非均匀分段网格、CFS-PML、任意 Lorentz/Drude 色散极点、亚像素平均、波导端口模式求解（TE/TM、高阶模、共形映射弯曲端口）、高斯光束激励、闭合通量盒能量守恒检验、时域探针与谐波反演（提取 Q 值与谐振频率），支持 `float32` / `float64`。
- **多硬件原生加速**：内置 CUDA C++ 后端，支持 NVIDIA GPU（CUDA 12/13）与阿里巴巴 PPU（`PPU-ZW810E`），支持单机多卡及多机区域分解，同时提供 numba CPU 后端。
- **本地与自托管双形态**：支持本机直跑 CLI / Python SDK，也可一键部署带内容寻址上传、SSE 实时进度流与作业调度的自托管算力服务。
- **交互式 Web 界面**：在浏览器中拖入 GDS 版图即可查看 2D / 3D / 截面视图、配置端口与网格、发起仿真并交互查看 S 参数曲线与场图切片，可完全离线使用。
- **脚本与 Agent 友好**：9 个结构清晰的 CLI 子命令（`inspect`、`scaffold`、`validate`、`run`、`jobs`、`results`、`schema`、`doctor`、`serve`），支持 `--json` 输出、确定性退出码、带修复建议的结构化错误及同构 Python SDK。
- **原生中英双语**：CLI、SDK、REST API 与 Web UI 全链路支持英文与简体中文切换（`--lang` / `LFDTD_LANG` / `Accept-Language` / 顶栏选择器），并可通过放入 JSON 语言包扩展新语种。

## 文档导航

| 文档 | 内容 |
|---|---|
| [Quickstart](docs/quickstart.md) | 安装选项、本地与远端上手教程、Python SDK |
| [Configuration Schema](docs/schema.md) | `SimulationSpec` / `ExecutionConfig` / `KernelConfig` 与结果文件参考 |
| [GPU & Multi-GPU](docs/multi-gpu.md) | NVIDIA CUDA、阿里 PPU、多卡启动器与多机部署 |
| [Client–Server & API](docs/client-server.md) | 算力服务部署、鉴权配置与 REST API 说明 |
| [Web UI](docs/web.md) | 浏览器操作流程、视图说明、语言切换与安全边界 |
| [Errors & Exit Codes](docs/errors.md) | 错误结构、退出码与错误码速查 |
| [Internationalization](docs/i18n.md) | 语言切换优先级与新增语言包说明 |
| [Limitations](docs/limits.md) | 建模假设、数值权衡与已知适用边界 |

## 关键建模边界

每个端口仅追踪一支模式；版图多边形须无内孔，且叠层 z 区间不能重叠。内置材料库 `builtin:palik_v1` 提供常见硅光材料的拟合 Lorentz 色散参数，面向具体工艺线流片评估时请使用自备工艺材料拟合 JSON。将仿真曲线用于设计决策前，请先阅读 [边界与限制](docs/limits.md)。

## 许可证

采用 [Apache License 2.0](LICENSE) 开源许可协议。
