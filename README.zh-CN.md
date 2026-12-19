# Lightening FDTD（中文导览）

[English](README.md) · [快速上手](docs/quickstart.md) · [配置契约](docs/schema.md) · [边界与限制](docs/limits.md)

**开放、自托管、GPU 加速的集成光路（PIC）三维 FDTD 引擎。**

> 主文档为英文（[`README.md`](README.md)）；本页是中文导览，核心文档位于 [`docs/`](docs/quickstart.md)。

## 为什么选择 Lightening FDTD

Lightening FDTD 把 GDS 版图变成 S 参数：非均匀三维 FDTD 内核（CFS-PML、任意
Lorentz/Drude 色散极点、端口模式分解），数据全程留在你自己的硬件上——轻量客户端
本地无服务直跑；同一份 spec 也可提交到自托管算力服务（REST API、实时进度流、浏览器
UI）。引擎、服务、CLI、Web UI 全栈 Apache-2.0，零按次云计费。

## 30 秒快速上手

从源码安装（尚未发布到 PyPI）：

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD
pip install .                        # 轻客户端：无需 GPU、无需服务
lfdtd doctor --selftest              # 微型合成直波导，CPU 端到端自检
```

运行内置开源示例（合成材料，零外部数据）：

```bash
cd examples/straight_waveguide
python run.py                        # GDS -> spec -> CPU FDTD -> S 参数
```

另有 6 个真实光子器件示例（crossing / dc / mmi / mode / psr / ring），均为
`lightening_fdtd.spec/1` 并附 GDS 与 `builtin:palik_v1` 材料库：
`lfdtd run examples/ring/spec.json --backend gpu`。

自己的器件，本地无服务模式（默认一等体验）：

```bash
lfdtd scaffold device.gds -o spec.json --res 20
lfdtd validate spec.json
lfdtd run spec.json --out runs
lfdtd results runs --export          # Touchstone .sNp + CSV
```

集群算力服务模式（同一份 spec，远端计算）：

```bash
# 算力节点（在源码目录中）：
pip install ".[server,gpu]"
lfdtd serve --host 0.0.0.0 --token-file ./token --web   # 令牌文件必须 0600
# 本机：
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs wait <job_id> --server http://node:8765 --token-file ./token
```

Python SDK 同构接口与完整 API 契约见 [Quickstart](docs/quickstart.md) 与
[Client–server](docs/client-server.md)。

## 核心特性

- **物理**：非均匀分段网格、CFS-PML、任意 Lorentz/Drude 极点、亚像素平均、端口模式
  求解（TE/TM、高阶模、共形映射弯曲截面）、高斯光束源、通量盒能量守恒、时域探针 +
  谐波反演（Q/谐振）、`float32`/`float64` 双精度档。
- **原生 GPU 加速**：CUDA C++ 后端，支持 NVIDIA GPU（CUDA 12/13）与阿里巴巴 PPU
  （`PPU-ZW810E`），多 GPU 区域分解；处处可回退 CPU（numba）。
- **双模式**：本地无服务直跑（直接读写本地文件，零 FastAPI 依赖）与自托管算力服务
  （REST 端点、内容寻址资产、SSE 进度、幂等提交、进程组取消、重启对账）。
- **Agent 原生接口**：9 个正交 CLI 动词（`inspect`、`scaffold`、`validate`、`run`、
  `jobs`、`results`、`schema`、`doctor`、`serve`）+ 全局 `--json` + 确定性退出码 +
  结构化错误（`suggested_fix`）+ 同构 Python SDK。
- **原生多语言**：CLI / SDK / REST / Web UI 全链路中英双语（`--lang` / `LFDTD_LANG` /
  `Accept-Language` / 顶栏切换器）；机器契约与语言无关，新增语种只需投放一个 JSON
  语言包。见 [i18n](docs/i18n.md)。
- **Web UI**：拖入 GDS、2D/3D/截面视图、实时 S 参数与场切片——原生 JS、无 CDN、可离线。
- **安全**：用户输入零 `pickle`、类型化安全通信帧 + HMAC 握手、回环随机令牌 / 集群
  强制 `0600` 令牌文件、路径穿越防护。
- **验证**：解析解物理测试（Fresnel/TMM 守恒、Yee 色散、平板波导模式、Mie 散射）、
  干净 wheel CI 烟测。

## 文档

| 页面 | 内容 |
|---|---|
| [Quickstart](docs/quickstart.md) | 安装变体、本地/集群演练、SDK |
| [Schema](docs/schema.md) | 三层配置、单位约定、结果文件 |
| [Client–server](docs/client-server.md) | REST 契约、资产、作业生命周期、鉴权 |
| [Errors](docs/errors.md) | 错误体、码段、退出码 |
| [i18n](docs/i18n.md) | 双语输出、语言解析优先级、零改代码扩语种 |
| [Limitations](docs/limits.md) | 诚实的边界与替代做法 |
| [Web UI](docs/web.md) | 页面、浏览器鉴权、安全边界 |
| [Multi-GPU](docs/multi-gpu.md) | 启动器、分布式环境契约、信任边界 |

## 限制

一个端口只承载一支模式；几何必须无孔、叠层 z 区间不重叠。内置材料库为
`builtin:palik_v1`（常用光子学材料的拟合 Lorentz 极点库）——工艺相关材料请自带
文献拟合 JSON。信任曲线前请先读 [Limitations](docs/limits.md)。

## 许可证

[Apache License 2.0](LICENSE)——含显式专利授权，学术与商用均友好。