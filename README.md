# raft-mars

## 1. 概述

[rapidsai/raft](https://github.com/rapidsai/raft)（RAPIDS open-source GPU 算法库）是
RAPIDS 生态的共享算法基座：提供 GPU 加速的线性代数（linalg）、统计（stats）、随机数
（random/philox）、谱算法（spectral partition）、稀疏算法（sparse solver/convert）、
标签传播（label）、矩阵运算（matrix）与核心基础设施（handle/device_resources/mdspan），
是 cuML/CuGraph 等上层库的算法层依赖。本仓库为 raft **26.12.00** 到 Mars HTHPCC 平台的
源码移植：C++ 头文件主体与 Cython Python 绑定层保持上游源码（17 项可审计手术 +
构建编排层平台适配），`import raft`/`import pylibraft` 命名空间与 API 使用方式不变。

> 上游源：[rapidsai/raft](https://github.com/rapidsai/raft)（Apache-2.0）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 26.12.00 | 基线移植：header-only 算法面全量 + libraft.so 运行时库 + pylibraft 7 扩展 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**（与上游 26.12.00 API 面对齐）：

- `pylibraft`：`eigsh`（lanczos 本征求解）、`rmat`（随机矩阵生成）、`device_ndarray`、
  `Handle`/`Stream`/`DeviceResources`（单卡）、mdspan 视图族、输出转换（torch/cupy/CAI）
- C++ 算法面（header-only，14 模块 420 头全量）：linalg（add/unary_op/eltwise/norm/
  gemm/gemv/map_then_reduce/tsvd 等）、stats（mean/sum/stddev/histogram/metrics 族）、
  random（philox rng/rng_state/rng_device/rmat）、spectral（partition/
  modularity_maximization）、sparse（convert/op/solver/mst/linalg）、label、matrix、
  solver 运行时（lanczos_svds/randomized_svds，libraft.so）
- 下游消费面门控实证：cugraph 单卡（M2）20 头消费组合 + cuml 首批 52 头消费组合
  htcc 编译 0 错误
- 内存基座：rmm 内存资源族（经 [rmm-mars](https://github.com/mzyuan-metax/rmm-mars)）

**不支持 / 已知限制**（详见 [COVERAGE.md](COVERAGE.md) §4 与
[mars/reports/](mars/reports/) 清单）：

- `pylibraft.svds`（randomized/lanczos）——hcsparseSpMM 转置乘（transa=T）平台不支持；
  替代：`eigsh`（对称）/ scipy CPU
- raft-dask（分布式）——依赖不可得 + 多卡语义
- raft/comms/**（NCCL/UCX 多卡通信）、device_resources_snmg——平台能力缺口（头惰性安装）
- gtest C++ 单测与 benchmarks——非交付面

## 3. 功能

- GPU 特征值/奇异值求解（lanczos 族）、稀疏本征求解入口
- 大规模随机矩阵生成（R-MAT，图算法基准负载基座）
- GPU 统计原语（mean/sum/stddev/histogram/聚类指标族）与线性代数原语族
- philox 随机数引擎（rng/rng_device，图/聚类算法的随机基座）
- 谱图划分与模块化优化（spectral，cugraph 消费面）
- 稀疏矩阵转换/排序/过滤/最小生成树（sparse，cugraph/cuml 消费面）
- 统一 handle/resources/mdspan 基础设施（上层库集成基座）

**测试覆盖**（项目有什么测什么）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 算法模块 13/14 支持（comms 门控）；数值双轨 72 项通过（pytest 53 + harness 9 + verify 10，唯一 FAIL=svds 诚实缺口） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | Python API 面 100%（52/52 函数 + 10/10 类 + 2/2 常量 + 24/24 模块，introspection diff=0）；运行时功能门控 1/5 算法入口（svds） | [api-coverage.md](mars/reports/api-coverage.md) |

> 支持/不支持清单与逐项原因见 `mars/reports/` 清单文件；逐项数据与方法见
> [AGENTS.md](AGENTS.md) §6 与 [COVERAGE.md](COVERAGE.md)。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境构建并验证 raft-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：Mars GPU 空闲（ht-smi Process 段）、HTHPCC SDK 在位（/opt/hpcc）；
2. 获取源码：git clone https://github.com/mzyuan-metax/raft-mars.git（tag v26.12.00）；
3. 前置依赖：安装 rmm-mars wheel（内存基座，见 mars/DEPS.md 与 mars/scripts/install_deps.sh）；
4. 编译：bash mars/scripts/build_raft.sh（真机 cu-bridge 构建链，产出 dist/ wheel）；
5. 安装并验证：pip install dist/raft-*.whl，运行 mars/tests/verify_raft.py 与
   上游 pytest 套件（mars/tests/gpu_phase_raft.sh 一键三阶段），报告通过数。
```

## 5. 编译

前置条件：Mars HTHPCC 构建环境（SDK 头/库 + CUDA 兼容桥接头文件链）、g++（C++20）、
Python 3.12 隔离 venv；rmm-mars wheel 与第三方头文件依赖见
[AGENTS.md](AGENTS.md) §4 与 [mars/DEPS.md](mars/DEPS.md)。

```bash
bash mars/scripts/build_raft.sh    # 产出 dist/raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
```

完整构建环境、include 栈顺序、17 项手术清单与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
bash mars/tests/gpu_phase_raft.sh   # 三阶段：C++ 数值 harness + verify 双轨 + 上游 pytest
```

测试条件：Mars GPU 空闲卡（`ht-smi` 查 Process 段；外部负载时排队）、隔离 venv
（rmm/cupy/numpy/pytest 离线轮子）、SDK 库路径在 `LD_LIBRARY_PATH`。逐项验证数据见
[AGENTS.md](AGENTS.md) §6 与 [COVERAGE.md](COVERAGE.md) §6。

## 7. 运行（Demo）

```python
import numpy as np
from cupyx.scipy import sparse          # cupy-mars 稀疏接口（测试环境）
from pylibraft.sparse.linalg import eigsh
from pylibraft.random import rmat_rectangular_generator

# 1) 稀疏对称矩阵 top-k 特征值（lanczos）
D = (np.random.default_rng(0).standard_normal((2000, 2000)) *
     (np.random.random((2000, 2000)) < 0.02)).astype(np.float32)
D = (D + D.T) / 2
w, v = eigsh(sparse.csr_matrix(D), k=5, which="LM")

# 2) R-MAT 随机矩阵（图基准负载）
out = rmat_rectangular_generator(scale=4, num_rows=1000, num_cols=1000,
                                 a=0.6, b=0.2, c=0.1, d=0.1, seed=42)
```

- Demo 案例：`mars/tests/verify_raft.py`（rmat/device_ndarray/Handle/Stream/eigsh 双轨）
- 模型：无（算法库——demo=算法入口调用）
- 算子性能：性能基准属上游 benchmarks 范畴（非交付面，见 COVERAGE.md §4#7）

## 8. Requirements

**硬件**：Mars GPU（单卡即可；多卡通信不在本移植范围）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
[AGENTS.md](AGENTS.md) §1）；Mars GPU 驱动在位。

**关键依赖**（完整精确版本见 [mars/DEPS.md](mars/DEPS.md)，安装见
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| [rmm-mars](https://github.com/mzyuan-metax/rmm-mars) | 26.12.00 | 内存基座（头 + librmm + cuda.bindings 替身层）——硬依赖 |
| [cupy-mars](https://github.com/mzyuan-metax/cupy-mars) | 14.3.0 | 测试依赖（GPU 数组/稀疏接口与数值对拍） |
| numpy | ≥2.0 | 运行依赖 |
| Cython | ≥3.0 | 构建依赖（.pyx → 扩展） |

## 9. Release 情况

各版本以 tag 发布（`v26.12.00`，与上游同名），预编译 wheel 见附件；见
[Releases](../../releases) 页。预编译 wheel：
`raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（cp312 / Linux x86_64；本地版本段以 `_` 分隔——pip wheel 文件名解析约束，PEP 440
归一化等价，见 AGENTS.md §5）。许可：Apache-2.0（上游 LICENSE 保留）；引用见上游
仓库 bibtex（docs/ 内）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
