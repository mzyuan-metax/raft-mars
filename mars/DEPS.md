# DEPS — raft-mars 依赖清单（C++/混合项目）

> 单一事实源：依赖 + 精确版本 + 说明。安装脚本：`mars/scripts/install_deps.sh`
> （离线感知：真卡机 `pip install --no-index --find-links <wheelhouse>`）。
> 上游已有依赖清单（dependencies.yaml / pyproject.toml / CMake）保留在原位
> （源码原始结构）；本文件只列本项目移植口径的实际依赖。

## 1. 硬依赖（运行时必需）

| 依赖 | 版本 | 形态 | 说明 |
|---|---|---|---|
| rmm（[rmm-mars](https://github.com/mzyuan-metax/rmm-mars)） | 26.12.00+rmm26.12.00_hpcc3.10.2.6 | wheel（`rmm-26.12.00+rmm26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`） | 内存基座：头（cpp/include）+ librmm.so + cuda.bindings 平台替身层（site-packages 部署）。raft 全消费面（device_uvector/device_scalar/mdspan/mr 绑定） |
| HTHPCC SDK | 3.10.2.6 | 系统安装（`/opt/hpcc`） | htcc/cucc + hcBLAS/hcBLASLt/hcrand/hcsolver/hcsolverSp/hcSPARSE/hcThrust/hcCUB + hc_runtime（libraft.so 链接面：hcBLAS×13/hcBLASLt×13/hcSolver×24/hcSPARSE×13 符号实证） |
| CUDA 兼容桥（cu-bridge） | fa-cudir（构建环境资产） | `$HOME/fa-cudir` | nvcc→cucc→htcc 编译链 + CUDA API #define 映射（169 API 覆盖 167+2 自有包装=零缺口）+ thrust/cub 命名空间兼容层（`namespace cuda = hc`/`cuda_cub = hc_cub`） |
| g++ | GCC ≥ 10（C++20） | 系统 | 主机侧编译（memory_pool.cpp + Cython 生成 C++） |
| Python | 3.12（cp312） | 系统/venv | wheel tag=cp312 |

## 2. 构建依赖（编译期）

| 依赖 | 版本 | 形态 | 说明 |
|---|---|---|---|
| CCCL（libcudacxx：cuda/std、cuda/stream、cuda/iterator、cuda/memory_resource） | 3.6.0（commit 084c5e66，上游 versions.json 钉定=rmm 同款树） | staged 真头 + `mars/scripts/patch_cccl_walls.py` 墙补丁（15 族） | cuda/* 真头；thrust/cub **不用** CCCL 树（解析到 fa-cudir 兼容层→SDK hcThrust/hcCUB） |
| rapids-logger | 0.3.0（commit 1124de61） | 头 vendor（logger_macros.hpp 生成段） | raft 日志宏 |
| spdlog | 1.14.1（rapids-logger 钉死） | 头 vendor | rapids-logger 后端 |
| Cython | 3.3.2 | pip wheel（离线） | pylibraft 7 .pyx → .so |
| numpy | 2.2.6（≥2.0,<3.0） | pip wheel（离线） | pylibraft 运行依赖 + 测试对拍 |

## 3. 测试依赖（验证期）

| 依赖 | 版本 | 形态 | 说明 |
|---|---|---|---|
| pytest | 9.2.0 | pip wheel（离线） | 上游 pylibraft pytest 套件（53 用例面） |
| cupy（[cupy-mars](https://github.com/mzyuan-metax/cupy-mars)） | 14.3.0+cupy14.3.0.hpcc3.10.2.6 | wheel（离线） | GPU 数组/稀疏接口（cupyx.scipy.sparse）——verify/pytest 的输入构造与对拍 |
| scipy | —（离线不可得） | **门控排除** | test_sparse/test_doctests 收集排除（诚实门控，AGENTS.md §7#8） |

## 4. 不移植/不依赖（决策记录）

| 项 | 处置 | 原因 |
|---|---|---|
| NCCL / UCX / ucxx | 不 vendor | raft/comms/** 门控（平台能力缺口；头惰性安装） |
| cuco | 无依赖 | grep 零命中（cuco 手术包与本仓无关——cugraph 侧自需） |
| dask / distributed | 不移植 | raft-dask 范围外（离线不可得 + 多卡语义死路） |
| rapids-cmake / CPM / CMake 4.x | 不移植 | 自定义 build_raft.sh 直编 + 手工装 wheel（rmm-mars 先例） |
| cuda-bindings（NVIDIA 官方） | rmm-mars 替身层替代 | site-packages 部署 + cyruntime.pxd 扩展版（shim-raft/ 留源） |
| gtest（BUILD_TESTS） | 不移植 | C++ 单测非交付面（交付面=pytest+数值双轨） |

## 5. 依赖安装（离线口径）

```bash
# wheelhouse = 本地 wheel 目录（rmm-mars/cupy-mars/构建工具离线轮子）
bash mars/scripts/install_deps.sh    # WHEELHOUSE=<dir> 可覆盖；--no-index --find-links
```
