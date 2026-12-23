# COVERAGE — raft-mars 覆盖率文档

> 基线：RAPIDS raft **26.12.00**（上游 tag v26.12.00，commit 0d409cd）→ Mars HTHPCC 平台移植。
> 本文档为定量覆盖率清单（与 AGENTS.md §7 定性已知限制衔接；README「功能」节总结与本文一致）。
> 覆盖率统计脚本化：`mars/tests/dump_api_surface_raft.py`（introspection 对拍上游 surface，
> 机器可读 JSON + 人读表）；算子/算法清单见 `mars/reports/ops-coverage.md`、
> 函数 API 清单见 `mars/reports/api-coverage.md`。

## 1. 移植路线与覆盖率口径

- **C++ 头文件面（raft::raft INTERFACE 库，header-only 主体）**：上游源码 17 项手术
  （S1–S17，`mars/scripts/apply_mars_patches.sh` 幂等落盘，逐项 MARS-PATCH-Sn 标记可审计/
  回退）+ 构建编排层适配（CUDA 兼容运行时头文件链 + staged CCCL 3.6 真头 + fa-cudir
  thrust/cub 命名空间兼容层 + `-DCUDA_VERSION=12020`）。**420 源码头文件全量安装入 wheel**
  （含 comms 8 惰性头 + SNMG 头——惰性=环境无 nccl.h/ucx，include 即失败，与不安装同样
  失败；全装=下游任何 include 组合零缺头风险。决策细化记录见工作区 PROGRESS.md §4.3）。
- **C++ 运行时库面（libraft.so）**：cpp/src 全量 17 源文件编译（13 编译单元，cu-bridge
  nvcc→cucc→htcc htcore1000 + g++ 主机侧 memory_pool）——体量小无需裁剪。
- **Python 绑定面**：pylibraft 7 个 .pyx Cython 全量构建；`cuda.bindings` 依赖以 rmm-mars
  **平台替身层**满足（site-packages 部署 + 仓内 shim-raft/ 留源）；libraft loader wheel
  与 pylibraft 合并为单 wheel（`raft` 分发名、`libraft/`+`pylibraft/` 双 import 命名空间，
  import 不变）。
- **raft-dask 排除**：dask/distributed 离线不可得 + 分布式多卡语义=运行时死路（§4#2）。
- **API 覆盖率口径**：pylibraft 公开 API 面（模块×类×函数×常量）支持数 / 上游总数。
  Python/Cython 源码零删改 → **API 面支持率 = 100%**（introspection diff=0）；
  功能级平台门控见 §4。
- **算子/算法覆盖率口径**：算法模块（14 子目录）× 编译验证面 × 运行时数值面三层，
  逐项状态 vs 上游全集（mars/reports/ops-coverage.md §1 明细表）。

## 2. API 覆盖率（机器可读）

| 指标 | 数值 |
|---|---|
| 上游 pylibraft 公开 API 条目（introspection + 静态枚举） | 见 coverage-data/api-surface-upstream.json |
| 移植后支持条目（installed introspection） | 见 coverage-data/api-surface-installed.json |
| **API 面支持率** | **100%**（52/52 函数 + 10/10 类 + 2/2 常量 + 24/24 模块；diff=0） |
| libraft loader 面 | 100%（3 函数 + 1 常量） |
| 其中运行时功能受平台门控的条目 | 1/5 算法入口（`svds`——API 在、调用链完整、hcsparseSpMM TN 墙，§4#1） |
| C++ 头文件面普查 | 420 文件 / ~8839 函数声明（全量安装）；raft_runtime 4 入口（编入 libraft.so） |

模块级清单（24 模块）：见 `mars/reports/api-coverage.md` §1.1。

## 3. 算子/算法覆盖率（vs 上游全集）

### 3.1 算法模块（14 子目录，420 头文件）

| 模块 | 状态 | 验证层 |
|---|---|---|
| core（handle/device_resources/mdspan 族/interruptible） | ✅ | 编译（D1/D2）+ 数值（verify：device_ndarray/Handle/Stream） |
| util（cudart_utils/cuda_utils/device_atomics/integer_utils/kernel_launch/...） | ✅ | 编译（D1–D3；S1/S2/S3/S11/S12 手术面） |
| linalg（add/unary_op/eltwise/norm/gemm/gemv/map_then_reduce/tsvd/...，22 头） | ✅ | 编译（D3 18 头）+ 数值（harness：add 位级一致）；gemm/gemv=hcBLAS 编译面 |
| stats（mean/sum/stddev/histogram/metrics 族，16 头） | ✅ | 编译（D3 10 头；S16 warp64 手术）+ 数值（harness 4 项：mean/sum/stddev/histogram） |
| random（rng/rng_state/rng_device/rmat，S14 自包含 Philox） | ✅ | 编译（D2/D3）+ 数值（rmat 5 项 + philox 4 项 + pytest test_rmat） |
| solver 运行时（lanczos_svds/randomized_svds/lanczos_solver_int，libraft.so） | ✅*/❌ | lanczos eigsh 数值对拍 ✅（max rel 2.71e-06）；randomized_svds ❌（§4#1） |
| sparse（convert/csr·coo/op/sort·filter/solver/mst/linalg 族） | ✅*/❌ | 编译（D2/D3；S4 手术）；linalg/spmm 运行时 ❌（§4#1 同墙） |
| spectral（partition/modularity_maximization/matrix_wrappers/spectral_util） | ✅* | 编译（D2 全闭包 0 错——cuda_cub:: 经 fa-cudir 别名、zip for_each 解析期实证）；运行时=cugraph M2 集成验证 |
| label（classlabels/merge_labels） | ✅* | 编译（D3）；运行时=cuml label 消费面 |
| matrix（copy/threshold/argmax/select_warpsort/init） | ✅* | 编译（D2/D3；S2 手术面） |
| mr / pmr（cuda::mr 绑定层） | ✅ | 编译（D1/D3——staged CCCL 真伞形头覆盖）；运行时=rmm-mars（已独立交付） |
| common（bitmap/bitset/容器工具） | ✅* | 编译（D2/D3） |
| **comms（std_comms/mpi_comms）** | ❌ | NCCL+UCX+ucxx 硬依赖（§4#3）；头惰性安装、功能门控 |

`*` = 编译面验证（htcc 0 错）；运行时数值验证属下游消费面（cugraph/cuml）或 §4 缺口。

### 3.2 下游需求面门控（本移植的锚点需求）

| 下游 | 需求面 | 门控结果 |
|---|---|---|
| cugraph M2（单卡 Route A；198 文件用 raft） | core/util/random/spectral/sparse/solver 20 头消费组合 | **spike D2：htcc 0 errors——libcugraph sg 子集门控钥匙在位** |
| cuml 首批（kmeans/dbscan/kNN/metrics/linear_model/decomposition/preprocessing；175 文件用 raft） | core/util/label/linalg/stats/random/sparse/matrix 52 头消费组合 | **spike D3：htcc 0 errors**；decomposition 的 TSDA/svds 路径运行时受 §4#1 累，其余模块不受累 |

### 3.3 运行时库（libraft.so）

| 项 | 数值 |
|---|---|
| 编译单元 | 13/13（cu-bridge htcore1000 + g++）；libraft.so 5,964,264 bytes |
| 链接 | hcBLAS×13 + hcBLASLt×13 + hcSolver×24 + hcSPARSE×13 + librmm（undefined 实证全解析） |
| 功能入口 | lanczos_svds（✅ eigsh 数值）/ rmat×4（✅）/ randomized_svds（❌ §4#1）/ memory_pool（✅ 编译+链接） |

## 4. 不支持清单（逐项：特性 + 原因 + 替代路径）

| # | 不支持特性 | 原因分类 | 详情 | 替代路径 |
|---|---|---|---|---|
| 1 | `pylibraft.sparse.linalg.svds`（randomized+lanczos，f32/f64 全组合）与 raft sparse/linalg/spmm 运行时 | 平台能力缺口（hcsparseSpMM） | 真机探针实证（`mars/tests/probe_spmm_direct.cpp`）：hcsparseSpMM transa=T（TN/TT）全算法 status=10 NOT_SUPPORTED；NN/NT 正常。svds 正交化需 A^T 乘积 → 全挡。CSC 绕行设备侧 ATU trap=死路。**eigsh 不受累**（对称仅 NN：f32 1.11e-03 / f64 4.50e-15 ✅）。cugraph M2 不受累（无 spmm 消费）；cuml 首批仅 decomposition 的 svds 路径受累 | eigsh（对称本征求解 ✅）；scipy.sparse.linalg.svds（CPU）；cupyx SVD |
| 2 | raft-dask（分布式 API 全家） | 依赖死路 + 范围外 | dask/distributed 离线不可得；分布式多卡语义=运行时死路 | 单卡 pylibraft API（全量） |
| 3 | raft/comms/**（std_comms/mpi_comms 多卡通信实现） | 平台能力缺口（NCCL/UCX/ucxx） | 硬依赖不可移植；仅多卡 MTMG 特性消费。头惰性安装（wheel 8 头，不编译）；cugraph 单卡零消费（core/comms.hpp 抽象接口 NCCL-free，D2 实证） | 单卡 API；未来多卡工作线（NCCL 等价层） |
| 4 | device_resources_snmg（SNMG 多卡资源） | 平台能力缺口（同 #3 墙） | 头安装、功能门控；单卡范围外 | device_resources（单卡主入口 ✅） |
| 5 | 多卡通信语义（allreduce/broadcast 族） | 平台能力缺口 | 同 #3；HCCL 等价层属平台工作线 | torch.distributed/HCCL 编排式等价（deep-ep-mars 先例模式） |
| 6 | gtest C++ 单测（BUILD_TESTS） | 范围外（非交付面） | 构建系统不移植（自定义 build 编排）；交付面=pytest+数值双轨 | pylibraft pytest 53/53 + harness 9/9 + verify 10/11 |
| 7 | benchmarks（上游基准套件） | 范围外 | 性能基准非功能交付面 | — |
| 8 | spectral 运行时数值（partition/modularity） | 验证分层（非缺口） | D2 解析期 0 错全闭包；运行时实例化=cugraph M2 集成验证范畴 | cugraph M2 集成验证 |
| 9 | ldg 只读缓存提示（S3 副作用） | 性能项（非功能缺口） | 91 函数体 C++ 重生成（asm 墙），值语义逐位等价；只读缓存提示丢失 | 无（性能微损，记录在案） |

## 5. 构建依赖覆盖率（第三方，非 raft 本体）

| 依赖 | 上游钉死版本 | 移植处置 |
|---|---|---|
| rmm | 26.12.*（头 + librmm） | **[rmm-mars](https://github.com/mzyuan-metax/rmm-mars) wheel**（26.12.00，已独立交付验证）——头 + librmm.so + cuda.bindings 替身层 |
| CCCL（libcudacxx：cuda/std、cuda/stream、cuda/iterator、cuda/memory_resource） | 3.6.0（commit 084c5e66，versions.json 钉定=rmm 同款树） | staged 真头 + `mars/scripts/patch_cccl_walls.py` 墙补丁库（cudf-port2 复用：address_space/bfind/ptx_isa/integral/f128/assert/atomic/p12 等 15 族） |
| thrust / cub | rapids-cmake 钉定 | **fa-cudir 兼容层**（`thrust/system/hc/config.h`：`namespace cuda = hc` / `namespace cuda_cub = hc_cub` → raft 4 处消费点解析到 SDK hcThrust/hcCUB；S5/S6/S7 定界为结构无需，D2/D3 实证） |
| rapids-logger | 0.3.0 | 头 vendor（logger_macros.hpp 生成段） |
| spdlog | 1.14.1（rapids-logger 钉死） | 头 vendor |
| CUDA 数学库（cublas/cublasLt/curand/cusolverDn/cusolverSp/cusparse） | — | **fa-cudir 桥 100% 覆盖**（raft 真实 CUDA API 169 个 → 桥 #define 167 + raft 自有包装 2；SDK 符号 nm -D 实证：hcblas/hcblasLt/hcrand/hcsolver/hcsolverSp/hcsparse 全族） |
| NCCL / UCX / ucxx | — | 不 vendor（comms/** 门控，§4#3） |
| cuco | — | **无依赖**（grep 零命中——cuco 手术包与本仓无关） |
| cuda-bindings | >=13.0.2,<14.0 | **rmm-mars 替身层替代**（site-packages 部署 + cyruntime.pxd 扩展版） |
| numpy / Cython / pytest | >=1.24 / >=3.0 / — | 运行/构建依赖保留（2.2.6 / 3.3.2 / 9.2.0 实证） |
| rapids-cmake / CPM / CMake 4.x | — | **不移植**（自定义 `mars/scripts/build_raft.sh` 直编 + 手工装 wheel） |

## 6. 验证数据（双轨，真卡 Mars GPU）

### 6.1 上游 pytest 套件（pylibraft 自带，真卡 gpu-run.sh 排队）——**53 passed / 0 failed**

test_handle / test_random / test_device_ndarray / test_config / test_version /
test_mdspan_serializer / test_z_interruptible / test_cai_wrapper 等全通过。
诚实门控排除 2 文件：test_sparse.py（scipy 依赖 + svds SpMM 墙）、test_doctests.py
（scipy 依赖）——非移植缺陷。

### 6.2 C++ 数值 harness（test_raft_prims，vs CPU 参考）——**9 PASS / 0 FAIL**

| 项 | 结果 |
|---|---|
| linalg add + addScalar | 位级一致（diff=0） |
| stats mean / sum / stddev | 3.345e-09 / 1.713e-06 / 4.479e-08 |
| stats histogram gmem（S16 `__match_any_sync` warp64 路径） | 131072 计数 0 失配 |
| random philox uniform（S14 自包含实现） | 确定性 0 失配 / 均匀均值 2.959e-04 / 值域 0 出界 / 种子敏感 |

### 6.3 verify_raft.py 双轨（真卡）——**10 PASS / 1 FAIL**（唯一 FAIL=svds，§4#1 诚实缺口）

| 项 | 结果 |
|---|---|
| rmat（值域×2 / 确定性 / 种子敏感 / 非零覆盖 12730 唯一行） | 5 PASS |
| device_ndarray 往返 / Handle 构造 / Stream 创建+同步 | 3 PASS |
| lanczos eigsh vs numpy eigh（特征值 max rel=2.71e-06 < 1e-2；残差 7.95e-07 < 1e-3） | 2 PASS |
| svds randomized vs numpy svd | 1 FAIL（hcsparseSpMM TN status=10，§4#1） |

### 6.4 编译 spike（spike_include.sh，真机 htcc + g++，CPU 限核）——**5/5 OK，0 errors**

| 案 | 内容 | 结果 |
|---|---|---|
| H1 | device_resources.hpp 单卡主入口（host g++） | OK |
| H2 | cugraph host 消费面（handle/device_span/host_span/comms/copy/error/cudart_utils/integer_utils/rng_state） | OK |
| D1 | 最小 raft 内核消费（handle+linalg，device htcc） | OK（6 warnings=deprecation） |
| D2 | **cugraph 198 文件消费面**（20 头：core×6+util×3+random×3+spectral×2+sparse×3+solver×1） | OK（12 warnings）——**libcugraph sg 子集门控钥匙** |
| D3 | **cuml 首批消费面**（52 头：core×8+util×4+label×2+linalg×18+stats×10+random×1+sparse×6+matrix×2） | OK（18 warnings） |

### 6.5 边界探针（svds/SpMM 定界，真卡）

| 探针 | 结果 |
|---|---|
| probe_spmm_direct（hcsparseSpMM 能力边界） | NN✓ / NT✓ / **TN✗(10) / TT✗(10)**（全算法一致）；CSC 绕行=API 通 + 设备 ATU trap（死路） |
| probe_svds_boundary（dtype×solver 矩阵） | svds 4/4 FAIL（同墙）；eigsh f32 1.11e-03 / f64 4.50e-15 OK |
| probe_spmm（cupy-mars 稀疏乘路径交叉验证） | SpMM NN f32 6.29e-08 / f64 1.17e-16 OK |

### 6.6 stderr 零 HCR

gpu_verify_final.log / gpu_rerun2.log / gpu_phaseC.log 三主日志 **HCR/ht_trap/xnack 零命中**
（svds FAIL 的 stderr 为 raft 自身 cuSparse 错误报告文本，非设备 trap）。

### 6.7 安装链（pip 实测）

rmm-mars wheel → cupy-mars wheel（测试依赖）→ raft wheel 全成功；`import libraft` /
`import pylibraft` 探针通过；wheel：`raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-
linux_x86_64.whl`（2,768,469 bytes，497 records，sha256 `f71d3d82…fbb2e` 全值见 AGENTS.md §6）。

## 7. 统计方法复现

```bash
# API surface dump（机器可读 JSON，installed + upstream 对拍）
~/venv-raft/bin/python mars/tests/dump_api_surface_raft.py <out_dir>
# C++ 普查（头文件数/函数声明数）内嵌于同一脚本（cpp_census 段）
```
