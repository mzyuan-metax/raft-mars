# api-coverage — raft-mars 函数 API 覆盖率清单

> 基线：RAPIDS raft **26.12.00** → Mars HTHPCC。
> 口径：pylibraft/libraft 公开 Python API 面（introspection 对拍上游 surface dump，
> 机器可读 JSON + 人读表）+ C++ 头文件面普查（census）。
> **总结论：Python API 面支持率 100%（52/52 函数 + 10/10 类 + 2/2 常量 + 24/24 模块，
> introspection diff=0——零 API 删改）；其中运行时功能受平台门控 1/5 算法入口
> （svds，见 ops-coverage.md §3#1）。C++ 面：420 头文件全量安装（含 comms 惰性头），
> 8839 函数声明普查在案。**

## 1. Python API 覆盖率（机器可读对拍）

方法：`mars/tests/dump_api_surface_raft.py` 对**已安装 wheel**（installed introspection）
与**上游源码树**（upstream 静态枚举）分别 dump 模块×类×函数×常量面，逐名对拍。

| 指标 | 上游 | 移植后 | diff | 支持率 |
|---|---|---|---|---|
| pylibraft 类 | 10 | 10 | 0 | **100%** |
| pylibraft 函数 | 52 | 52 | 0 | **100%** |
| pylibraft 常量 | 2 | 2 | 0 | **100%** |
| pylibraft 模块 | 24 | 24 | 0 | **100%** |
| libraft（loader 面） | 3 函数 + 1 常量 | 3 函数 + 1 常量 | 0 | **100%** |

机器可读文件（入树）：
- `mars/reports/coverage-data/api-surface-installed.json`（installed introspection + C++ census）
- `mars/reports/coverage-data/api-surface-upstream.json`（上游 surface dump）

### 1.1 模块级清单（24 模块全支持）

| 模块 | 内容 | 状态 |
|---|---|---|
| `pylibraft.common.handle` | Handle / DeviceResources / DeviceResourcesSNMG（API 在；SNMG 功能门控）/ auto_sync_handle / extern | ✅* |
| `pylibraft.common.cuda` | Stream（CudaStreamProtocolObj 协议） | ✅ |
| `pylibraft.common.device_ndarray` | device_ndarray（mdspan 绑定） | ✅ |
| `pylibraft.common.mdspan` | device_matrix_view / host_matrix_view / run_roundtrip_test_for_mdspan | ✅ |
| `pylibraft.common.outputs` | auto_convert_output / convert_to_torch / convert_to_cupy / convert_to_cai_type / no_conversion / conv | ✅ |
| `pylibraft.common.ai_wrapper` / `cai_wrapper` | cai_wrapper / ai_wrapper / wrap_array | ✅ |
| `pylibraft.common.input_validation` | do_rows/cols/shapes/dtypes_match / is_c_contiguous | ✅ |
| `pylibraft.common.interruptible` | cuda_interruptible / cuda_yield / synchronize | ✅ |
| `pylibraft.config` | set_output_as / SUPPORTED_OUTPUT_TYPES | ✅ |
| `pylibraft.sparse.linalg.lanczos` | **eigsh** / lanczos_solver_config / extern | ✅（数值对拍通过） |
| `pylibraft.sparse.linalg.svds` | **svds** / extern | ✅* API 在；运行时 SpMM TN 墙（ops-coverage §3#1） |
| `pylibraft.random.rmat_rectangular_generator` | **rmat** / extern | ✅（数值对拍通过） |
| `pylibraft._version` | 版本常量（test_version 通过） | ✅ |
| `pylibraft.tests.*`（10 模块） | 上游自带测试（test_handle/test_random/test_sparse/test_device_ndarray/...） | ✅（53 passed；test_sparse/test_doctests 诚实门控排除） |

`*` = API 面支持、运行时功能平台门控（原因见 ops-coverage.md §3）。

## 2. C++ API 面普查（census）

| 指标 | 数值 | 说明 |
|---|---|---|
| raft 头文件（cpp/include/raft/） | **420 文件 / ~8839 函数声明** | 全量安装入 wheel（libraft/include/，424 records 含 4 生成头 + comms 8 惰性头 + SNMG 头） |
| raft_runtime（cpp/src） | 4 文件 / 4 函数声明 | 编入 libraft.so（lanczos_svds/randomized_svds/rmat 运行时入口） |
| 下游消费面门控 | cugraph 20 头 + cuml 52 头 spike 编译 0 错 | ops-coverage.md §1.1 |
| 编译验证 | D1（最小内核）/ D2（cugraph 面）/ D3（cuml 面）/ H1/H2（host 面）5/5 OK | spike_include.sh（htcc + g++，真机） |

## 3. 不支持清单（API 面逐项）

| # | API | 原因分类 | 详情 | 替代路径 |
|---|---|---|---|---|
| 1 | `pylibraft.sparse.linalg.svds`（运行时） | 平台能力缺口 | hcsparseSpMM transa=T 全算法 NOT_SUPPORTED（status=10 实证）；API 编译/调用链完整，到达 hcsparse 后平台拒 | eigsh（对称）/ scipy CPU / cupyx |
| 2 | `Handle(DeviceResourcesSNMG(...))`（运行时） | 平台能力缺口 | SNMG 多卡资源——依赖 comms 资源族（NCCL/UCX 墙）；API 在、构造即拒 | device_resources（单卡） |
| 3 | raft-dask 全部 API | 依赖死路 | dask/distributed 离线不可得 + 分布式多卡语义 | 单卡 pylibraft API |
| 4 | `raft/comms/**` C++ API（std_comms/mpi_comms） | 平台能力缺口 | NCCL+UCX+ucxx 硬依赖；头惰性安装（include 即失败=与缺头同样语义） | 单卡 API / 未来 NCCL 等价层 |

## 4. 复现

```bash
# API surface dump（installed + upstream 对拍）
~/venv-raft/bin/python mars/tests/dump_api_surface_raft.py <out_dir>
# 产物：api-surface-installed.json / api-surface-upstream.json（对拍本清单 §1 表）
```
