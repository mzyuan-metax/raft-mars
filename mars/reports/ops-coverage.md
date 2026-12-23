# ops-coverage — raft-mars 算子/算法覆盖率清单

> 基线：RAPIDS raft **26.12.00**（上游 tag v26.12.00，commit 0d409cd）→ Mars HTHPCC。
> 口径：raft 26.12 已 header-only 化——「算子覆盖」= 算法模块头文件编译验证面 +
> 运行时库（libraft.so）功能面 + 真卡数值验证面三层。
> 总结论：**算法模块 13/14 支持（comms 门控）；pylibraft 算法入口 4/5 运行时功能
> （svds SpMM 墙）；libraft.so 运行时库 13/13 编译单元全建；数值双轨 72 项全通过
> （pytest 53 + C++ harness 9 + verify 10，唯一 FAIL=svds 诚实缺口）**。

## 1. 支持清单（算法模块 × 验证状态）

raft `cpp/include/raft/` 14 个子目录（420 源码头文件全量入 wheel，含 comms 惰性头——
见 §3 与 COVERAGE.md §1 决策细化）：

| 模块 | 算法面 | 编译验证 | 数值验证（真卡） | 状态 |
|---|---|---|---|---|
| `core/` | device_resources / handle / device_span / host_span / device_matrix / mdspan 族 / device_coo_matrix / interruptible / nvtx / error / copy | D1+D2（htcc 0 错）+ libraft.so | verify：device_ndarray 往返 / Handle / Stream ✅ | ✅ |
| `util/` | cudart_utils / cuda_utils / device_atomics / integer_utils / kernel_launch / cache_util / fast_int_div / warp_primitives / device_loads_stores | D1+D2+D3（htcc 0 错；S1/S2/S3/S3b/S11/S12 手术面） | 经全模块传递验证 | ✅ |
| `linalg/` | add/addScalar/unary_op/eltwise 族（add/subtract/multiply/divide/sqrt/power）/norm/gemm/gemv/map/map_then_reduce/transpose/reduce/matrix_vector_op/init/coalesced_reduction/tsvd/lstsq/svd/binary_op/ternary_op/cublas_wrappers | D3（18 头 htcc 0 错）+ libraft.so 链接 hcBLAS 族 | harness：add+addScalar 位级一致（diff=0）✅；gemm/gemv 经 hcBLAS（编译面；运行时=下游消费面） | ✅ |
| `stats/` | mean/sum/stddev/mean_center/meanvar/accuracy/adjusted_rand_index/entropy/homogeneity_score/kl_divergence/mutual_info_score/rand_index/v_measure/histogram/scores/contingencyMatrix | D3（10 头 htcc 0 错；S16 histogram warp64 手术） | harness：mean（3.3e-9）/sum（1.7e-6）/stddev（4.5e-8）/histogram gmem（131072 计数 0 失配，S16 `__match_any_sync` 64-lane 路径）✅；metrics 族=编译面（cuml metrics 消费面） | ✅ |
| `random/` | rng / rng_state / rng_device（philox）/ rmat_rectangular_generator / sampling_without_replacement | D2+D3（htcc 0 错；S14 自包含 Philox4x32-10）+ libraft.so rmat×4 | verify：rmat 5 项（值域/确定性/种子敏感/非零覆盖 12730 唯一行）✅；harness：philox 4 项（确定性/均匀均值 3.0e-4/值域/种子敏感）✅；pytest test_rmat 3 项 ✅ | ✅ |
| `solver/`（运行时） | lanczos_svds×4 dtype + lanczos_solver_int×3 + randomized_svds×2 + lanczos_svds 模板层（libraft.so） | libraft.so 13/13 编译单元（cu-bridge htcore1000） | **lanczos eigsh vs numpy eigh：特征值 max rel=2.71e-06 / 残差 7.95e-07 ✅**；randomized_svds ❌（§3#1 SpMM TN 墙） | ✅*/❌* |
| `sparse/` | convert/csr + convert/coo + op/sort + op/filter + solver/mst + linalg/norm + linalg/symmetrize + linalg/laplacian + linalg/diagonal | D2+D3（htcc 0 错；S4 prefetch 墙手术） | convert/solver=编译面（cugraph mst/convert 消费面）；linalg/spmm ❌（§3#1 运行时墙） | ✅*/❌* |
| `spectral/` | partition（lanczos/bentley-steelman 谱划分）/ modularity_maximization / matrix_wrappers / spectral_util | D2（htcc 0 错——含 matrix_wrappers `cuda_cub::` 经 fa-cudir 别名解析、spectral_util zip for_each 解析期实证） | 解析期验证；运行时数值=下游 cugraph M2 集成验证范畴（§3#8） | ✅* |
| `label/` | classlabels（连通分量标签）/ merge_labels | D3（htcc 0 错） | 编译面（cuml label 算法消费面；raft 自身无运行时入口） | ✅* |
| `matrix/` | copy/threshold/argmax/select_warpsort/init/linewise_op | D2+D3（htcc 0 错；S2 laneId 手术面） | 编译面（linalg/stats 传递基座） | ✅* |
| `mr/` `pmr/` | 内存资源接口（cuda::mr 绑定层） | D1+D3（htcc 0 错——staged CCCL 真伞形头覆盖，S8 无需） | rmm-mars 提供运行时（已独立交付验证） | ✅ |
| `common/` | bitmap/bitset/容器工具 | D2+D3（htcc 0 错） | 编译面 | ✅ |
| `comms/` | std_comms / mpi_comms / detail（NCCL+UCX+ucxx） | **头惰性安装（不编译）**——环境无 nccl.h/ucx/ucxx | — | ❌（§3#3） |

`*` = 编译面验证（htcc 0 错）；运行时数值验证属下游消费面（cugraph/cuml）或本清单
§3 所列诚实缺口。

### 1.1 下游需求面门控证据（cugraph M2 / cuml 首批）

| 下游 | 消费面 | 门控结果 |
|---|---|---|
| **cugraph M2**（单卡 Route A，198 文件用 raft） | core×6 + util×3 + random×3 + spectral×2 + sparse×3 + solver×1（D2 spike 20 头实例化编译） | **htcc 0 errors / 12 warnings（全为 deprecation/min-blocks 良性）——libcugraph sg 子集门控钥匙在位** |
| **cuml 首批**（kmeans/dbscan/kNN/metrics/linear_model/decomposition/preprocessing，175 文件用 raft） | core×8 + util×4 + label×2 + linalg×18 + stats×10 + random×1 + sparse×6 + matrix×2（D3 spike 52 头实例化编译） | **htcc 0 errors / 18 warnings——cuml 首批头消费面通过**；注：decomposition 的 TSDA/pylibraft-svds 路径运行时受 §3#1 墙累，NMF/kmeans/dbscan/kNN/metrics/linear_model/preprocessing 不受累 |

## 2. 运行时库（libraft.so）覆盖

| 项 | 数值 |
|---|---|
| cpp/src 源文件 | 17（lanczos_svds×4 + lanczos_solver_int×3 + randomized_svds×2 + lanczos 模板层 + rmat×4 + memory_pool.cpp + 头） |
| 编译单元 → libraft.so | **13/13 objects，5,964,264 bytes**（cu-bridge nvcc→cucc→htcc htcore1000 + g++ 主机侧） |
| 链接面 | hcBLAS×13 + hcBLASLt×13 + hcSolver×24 + hcSPARSE×13 符号（undefined 实证全解析）+ librmm |
| 数值验证 | lanczos（eigsh vs numpy eigh ✅）/ rmat（5 项 ✅）/ randomized_svds（❌ §3#1——到达 hcsparseSpMM 后平台拒，非 raft 代码缺陷） |

## 3. 不支持清单（逐项：特性 + 原因 + 替代路径）

| # | 不支持特性 | 原因分类 | 详情 | 替代路径 |
|---|---|---|---|---|
| 1 | `pylibraft.sparse.linalg.svds`（randomized + lanczos 双 solver，f32/f64 全组合） | 平台能力缺口（hcsparseSpMM） | 真机探针实证：hcsparseSpMM transa=T（TN/TT）全算法（DEFAULT/CSR_ALG1/2/3）status=10 NOT_SUPPORTED；NN/NT 正常。raft svds 正交化步需 A^T 乘积 → 全挡。CSC 绕行（A^T 作 CSC 描述符）API 层通但设备侧 CUB DeviceRadixSort ATU trap（xnack 0x8 → hcruntime disabled）=死路。复现：`mars/tests/probe_spmm_direct.cpp` / `probe_svds_boundary.py` | `eigsh`（对称本征求解，仅 NN 路径，✅ f32 1.1e-3 / f64 4.5e-15）；scipy.sparse.linalg.svds（CPU）；cupyx 稀疏 SVD |
| 2 | raft-dask（分布式 API） | 依赖死路 + 范围外 | dask/distributed 离线不可得；分布式多卡语义=运行时死路 | 单卡 API（pylibraft 全量） |
| 3 | raft/comms/**（std_comms/mpi_comms 多卡通信实现） | 平台能力缺口（NCCL/UCX/ucxx） | NCCL+UCX+ucxx 硬依赖；仅多卡 MTMG 特性消费。头文件惰性安装（wheel 内 8 头，不编译——环境无 nccl.h，include 即失败，与不安装同样失败）；cugraph 单卡路径零消费（core/comms.hpp 抽象接口 NCCL-free，D2 实证） | 单卡 API；多卡工作线（未来）需 NCCL 等价层 |
| 4 | device_resources_snmg（SNMG 多卡资源） | 平台能力缺口（依赖 comms 资源族） | 头安装、功能门控（与 #3 同墙）；单卡范围外 | device_resources（单卡主入口，✅ 已验证） |
| 5 | 多卡通信语义（NCCL allreduce/broadcast 族） | 平台能力缺口 | 同 #3；HCCL 等价层属平台工作线 | torch.distributed/HCCL 编排式等价（deep-ep-mars 先例模式） |
| 6 | gtest C++ 单测（BUILD_TESTS 路径） | 范围外（非交付面） | 上游 cpp/tests gtest 套件——构建系统不移植（自定义 build 编排）；交付面=pytest + 数值双轨 | pylibraft pytest 53/53 + 数值 harness |
| 7 | benchmarks（上游 cpp/benchmarks + python 基准） | 范围外 | 性能基准非功能交付面 | — |
| 8 | spectral 运行时数值验证（partition/modularity） | 验证分层（非缺口） | D2 解析期 0 错（含 zip for_each/execute_on_stream 手术面全闭包）；运行时实例化=libcugraph sg 集成验证范畴（cugraph M2 工作线） | cugraph M2 集成验证 |
| 9 | ldg 只读缓存提示（S3 改写副作用） | 性能项（非功能缺口） | device_loads_stores.cuh 91 函数体 C++ 重生成（st.shared/ld.shared asm 'l'/'h'/'f'/'d' 全拒）——ldg 只读缓存提示丢失，值语义逐位等价 | 无（性能微损，记录在案） |

## 4. 复现

```bash
# C++ 数值 harness（linalg/stats/random 原语 vs CPU 参考）
~/gpu-run.sh -g 1 -t 300 bash -c 'cd ~/raft-mars-work && ./test_raft_prims'
# Python 双轨（rmat/device_ndarray/Handle/Stream/eigsh/svds 边界）
~/gpu-run.sh -g 1 -t 600 bash -c 'cd ~/raft-mars-work && ~/venv-raft/bin/python verify_raft.py'
# 上游 pytest 套件（test_sparse/test_doctests 因 scipy+svds 墙诚实门控排除）
~/gpu-run.sh -g 1 -t 900 bash -c 'cd ~/raft-mars-work/pytest-run && ~/venv-raft/bin/python -m pytest -q --ignore=test_sparse.py --ignore=test_doctests.py'
# svds/SpMM 边界探针
~/venv-raft/bin/python mars/tests/probe_svds_boundary.py
# 编译 spike（include 栈 + 下游消费面门控）
bash mars/scripts/spike_include.sh
```
