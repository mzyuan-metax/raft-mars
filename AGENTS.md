# AGENTS.md — raft-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：RAPIDS raft（RAPIDS 共享算法库——cuML/CuGraph 的算法层依赖），内部版本
  **26.12.00 稳定线**（见 `VERSION` 文件；基线=26.12.00，避开 27.02 alpha——用户拍板）。
- **Mars 版本**：`raft26.12.00-hpcc3.10.2.6`（仓内唯一载体；wheel 本地版本段
  `+raft26.12.00_hpcc3.10.2.6`——下划线式，pip wheel 文件名解析约束，PEP 440 归一化等价）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000`。
- **迁移概要**：上游源码直移 + 17 项可审计手术（S1–S17，`mars/scripts/apply_mars_patches.sh`
  幂等落盘，逐项 `MARS-PATCH-Sn` 标记，回退=上游原件覆盖）+ 构建编排层平台适配
  （CUDA 兼容运行时头文件链 + staged CCCL 3.6 真头 + fa-cudir thrust/cub 命名空间兼容层）。
  非符号重写、非 fork 维护——`import raft`/`import pylibraft` 命名空间与 API 不变。
- **分支**：`main`（基线）+ `26.12`（版本分支）。
- **wheel 形态**：单合并 wheel（分发名 `raft`，`libraft/`+`pylibraft/` 双 import 命名空间）。
  下游 pyproject 声明 `pylibraft==26.12.*`/`libraft==26.12.*`——消费走 `--no-deps`/本地
  wheelhouse（与 cupy→hcpy 先例同构）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **方法论**：`mars-hpcc-offline-build` 技能（真机离线构建 §7.2）。
- **发布规范**：`mars-hpcc-github` 技能（README 十节/AGENTS 八节/五类覆盖/审计）。
- **共享资产**：cuco 手术包/18 墙 CCCL 经验（cudf-port 系）——raft **无 cuco 依赖**
  （grep 零命中）；CCCL 墙补丁库 `mars/scripts/patch_cccl_walls.py` 复用 cudf-port2。
- **本包手术清单**：§5 + `mars/scripts/apply_mars_patches.sh`（逐项实证依据）。

## 3. 目录结构

- `cpp/include/raft/` — 上游头文件主体（420 头，14 模块；17 项手术后状态）
- `cpp/src/` — 运行时库源（17 文件 → libraft.so 13 编译单元）
- `python/` — libraft（loader wheel）+ pylibraft（7 .pyx Cython）+ raft-dask（**未移植**）
- `thirdparty/pcg/` — 上游自带 pcg RNG（原样保留）
- `platform/cu-driver-facade/` — cu 驱动外观库源（libcuda.so.1，CCCL cuda::__driver
  运行时解析；rmm-mars 平台资产同源复用）
- `shim-raft/cuda/bindings/` — cyruntime.pxd 扩展版（pylibraft Cython cimport 面；
  部署到 venv site-packages/cuda/bindings/——Cython .pxd 解析优先级要求）
- `mars/` — 移植新增（PROMPT.md / DEPS.md / reports/ 五类清单 / tests/ 测试代码 /
  scripts/ 构建编排）
- `mars/scripts/build_raft.sh` — 构建编排（生成头 → libraft.so → pylibraft 扩展 → wheel）
- `mars/scripts/spike_include.sh` — include 栈 spike（H1/H2/D1/D2/D3 五案——下游消费面门控）
- `mars/scripts/apply_mars_patches.sh` — 17 项手术幂等落盘
- `mars/scripts/patch_cccl_walls.py` — staged CCCL 墙补丁库（cudf-port2 复用，15 族）

## 4. 构建指南

### 4.1 前置（SDK / 工具链 / 依赖）

- Mars HTHPCC SDK 3.10.2.6（`/opt/hpcc`：htcc/cucc + hcBLAS/hcBLASLt/hcrand/hcsolver/
  hcSPARSE/hcThrust/hcCUB + hc_runtime）。
- CUDA 兼容桥（cu-bridge，`$HOME/fa-cudir`：nvcc→cucc→htcc 编译链 + CUDA API #define
  映射层 + thrust/cub 命名空间兼容层）。
- g++（C++20，主机侧）；Python 3.12 隔离 venv（cython 3.3.2 / numpy 2.2.6 / pytest 9.2.0
  离线轮子）。
- **rmm-mars wheel**（26.12.00，硬依赖：头 + librmm.so + cuda.bindings 替身层）——
  `mars/scripts/install_deps.sh` 离线安装。
- 第三方头：CCCL 3.6.0（commit 084c5e66，staged + 墙补丁）、rapids-logger 0.3.0、
  spdlog 1.14.1（rmm-mars deps 同款树复用）。

### 4.2 环境变量（完整 export 块）

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib
# 构建编排（build_raft.sh / spike_include.sh 内部已固化，手工复现时同上）
```

### 4.3 编译器包装目录（cu-bridge）

`$CUDA_HOME/bin/nvcc` → cucc → htcc（htcore1000）。fa-cudir wrapper 链宿主编译需
`CPLUS_INCLUDE_PATH` 12 目录（build 脚本内固化）。CUDA→hc 链接重定向
（`INPUT(-lhc*)`）+ `libruntime_cu`（wcuda* 符号，NEEDED libhcruntime）。

### 4.4 构建步骤（命令 + 产物）

```bash
# 真机（CPU 限核：taskset -c 0-7 nice -n 10，-j 5）
W=$HOME/raft-mars-work          # 工作区：src/（手术后 raft 树）+ cccl-staged/ + build/
bash mars/scripts/apply_mars_patches.sh   # 17 项手术（幂等）
JOBS=5 bash mars/scripts/build_raft.sh
# 产物：dist/raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
#   （2,768,469 bytes；libraft.so 5,964,264 bytes + libcuda.so.1 facade + pylibraft 7 扩展）
```

include 栈顺序（spike run7 固化，`build_raft.sh` INCLUDES 数组即事实源）：
gen（raft 生成头）→ cpp/include → shim2（影子 __cuda_runtime.h）→ shim（影子
cuda/memory_resource 伞形）→ **staged CCCL 3.6 真头** → rapids-logger → spdlog →
rmm 头（cpp/include + build/gen）→ fa-cudir（桥）→ /opt/hpcc/include（hcThrust/hcCUB +
hc* 底座）。**铁律**：fa-cudir 旧树后端目录 `detail/libcxx/include` 禁上 `-I`；
thrust/cub 解析到 fa-cudir 兼容层（`namespace cuda = hc` / `namespace cuda_cub = hc_cub`
→ SDK hcThrust/hcCUB）。编译旗标：`-std=c++20 -DCUDA_VERSION=12020
-DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT -DRAFT_SYSTEM_LITTLE_ENDIAN=1`
+ cu-bridge `--expt-relaxed-constexpr --expt-extended-lambda` + force-include
`mars_compat.hpp`（CUDART_INF_FP16/BF16 宏 + 扩展 lambda 探测桩，S17）。

### 4.5 内存/资源提示（实机踩坑）

- 构建 detached（nohup setsid）+ 独立轮询；DSH 侧单条命令 <280s。
- GPU 测试一律 `~/gpu-run.sh` 排队（`-g 1` 最多 2 并行；外部负载 → 60s 轮询严禁抢卡）；
  `timeout -t` 防假死；测试毕按 PID 释放（禁 pkill -f）+ 复核 no process found。
- HTKW queue block timeout = 瞬态竞争（~5min 自愈，错峰重试）。

## 5. 已知问题与规避（实机编译总结——17 项手术逐项）

| # | 文件 | 现象 → 规避 |
|---|---|---|
| S1 | util/integer_utils.hpp | wmul_64bit `mul.hi/lo.u64` asm 'l' 约束全拒 → `#if 0` 走上游自带 32-bit 分块乘 emulation（逐位等价）；消费=rng_device philox（cugraph/cuml rng 关键路径） |
| S2 | util/cuda_dev_essentials.cuh | `mov.s32 %%laneid` 特殊寄存器 PTX 拒 → `threadIdx.x & 31`（width-32 shuffle 双 32-group 硬件行为严格等价） |
| S3/S3b | util/device_loads_stores.cuh | 94 处 st.shared/ld.shared/st.global/ld.b32 asm 'l'/'h'/'f'/'d' 全拒 → 91+ 函数体 C++ 重生成（签名保留体替换；cvta+asm 纯优化路径，值语义逐位等价；ldg 只读缓存提示丢失——性能微损记录在案） |
| S4 | sparse/linalg/detail/utils.cuh | `prefetch.global.L2` asm 拒 → 删除（性能提示零语义；消费=sparse 点积热循环/cugraph mst 面） |
| S10 | core/resource/resource_types.hpp | GCC 11 libstdc++ 无 `atomic<shared_ptr>` 特化（static assert）→ mutex 守护 atomic_shared_ptr_cell（load/store/CAS 消费面封闭；锁内 CAS 强于上游逐操作原子语义、lazy-init 协议行为一致） |
| S11 | util/cuda_utils.cuh | htcc 无 `__dp4a` → dp4a 4 特化 `#if 0` 走 portable C++（raft::dp4a 树内零调用方——解析期问题） |
| S12 | util/kernel_launch.hpp | `cudaKernel_t`（CUDA 13 代）桥无 → `typedef HCKernel cudaKernel_t;`（kernel_ref 树内零调用方；launch 主路径=cudaLaunchKernelExC 桥在位） |
| S13 | staged CCCL cuda/__memory/address_space.h | htcc 无 `__isConstant`/`__isGeneric`（探针实证：__isGlobal/__isShared/__isLocal 在位）→ `::__isConstant(__ptr)`→false（raft 零 __constant__ 使用——死路径） |
| S14 | random/detail/rng_device.cuh | curand 内部头无 hc 对应；桥映射 hcrandStatePhilox4_32_10_t 布局不同构（无 STATE/output 成员）→ **自包含 Random123 Philox4x32-10**（MarsPhiloxState + mars_philox4x32_10/state_incr；4 调用点重命名；RngState 仅序列化 seed/base_subsequence——流值实现定义，无上游位级契约） |
| S15/S15b | staged CCCL cuda/__device/logical_device.h | CUgreenCtx→HCcontext（整型）→ 基类初始化解析到 deleted 重载 → green-ctx ctor `#if 0` + from_native_handle 回退主 ctx（平台无 green ctx；CCCL 树内零调用方；CTK 12.2<12.5 驱动段已排除） |
| S16 | stats/detail/histogram.cuh | htcc `__match_any_sync` 双族（u64/u32 mask）对 auto(ull) 全等 rank 平局→ambiguous；htcc 非宽度原语 64-lane 语义 → amask 显式 hpcc_uint64_t + binId→unsigned + `__ffs/__popc`→`__builtin_ctzll/__builtin_popcountll` + lane==leader→`(threadIdx.x&63)==leader`（32-group 代码路径不受累——laneId 保持 &31） |
| S17 | mars_compat.hpp（生成段，非源码补丁） | CUDA_VERSION=12020 → raft myInf 走 CUDART_INF_FP16/BF16 分支（桥 11.6 代头无此常量）→ `__ushort_as_half/bfloat16(0x7C00/0x7F80)` 宏；CCCL invoke_result 宿主路径引用 CUDA 12.3+ 内部探测函数（桥无）→ `__nv_is_extended_device_lambda_closure_type` 桩→false（htcc 扩展 lambda 经 --expt-extended-lambda 正常） |
| — | S5/S6/S7（thrust::cuda 面） | **定界为结构无需**：fa-cudir 兼容层 `thrust/system/hc/config.h` 自带 `namespace cuda = hc` / `namespace cuda_cub = hc_cub` → raft 4 处消费点（stats/detail/{scores,contingencyMatrix,adjusted_rand_index}.cuh 的 `thrust::cuda::par.on(stream)` ×3 + spectral/detail/matrix_wrappers.hpp 的 `cuda_cub::execute_on_stream_nosync_base`）经别名解析到 hcThrust hc 后端；D2/D3 spike 0 错实证。S7 zip for_each（spectral_util.cuh 输入侧双 device_pointer zip）解析期实证无缺口（hcThrust tuple 缺口先例=输出侧 sort_by_key 双输出，输入侧不受累） |
| — | S8（cuda/memory_resource 伞形头） | **无需增补**：staged CCCL 3.6 真伞形头覆盖 raft mr 使用面（synchronous_resource_with/ref、any_synchronous_resource、resource_cast——D3 实证 any_resource.h 闭包） |
| CCCL 墙补丁 | staged CCCL（patch_cccl_walls.py，cudf-port2 库复用） | address_space=6/bfind=4/ptx_isa=1/check_address=1/integral=5/f128=2/assert_wall=1/assert_host=1/bitrev=1/p12=11（int128 mul_hi 族）/atomic=700（PTX fence→native builtin）/logdev=1/attrs=58/fences=12/mempool=1/bufill=1 |

## 6. 验证状态（真卡已完成——Mars GPU，gpu-run.sh 排队）

- ✅ **wheel 构建**：BUILD_EXIT:0；`dist/raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （2,768,469 bytes，sha256 `f71d3d8213f2daeff4103c0120fb9acbdcaa9b59b92087c0461e72f1145fbb2e`，
  497 records：libraft/ 432 + pylibraft/ 61 + dist-info 4；libraft.so 5,964,264 bytes +
  libcuda.so.1 facade 16,352 bytes + pylibraft 7 扩展）
- ✅ **安装链**：pip install rmm-mars wheel → cupy-mars wheel（测试依赖）→ raft wheel 全成功；
  `import libraft`/`import pylibraft` 探针通过
- ✅ **上游 pytest**：**53 passed / 0 failed**（test_handle/test_random/test_device_ndarray/
  test_config/test_version/test_mdspan_serializer/test_z_interruptible/test_cai_wrapper 等；
  诚实门控排除 test_sparse.py（scipy+svds 墙）/test_doctests.py（scipy））
- ✅ **C++ 数值 harness**（test_raft_prims vs CPU 参考）：**9 PASS / 0 FAIL**
  （add 位级一致；mean 3.3e-9/sum 1.7e-6/stddev 4.5e-8；histogram gmem 131072 计数 0 失配
  [S16 warp64 路径]；philox 4 项 [S14 自包含]）
- ✅ **verify_raft.py 双轨**：**10 PASS / 1 FAIL**（rmat 5 项 + device_ndarray/Handle/Stream 3 项
  + lanczos eigsh vs numpy eigh 2 项 [特征值 max rel=2.71e-06 / 残差 7.95e-07]；
  唯一 FAIL=svds randomized——hcsparseSpMM TN status=10 诚实缺口，§7#1）
- ✅ **编译 spike**（spike_include.sh，真机 htcc+g++）：**5/5 OK，0 errors**
  （H1 device_resources host / H2 cugraph host 面 / D1 最小内核 / **D2 cugraph 198 文件消费面
  20 头——libcugraph sg 子集门控钥匙** / **D3 cuml 首批消费面 52 头**）
- ✅ **边界探针**：probe_spmm_direct（hcsparseSpMM：NN✓/NT✓/TN✗/TT✗ 全算法）+
  probe_svds_boundary（svds 4/4 FAIL 同墙；eigsh f32 1.11e-03/f64 4.50e-15 OK）+
  probe_spmm（cupy-mars 交叉验证 NN f32 6.29e-08/f64 1.17e-16）
- ✅ **stderr 零 HCR**：三主日志（gpu_verify_final/gpu_rerun2/gpu_phaseC）HCR/ht_trap/xnack 零命中
- ✅ **API surface introspection 对拍**：pylibraft 52/52 函数 + 10/10 类 + 2/2 常量 + 24/24 模块
  （diff=0，支持率 100%）；C++ 普查 raft 420 文件/~8839 声明 + raft_runtime 4 入口
- **测试覆盖明细**：五类覆盖中 raft 涉及**算子 + 函数 API** 两类（无 CLI/服务/Web）——
  清单见 `mars/reports/ops-coverage.md` / `mars/reports/api-coverage.md`（机器可读
  `mars/reports/coverage-data/*.json`）；测试代码见 `mars/tests/`（verify_raft.py /
  test_raft_prims.cu / gpu_phase_raft.sh / dump_api_surface_raft.py / probe_*——可复现）；
  覆盖率总结同步至 README「功能」节与 `COVERAGE.md`。

## 7. 已知限制 / 边界（调用方须知）

1. **`pylibraft.svds`（randomized/lanczos，f32/f64 全组合）运行时不可用**——根因=
   hcsparseSpMM transa=T（TN/TT）全算法 status=10 NOT_SUPPORTED（真机探针实证，
   `mars/tests/probe_spmm_direct.cpp`）；NN/NT 正常。CSC 绕行（A^T 作 CSC 描述符）
   API 层通但设备侧 CUB DeviceRadixSort ATU trap（xnack 0x8 → hcruntime disabled）=死路。
   **eigsh 不受累**（对称仅 NN 路径，数值对拍通过）。**cugraph M2 不受累**（无 spmm 消费；
   D2 门控通过）；**cuml 首批**仅 decomposition 的 TSDA/pylibraft-svds 路径受累——
   NMF/kmeans/dbscan/kNN/metrics/linear_model/preprocessing 不经 raft svds。
   替代：eigsh（对称）/ scipy.sparse.linalg.svds（CPU）/ cupyx SVD。
2. **raft-dask 未移植**——dask/distributed 离线不可得 + 分布式多卡语义=运行时死路。
3. **raft/comms/**（std_comms/mpi_comms）与 device_resources_snmg——NCCL/UCX/ucxx 硬依赖
   平台能力缺口。头文件**惰性安装**（wheel 内 8 comms 头 + SNMG 头，不编译——环境无
   nccl.h，include 即失败=与缺头同样语义；全装=下游任何 include 组合零缺头风险，
   决策细化记录见工作区 PROGRESS.md §4.3）。cugraph 单卡零消费（core/comms.hpp 抽象
   接口 NCCL-free，D2 实证）。替代：单卡 API；多卡=未来 NCCL 等价层工作线。
4. **多卡通信语义**——HCCL 等价层属平台工作线（torch.distributed/HCCL 编排式等价，
   deep-ep-mars 先例模式）。
5. **spectral 运行时数值验证分层**——D2 解析期 0 错全闭包（含 zip for_each/
   execute_on_stream 手术面）；运行时实例化=cugraph M2 集成验证范畴。
6. **ldg 只读缓存提示丢失**（S3 改写副作用）——性能微损，值语义逐位等价。
7. **wheel 分发名=`raft`**（双 import 命名空间 libraft/+pylibraft/）——下游
   pyproject 声明 `pylibraft==26.12.*`/`libraft==26.12.*` 者消费走 `--no-deps`/本地
   wheelhouse（cupy→hcpy 先例同构）。
8. **pytest 诚实门控 2 文件**（test_sparse/test_doctests——scipy 依赖 + svds 墙）——
   非移植缺陷；scipy wheel 离线不可得时同门控。

## 8. 相关技能

- `mars-hpcc-offline-build`（真机离线构建方法论）/ `mars-hpcc-github`（发布规范）
- `mars-hpcc-rmm`（rmm-mars——本仓硬依赖，先例资产：CCCL 墙补丁/cuda.bindings 替身/
  cu 驱动外观库）
- `mars-hpcc-convert`（命名迁移 CLI——本仓未用：上游中立源码直移路线）
