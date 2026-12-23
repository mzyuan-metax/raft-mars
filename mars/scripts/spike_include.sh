#!/bin/bash
# spike_include.sh — raft 头文件面编译 spike（真机；CPU 限核）
# 目标：定界 include 栈顺序 + 手术点，为 build_raft.sh 固化口径。
# 阶段：H1=host g++（device_resources 主入口）；H2=host g++（cugraph 消费面）；
#       D1=设备 htcc（最小 raft 内核消费）；D2=设备 htcc（cugraph 面）；
#       D3=设备 htcc（cuml 面）；D4=libraft.so 源（16 .cu + memory_pool.cpp）。
set -u
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

W=$HOME/raft-mars-work
SRC=$W/src
DEPS=${DEPS_ROOT:-$HOME/rmm-mars-work/deps}
CCCL=${CCCL_DIR:-$W/cccl-staged}   # staged + patch_cccl_walls.py 处理后的 CCCL 3.6 树
RMM_GEN=$HOME/rmm-mars-work/repo/rmm-mars/build/gen  # rmm 生成头（version_config/logger_macros）
RMM_REPO=$HOME/rmm-mars-work/repo/rmm-mars
VENV=${VENV:-$HOME/venv-raft}
BUILD=$W/build
LIM="taskset -c 0-7 nice -n 10"
mkdir -p $BUILD/spike $BUILD/gen/raft $W/logs

# ---- raft 生成头（上游 CMake 流等价物；rmm 先例口径）----
cat > $BUILD/gen/raft/version_config.hpp <<'HPP'
#pragma once
#define RAFT_VERSION_MAJOR 26
#define RAFT_VERSION_MINOR 12
#define RAFT_VERSION_PATCH 0
#ifndef RAFT_VERSION
#define RAFT_VERSION "26.12.0"
#endif
#ifndef RAFT_VERSION_GT
#define RAFT_VERSION_GT(maj, min, pat) \
  ((RAFT_VERSION_MAJOR > (maj)) || \
   ((RAFT_VERSION_MAJOR == (maj)) && \
    ((RAFT_VERSION_MINOR > (min)) || \
     ((RAFT_VERSION_MINOR == (min)) && (RAFT_VERSION_PATCH > (pat))))))
#endif
#ifndef RAFT_VERSION_LT
#define RAFT_VERSION_LT(maj, min, pat) \
  ((RAFT_VERSION_MAJOR < (maj)) || \
   ((RAFT_VERSION_MAJOR == (maj)) && \
    ((RAFT_VERSION_MINOR < (min)) || \
     ((RAFT_VERSION_MINOR == (min)) && (RAFT_VERSION_PATCH < (pat))))))
#endif
#ifndef RAFT_VERSION_EQ
#define RAFT_VERSION_EQ(maj, min, pat) \
  ((RAFT_VERSION_MAJOR == (maj)) && (RAFT_VERSION_MINOR == (min)) && \
   (RAFT_VERSION_PATCH == (pat)))
#endif
HPP
TPL=$DEPS/rapids-logger/cmake/logger_macros.hpp.in
mkdir -p $BUILD/gen/raft/core
if [ -f "$TPL" ]; then
  sed -e 's/@_RAPIDS_LOGGER_MACRO_PREFIX@/RAFT/g' \
      -e 's/@_RAPIDS_LOGGER_DEFAULT_LOGGER@/raft::default_logger()/g' \
      "$TPL" > $BUILD/gen/raft/core/logger_macros.hpp
else
  echo "FATAL: logger_macros template missing: $TPL" >&2; exit 1
fi
# MARS compat 宏（CUDART_INF_FP16/BF16——CUDA 12.2+ 常量，桥 11.6 代头缺失；
# raft myInf<> 在 __CUDACC_VER>=12.2 分支消费。展开点 intrinsic 在位：
# hpcc_fp16.h:1402 __ushort_as_half / hpcc_bfloat16.h:1452 __ushort_as_bfloat16）
cat > $BUILD/gen/mars_compat.hpp <<'HEOF'
#pragma once
#ifndef CUDART_INF_FP16
#define CUDART_INF_FP16 __ushort_as_half((unsigned short)0x7C00U)
#endif
#ifndef CUDART_INF_BF16
#define CUDART_INF_BF16 __ushort_as_bfloat16((unsigned short)0x7F80U)
#endif
// MARS-PATCH-S17: extended-lambda host-query probe — CUDA 12.3+ internal probe
// absent from the bridge's 11.6-generation headers; CCCL invoke_result host
// path static_asserts on it under __CUDACC_EXTENDED_LAMBDA__. Stub to false
// (assert passes); htcc extended lambdas work via --expt-extended-lambda.
#ifndef __nv_is_extended_device_lambda_closure_type
#define __nv_is_extended_device_lambda_closure_type(...) false
#endif
HEOF

# ---- include 栈（顺序即优先级；铁律：fa-cudir 旧树 detail/libcxx/include 禁上 -I）----
#   1. gen（raft 生成头）        2. cpp/include（raft）
#   3. shim2（影子 __cuda_runtime.h + bridge compat——遮蔽 fa-cudir 同名头）
#   4. shim（影子 cuda/memory_resource 伞形——先于 cccl 真伞形）
#   5. deps/cccl（CCCL 3.6 libcudacxx：cuda/std、cuda/stream、cuda/iterator、
#      cuda/functional、cuda/__memory_resource/*）
#   6. rapids-logger + spdlog
#   7. rmm 头（rmm-mars repo 树 cpp/include）
#   8. fa-cudir（桥：cuda_runtime.h→wcuda*、cublas/curand/cusolver/cusparse 桥、
#      cuda_fp16/hcc_common 等）
#   9. /opt/hpcc/include（hcThrust/hcCUB + hc* 底座头）+ hcr/hctx/common
# thrust/cub 决策：SDK hcThrust/hcCUB（/opt/hpcc/include 在栈尾；不放 deps/thrustroot
# → <thrust/*>、<cub/*> 解析到 SDK；fa-cudir 无 thrust/cub 目录已实证）。
INC_HOST="-I$BUILD/gen -I$SRC/cpp/include -I$DEPS/shim2 -I$DEPS/shim -I$CCCL \
-I$DEPS/rapids-logger/include -I$DEPS/spdlog/include -I$RMM_REPO/cpp/include \
-I$RMM_GEN \
-I$CUDA_HOME/include -I$HPCC_PATH/include -I$HPCC_PATH/include/hcr \
-I$HPCC_PATH/include/hctx -I$HPCC_PATH/include/common \
-I$HPCC_PATH/include/hcsolver -I$HPCC_PATH/include/hcblas \
-I$HPCC_PATH/include/hcrand -I$HPCC_PATH/include/hcsparse"
FORCE_INC="-include $BUILD/gen/mars_compat.hpp"
DEF="-DCUDA_VERSION=12020 -DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO \
-DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT \
-DRAFT_SYSTEM_LITTLE_ENDIAN=1"
CXXFLAGS_STD="-std=c++20 -O1 -fPIC -w"

# ---- spike TU 源 ----
cat > $BUILD/spike/h1_device_resources.cpp <<'EOF'
#include <raft/core/device_resources.hpp>
#include <raft/core/handle.hpp>
int main() { raft::device_resources r; (void)r; return 0; }
EOF
cat > $BUILD/spike/h2_cugraph_surface.cpp <<'EOF'
// host-safe 子集（cugraph 宿主 TU 消费面）——device-only 头（device_atomics/
// cuda_utils/rng.cuh/rng_device.cuh 含 __device__ 内联函数与设备内联函数调用，
// 仅 nvcc 编译路径消费——cugraph .cu 文件）不入 host spike。
#include <raft/core/handle.hpp>
#include <raft/core/device_span.hpp>
#include <raft/core/host_span.hpp>
#include <raft/core/comms.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/random/rng_state.hpp>
int main() { return 0; }
EOF
cat > $BUILD/spike/d1_min_kernel.cu <<'EOF'
#include <raft/core/handle.hpp>
#include <raft/linalg/add.cuh>
__global__ void k(float* a, float b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b;
}
int main() {
  raft::device_resources h;
  (void)h;
  return 0;
}
EOF
cat > $BUILD/spike/d2_cugraph_surface.cu <<'EOF'
// cugraph 198 文件 raft 消费面（单卡 Route A）——头解析 + 模板定义期验证
#include <raft/core/handle.hpp>
#include <raft/core/device_span.hpp>
#include <raft/core/host_span.hpp>
#include <raft/core/comms.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/device_atomics.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_device.cuh>
#include <raft/spectral/partition.cuh>
#include <raft/spectral/modularity_maximization.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/convert/coo.cuh>
#include <raft/sparse/solver/mst.cuh>
#include <raft/solver/linear_assignment.cuh>
int main() { return 0; }
EOF
cat > $BUILD/spike/d3_cuml_surface.cu <<'EOF'
// cuml 首批子集（kmeans/dbscan/knn/metrics/tsvd/glm/pca）raft 消费面
#include <raft/core/handle.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/interruptible.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/device_atomics.cuh>
#include <raft/util/fast_int_div.cuh>
#include <raft/label/classlabels.cuh>
#include <raft/label/merge_labels.cuh>
#include <raft/linalg/unary_op.cuh>
#include <raft/linalg/add.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/eltwise.cuh>
#include <raft/linalg/gemm.cuh>
#include <raft/linalg/gemv.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/matrix_vector.cuh>
#include <raft/linalg/map_then_reduce.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/subtract.cuh>
#include <raft/linalg/multiply.cuh>
#include <raft/linalg/divide.cuh>
#include <raft/linalg/sqrt.cuh>
#include <raft/linalg/power.cuh>
#include <raft/linalg/init.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/linalg/tsvd.cuh>
#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/stats/mean.cuh>
#include <raft/stats/mean_center.cuh>
#include <raft/stats/meanvar.cuh>
#include <raft/stats/stddev.cuh>
#include <raft/stats/sum.cuh>
#include <raft/stats/accuracy.cuh>
#include <raft/stats/adjusted_rand_index.cuh>
#include <raft/stats/entropy.cuh>
#include <raft/stats/homogeneity_score.cuh>
#include <raft/stats/kl_divergence.cuh>
#include <raft/stats/mutual_info_score.cuh>
#include <raft/stats/rand_index.cuh>
#include <raft/stats/v_measure.cuh>
#include <raft/random/rng.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/op/sort.cuh>
#include <raft/sparse/op/filter.cuh>
#include <raft/sparse/linalg/symmetrize.cuh>
#include <raft/sparse/linalg/norm.cuh>
#include <raft/matrix/copy.cuh>
#include <raft/matrix/threshold.cuh>
int main() { return 0; }
EOF

run_case() {
  local name=$1; shift
  local cmd="$@"
  echo "=== $name ==="
  if eval $LIM $cmd > $W/logs/spike_$name.log 2>&1; then
    echo "$name: OK"
  else
    echo "$name: FAIL"
    grep -E "error|Error" $W/logs/spike_$name.log | head -6
  fi
}

run_case h1_device_resources g++ $CXXFLAGS_STD $DEF $FORCE_INC $INC_HOST -c $BUILD/spike/h1_device_resources.cpp -o $BUILD/spike/h1.o
run_case h2_cugraph_surface g++ $CXXFLAGS_STD $DEF $FORCE_INC $INC_HOST -c $BUILD/spike/h2_cugraph_surface.cpp -o $BUILD/spike/h2.o
run_case d1_min_kernel nvcc -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda $DEF $FORCE_INC $INC_HOST -c $BUILD/spike/d1_min_kernel.cu -o $BUILD/spike/d1.o
run_case d2_cugraph_surface nvcc -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda $DEF $FORCE_INC $INC_HOST -c $BUILD/spike/d2_cugraph_surface.cu -o $BUILD/spike/d2.o
run_case d3_cuml_surface nvcc -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda $DEF $FORCE_INC $INC_HOST -c $BUILD/spike/d3_cuml_surface.cu -o $BUILD/spike/d3.o
echo "=== SPIKE SUMMARY ==="
for f in $W/logs/spike_*.log; do echo "$f: $(grep -cE 'error' $f) errors"; done
