#!/usr/bin/env bash
# build_raft.sh — raft-mars 构建：libraft.so + pylibraft 扩展 + 合并 wheel。
# 真机运行（cu-bridge nvcc→cucc→htcc + g++）；CPU 限核由调用方 taskset 包裹。
#
# 布局（~/raft-mars-work/）：
#   src/            raft 树（apply_mars_patches.sh 手术后）
#   cccl-staged/    CCCL 3.6 staged + patch_cccl_walls.py（cudf-port2 墙补丁库）
#   DEPS_ROOT       ~/rmm-mars-work/deps（rapids-logger/spdlog/shim/shim2）
#   RMM_REPO        ~/rmm-mars-work/repo/rmm-mars（rmm 头 cpp/include + build/librmm.so + build/gen）
#   venv-raft       隔离 venv（rmm wheel + cython + numpy + pytest）
#
# 产物：dist/raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
#   libraft/（loader + lib64/libraft.so + 全头文件 + 最小 raftConfig）
#   pylibraft/（7 Cython 扩展 + 纯 Python 层 + .pxd）
set -euo pipefail

W=${W:-$HOME/raft-mars-work}
SRC=$W/src
CCCL=${CCCL_DIR:-$W/cccl-staged}
DEPS=${DEPS_ROOT:-$HOME/rmm-mars-work/deps}
RMM_REPO=${RMM_REPO:-$HOME/rmm-mars-work/repo/rmm-mars}
VENV=${VENV:-$HOME/venv-raft}
BUILD=$W/build
STAGE=$W/wheelstage
DIST=$W/dist
JOBS=${JOBS:-5}
VERSION=$(tr -d '[:space:]' < $SRC/VERSION)               # 26.12.00
LOCAL_VER="+raft${VERSION}_hpcc3.10.2.6"                  # PEP440 本地段（下划线式——pip 文件名解析器禁 '-'）
PY_TAG=cp312
EXT_SUFFIX=cpython-312-x86_64-linux-gnu.so

export CUDA_HOME=${CUDA_HOME:-$HOME/fa-cudir}
export HPCC_PATH=${HPCC_PATH:-/opt/hpcc}
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUCC_TARGETS=htcore1000
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}

CXX=${CXX:-g++}
CXXFLAGS=(-std=c++20 -O2 -fPIC -w -DCUDA_VERSION=12020
  -DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO
  -DCCCL_DISABLE_BF16_SUPPORT -DCCCL_DISABLE_NVFP8_SUPPORT
  -DRAFT_SYSTEM_LITTLE_ENDIAN=1)
NVCC_FLAGS=(-std=c++20 --expt-relaxed-constexpr --expt-extended-lambda)

# include 栈（spike run7 固化——顺序即优先级；铁律：fa-cudir 旧树 detail/libcxx/include 禁上 -I）
INCLUDES=(
  -I$BUILD/gen
  -I$SRC/cpp/include
  -I$DEPS/shim2
  -I$DEPS/shim
  -I$CCCL
  -I$DEPS/rapids-logger/include
  -I$DEPS/spdlog/include
  -I$RMM_REPO/cpp/include
  -I$RMM_REPO/build/gen
  -I$CUDA_HOME/include
  -I$HPCC_PATH/include
  -I$HPCC_PATH/include/hcr
  -I$HPCC_PATH/include/hctx
  -I$HPCC_PATH/include/common
  -I$HPCC_PATH/include/hcsolver
  -I$HPCC_PATH/include/hcblas
  -I$HPCC_PATH/include/hcrand
  -I$HPCC_PATH/include/hcsparse
)
FORCE_INC=(-include $BUILD/gen/mars_compat.hpp)
# hc 数学库链接面（libraft.so undefined 实证：hcblas×13/hcblasLt×13/hcsolver×24/
#   hcsparse×13；hcrand×0——rmat 走 S14 自包含 philox）。libruntime_cu 带 wcuda*
#   符号，NEEDED libhcruntime（hc* 底座）。
LDFLAGS=(-L$HPCC_PATH/lib -lruntime_cu -lhcblas -lhcblasLt -lhcsolver -lhcsparse
         -L$RMM_REPO/build -l:librmm.so)

rm -rf $BUILD/py $STAGE
mkdir -p $BUILD/obj $BUILD/py $BUILD/gen/raft/core $STAGE $DIST

# ---- [0] 生成头（上游 CMake 流等价物；rmm 先例口径）----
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
sed -e 's/@_RAPIDS_LOGGER_MACRO_PREFIX@/RAFT/g' \
    -e 's/@_RAPIDS_LOGGER_DEFAULT_LOGGER@/raft::default_logger()/g' \
    "$TPL" > $BUILD/gen/raft/core/logger_macros.hpp
cat > $BUILD/gen/mars_compat.hpp <<'HEOF'
#pragma once
#ifndef CUDART_INF_FP16
#define CUDART_INF_FP16 __ushort_as_half((unsigned short)0x7C00U)
#endif
#ifndef CUDART_INF_BF16
#define CUDART_INF_BF16 __ushort_as_bfloat16((unsigned short)0x7F80U)
#endif
// MARS-PATCH-S17: extended-lambda host-query probe stub (see apply_mars_patches.sh)
#ifndef __nv_is_extended_device_lambda_closure_type
#define __nv_is_extended_device_lambda_closure_type(...) false
#endif
HEOF
echo "[0/5] generated headers OK"

# ---- [1] libraft.so（16 .cu 经 cu-bridge + memory_pool.cpp + rapids-logger backend）----
echo "[1/5] libraft.so ..."
NVCC_FLAGS_STR="${NVCC_FLAGS[*]}"
CXXFLAGS_STR="${CXXFLAGS[*]}"
INCLUDES_STR="${INCLUDES[*]}"
FORCE_INC_STR="${FORCE_INC[*]}"
export NVCC_FLAGS_STR CXXFLAGS_STR INCLUDES_STR FORCE_INC_STR
find $SRC/cpp/src -name '*.cu' | sort > $BUILD/sources.txt
echo $DEPS/rapids-logger/src/logger.cpp >> $BUILD/sources.txt
# 注：cpp/src/util/memory_pool.cpp 不入源集——上游 26.12.00 构建即排除（CMakeLists
#   raft_objs 源列表无此项），且其 include 的 raft/util/memory_pool-inl.hpp 全树
#   不存在（上游 bug/死代码）——对齐上游构建面。
cat $BUILD/sources.txt | xargs -P $JOBS -I{} sh -c "
  h=\$(echo '{}' | md5sum | cut -c1-12)
  [ -f $BUILD/obj/\$h.o ] && exit 0
  case '{}' in
    *.cu)
      nvcc $NVCC_FLAGS_STR $CXXFLAGS_STR $INCLUDES_STR $FORCE_INC_STR -c '{}' -o $BUILD/obj/\$h.o ;;
    *)
      $CXX $CXXFLAGS_STR $INCLUDES_STR $FORCE_INC_STR -c '{}' -o $BUILD/obj/\$h.o ;;
  esac
" > $BUILD/libraft_compile.log 2>&1 || true
OBJ_COUNT=$(ls $BUILD/obj/*.o 2>/dev/null | wc -l)
echo "   objects: $OBJ_COUNT / $(wc -l < $BUILD/sources.txt)"
if [ "$OBJ_COUNT" -lt "$(wc -l < $BUILD/sources.txt)" ]; then
  echo "   COMPILE FAILURES:"; grep -E "error" $BUILD/libraft_compile.log | head -10
  exit 1
fi
$CXX -shared -o $BUILD/libraft.so $BUILD/obj/*.o \
  -Wl,-soname,libraft.so "${LDFLAGS[@]}" \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,'$ORIGIN/../../rmm' -Wl,-rpath,$HPCC_PATH/lib64
echo "   libraft.so: $(stat -c%s $BUILD/libraft.so) bytes"

# cu 驱动外观库（rmm-mars platform 资产源码复用——CCCL cuda::__driver 运行时
# dlopen("libcuda.so.1")+dlsym("cuGetProcAddress_v2") 路径；本机无 libcuda.so.1，
# 桥库导出 wcu*/wcuda* 无 cu*。facade 导出 cuGetProcAddress_v2/cuGetProcAddress
# 候选链解析 N→wN→wcuda+N[2:]→hc+N[2:]。随 wheel 捆绑（libraft/lib64/）→
# libraft.so rpath $ORIGIN 自含发现；pylibraft 扩展 rpath $ORIGIN/../../libraft/lib64
# 同达。rmm-mars 全量验证先例（23/23 PASS）。
$CXX -shared -fPIC -O2 -o $BUILD/libcuda.so.1 \
  $W/platform/cu-driver-facade/cu_driver_facade.cpp -ldl
echo "   libcuda.so.1 facade: $(stat -c%s $BUILD/libcuda.so.1) bytes"

# ---- [2] pylibraft Cython 扩展 ----
echo "[2/5] pylibraft extensions ..."
PYX_LIST="common/cuda common/handle common/mdspan common/interruptible random/rmat_rectangular_generator sparse/linalg/lanczos sparse/linalg/svds"
SP=$($VENV/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
PYINC=$($VENV/bin/python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
# 扩展 cyruntime.pxd 部署到 venv site-packages（rmm-mars 同模式：site-packages 即时
# 部署 + 仓内 shim-raft/ 留源）。Cython 对已安装 Python 包的 .pxd 解析优先于 -I
# 路径——site-packages/cuda/bindings/cyruntime.pxd 必须为扩展版（pylibraft cuda.pyx
# 消费 cudaGetErrorName/StreamCreate/Synchronize 等 rmm 基线 shim 未含的声明）。
cp $W/shim-raft/cuda/bindings/cyruntime.pxd $SP/cuda/bindings/cyruntime.pxd
for m in $PYX_LIST; do
  stem=$(basename $m)
  (
    $VENV/bin/cython -3 --cplus \
      -I$SRC/python/pylibraft -I$W/shim-raft -I$SP \
      -o $BUILD/py/$stem.cpp $SRC/python/pylibraft/pylibraft/$m.pyx \
      > $BUILD/py/cython_$stem.log 2>&1
  ) &
done
wait
CPP_COUNT=$(ls $BUILD/py/*.cpp 2>/dev/null | wc -l)
echo "   cythonized: $CPP_COUNT / 7"
[ "$CPP_COUNT" -eq 7 ] || { echo "   CYTHON FAILURES:"; tail -5 $BUILD/py/cython_*.log; exit 1; }
for m in $PYX_LIST; do
  stem=$(basename $m)
  (
    $CXX ${CXXFLAGS[*]} "${INCLUDES[@]}" -I$PYINC -c $BUILD/py/$stem.cpp -o $BUILD/py/$stem.o \
      && $CXX -shared -o $BUILD/py/$stem.so $BUILD/py/$stem.o \
        -L$BUILD -L$HPCC_PATH/lib -L$RMM_REPO/build \
        -l:libraft.so -l:librmm.so -lruntime_cu -lhcblas -lhcblasLt -lhcsolver -lhcsparse \
        -Wl,-rpath,'$ORIGIN/../..' -Wl,-rpath,'$ORIGIN/../../..' \
        -Wl,-rpath,'$ORIGIN/../../rmm' -Wl,-rpath,'$ORIGIN/../../../rmm' \
        -Wl,-rpath,'$ORIGIN/../../libraft/lib64' -Wl,-rpath,'$ORIGIN/../../../libraft/lib64' \
        -Wl,-rpath,$HPCC_PATH/lib64 \
        -Wl,-soname,$stem.so
  ) > $BUILD/py/link_$stem.log 2>&1 &
done
wait
SO_COUNT=$(ls $BUILD/py/*.so 2>/dev/null | wc -l)
echo "   extensions linked: $SO_COUNT / 7"
[ "$SO_COUNT" -eq 7 ] || { echo "   LINK FAILURES:"; tail -5 $BUILD/py/link_*.log; exit 1; }

# ---- [3] stage wheel 树 ----
echo "[3/5] staging wheel ..."
# libraft 包（loader + lib64 + 全头文件 + 最小 raftConfig）
mkdir -p $STAGE/libraft/lib64 $STAGE/libraft/include
cp -a $SRC/python/libraft/libraft/. $STAGE/libraft/
echo "$VERSION" > $STAGE/libraft/VERSION
cp $BUILD/libraft.so $STAGE/libraft/lib64/libraft.so
cp $BUILD/libcuda.so.1 $STAGE/libraft/lib64/libcuda.so.1
# 头文件安装面：raft/ + raft_runtime/ 全量（comms/ 在树但多卡范围外——COVERAGE 不支持清单）
cp -a $SRC/cpp/include/raft $STAGE/libraft/include/
cp -a $SRC/cpp/include/raft_runtime $STAGE/libraft/include/
# 最小 raftConfig.cmake（下游 CMake find_package(raft) 消费面——cugraph/cuml 移植接线用）
mkdir -p $STAGE/libraft/lib/cmake/raft
cat > $STAGE/libraft/lib/cmake/raft/raftConfig.cmake <<'CMEOF'
# MARS raft-mars minimal config (header-only interface + libraft.so).
# Upstream raft::raft = INTERFACE library over cpp/include; raft::compiled = libraft.so.
get_filename_component(_raft_self "${CMAKE_CURRENT_LIST_FILE}" PATH)
get_filename_component(_raft_prefix "${_raft_self}/../../.." PATH)  # -> .../libraft
if(NOT TARGET raft::raft)
  add_library(raft::raft INTERFACE IMPORTED)
  set_target_properties(raft::raft PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_raft_prefix}/include")
endif()
if(NOT TARGET raft::compiled)
  add_library(raft::compiled INTERFACE IMPORTED)
  set_target_properties(raft::compiled PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_raft_prefix}/include"
    INTERFACE_LINK_LIBRARIES "${_raft_prefix}/lib64/libraft.so")
endif()
CMEOF
cat > $STAGE/libraft/lib/cmake/raft/raftConfigVersion.cmake <<'CMVEOF'
set(PACKAGE_VERSION "26.12.0")
if(PACKAGE_FIND_VERSION VERSION_EQUAL PACKAGE_VERSION)
  set(PACKAGE_VERSION_EXACT TRUE)
endif()
CMVEOF
# pylibraft 包（纯 Python 层 + .pxd + 扩展）
mkdir -p $STAGE/pylibraft
cp -a $SRC/python/pylibraft/pylibraft/. $STAGE/pylibraft/
echo "$VERSION" > $STAGE/pylibraft/VERSION
for m in $PYX_LIST; do
  stem=$(basename $m)
  cp $BUILD/py/$stem.so $STAGE/pylibraft/$m.$EXT_SUFFIX
done
# raft-dask：范围外（dask/distributed 离线不可得 + 分布式多卡语义）——COVERAGE 不支持清单

# ---- [4] dist-info ----
echo "[4/5] dist-info ..."
DI_NAME="raft-${VERSION}+raft${VERSION}.hpcc3.10.2.6.dist-info"
DI=$STAGE/$DI_NAME
mkdir -p $DI
cat > $DI/METADATA <<MDEOF
Metadata-Version: 2.1
Name: raft
Version: ${VERSION}+raft${VERSION}.hpcc3.10.2.6
Summary: RAFT: Reusable Algorithms Functions and other Tools (Mars HTHPCC port)
Home-page: https://github.com/rapidsai/raft
License: Apache-2.0
Requires-Python: >=3.12
Requires-Dist: rmm (==26.12.*)
Requires-Dist: numpy (>=2.0,<3.0)
MDEOF
cat > $DI/WHEEL <<WEOF
Wheel-Version: 1.0
Generator: raft-mars build_raft.sh
Root-Is-Purelib: false
Tag: cp312-cp312-linux_x86_64
WEOF
echo "raft/" > $DI/top_level.txt
printf 'libraft\npylibraft\n' > $DI/top_level.txt

# ---- [5] wheel zip（RECORD sha256/size 由 python 生成）----
echo "[5/5] wheel zip ..."
WHL="raft-${VERSION}+raft${VERSION}_hpcc3.10.2.6-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"
$VENV/bin/python - "$STAGE" "$DIST/$WHL" "$DI_NAME" <<'PYEOF'
import base64, csv, hashlib, io, os, sys, zipfile
stage, whl, di_name = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.dirname(whl), exist_ok=True)
records = []
with zipfile.ZipFile(whl, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(stage):
        dirs.sort()
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, stage)
            z.write(full, rel)
            data = open(full, 'rb').read()
            h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            records.append((rel, f'sha256={h}', str(len(data))))
    rec_buf = io.StringIO()
    w = csv.writer(rec_buf, lineterminator='\n')
    for r in records:
        w.writerow(r)
    w.writerow((f'{di_name}/RECORD', '', ''))
    z.writestr(f'{di_name}/RECORD', rec_buf.getvalue())
print(f"WHEEL: {whl} ({os.path.getsize(whl)} bytes, {len(records)+1} records)")
PYEOF
echo "BUILD_EXIT:0"
