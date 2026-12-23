#!/bin/bash
# apply_mars_patches.sh — raft-mars 源码手术（幂等；标记检查防重复应用）
# 用法：SRC=<raft 源码树根> bash apply_mars_patches.sh
# 每项手术独立标记（MARS-PATCH-Sn），可逐项审计/回退（回退=用上游原件覆盖）。
# 设计依据见 PROGRESS.md §0.3/§1（手术清单 S1-S10）。
set -euo pipefail
SRC=${SRC:?SRC must point to raft source tree root (contains cpp/)}
CCCL_DIR=${CCCL_DIR:-}            # S13 目标：staged CCCL 树根（含 cuda/）；空=跳过 S13
PP=$SRC/cpp/include

log() { echo "[patch] $*"; }

# ---------------------------------------------------------------------------
# S10: resource_types.hpp — std::atomic<std::shared_ptr<T>> GCC<12 兼容
# 现象：GCC 11 libstdc++ 无 atomic<shared_ptr> 特化 → static assert
#   "std::atomic requires a trivially copyable type"（真机实证 2026-12-23）
# 手术：互斥守护等价类型。消费面（resources.hpp 实证封闭）：load()/store()/
#   compare_exchange_strong()（lazy-init CAS 模式 ×2：ensure_default_factory +
#   get_resource）；resource_cell 仅经 shared_ptr 使用（零直接拷贝——实证）。
# 语义：全部操作在互斥临界区内完成——CAS 的 check-and-swap 在锁内为真原子
#   （强于上游逐操作原子语义；lazy-init 协议行为一致：首线程胜出、败者经
#   expected 获得胜出值）。
# ---------------------------------------------------------------------------
F=$PP/raft/core/resource/resource_types.hpp
if grep -q "MARS-PATCH-S10" "$F"; then
  log "S10 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys, re
path = sys.argv[1]
src = open(path).read()
old = """struct resource_cell {
  std::atomic<std::shared_ptr<resource_factory>> factory{};
  std::atomic<std::shared_ptr<resource>> res{};
};"""
new = """// MARS-PATCH-S10: std::atomic<std::shared_ptr<T>> is unavailable on GCC<12
// libstdc++ (generic std::atomic requires trivially copyable; static assert).
// raft's consumption surface of resource_cell is load()/store() only (verified
// closed: resources.hpp), so a mutex-guarded equivalent preserves semantics on
// the target toolchain.
// MARS-PATCH-S10 (v2): consumption surface includes compare_exchange_strong
// (lazy-init CAS protocol in resources.hpp), so the mutex cell provides it too.
template <typename T>
struct atomic_shared_ptr_cell {
  mutable std::shared_ptr<T> ptr{};  // mutable: CAS is const (atomic API parity)
  mutable std::mutex mtx{};
  std::shared_ptr<T> load() const
  {
    std::lock_guard<std::mutex> guard(mtx);
    return ptr;
  }
  void store(std::shared_ptr<T> value)
  {
    std::lock_guard<std::mutex> guard(mtx);
    ptr = std::move(value);
  }
  bool compare_exchange_strong(std::shared_ptr<T>& expected, std::shared_ptr<T> desired)
    const
  {
    std::lock_guard<std::mutex> guard(mtx);
    if (ptr == expected) {
      ptr = std::move(desired);
      return true;
    }
    expected = ptr;
    return false;
  }
};

struct resource_cell {
  atomic_shared_ptr_cell<resource_factory> factory{};
  atomic_shared_ptr_cell<resource> res{};
};"""
assert old in src, "S10 anchor not found"
src = src.replace(old, new)
src = src.replace("#include <atomic>\n#include <memory>",
                  "#include <atomic>\n#include <memory>\n#include <mutex>  // MARS-PATCH-S10")
open(path, "w").write(src)
print("S10 applied")
PYEOF
  log "S10 applied"
fi

# ---------------------------------------------------------------------------
# S11: util/cuda_utils.cuh — dp4a 内联函数缺口 → 强制 portable 分支
# 现象：raft dp4a 特化在 __CUDA_ARCH__>=610 分支调 __dp4a（CUDA 内联函数）；
#   htcc 无 __dp4a（仅有语言级 dp4a，签名未对齐）→ undeclared identifier。
# 手术：四处 dp4a 特化的 `#if __CUDA_ARCH__ >= 610` → `#if 0`（走 #else
#   portable C++ int8 点积路径——与 __dp4a 语义逐位等价，仅失去 intrinsic）。
# 影响面：raft::dp4a 在 26.12 树内零调用方（grep 实证）——解析期问题，零运行时影响。
# ---------------------------------------------------------------------------
F=$PP/raft/util/cuda_utils.cuh
if grep -q "MARS-PATCH-S11" "$F"; then
  log "S11 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = "#if __CUDA_ARCH__ >= 610\n  return __dp4a(a, b, c);"
new = "#if 0  // MARS-PATCH-S11: no __dp4a on target; portable path below\n  return __dp4a(a, b, c);"
n = src.count(old)
assert n == 4, f"S11 anchor count {n} != 4"
src = src.replace(old, new)
open(path, "w").write(src)
print("S11 applied")
PYEOF
  log "S11 applied"
fi

# ---------------------------------------------------------------------------
# S12: util/kernel_launch.hpp — cudaKernel_t 类型缺口 → HCKernel typedef
# 现象：kernel_ref 构造参数 cudaKernel_t（CUDA 13 代内核句柄类型）；桥接
#   CUkernel→HCKernel（cuda_to_hpcc_hcr_adaptor.h:2070 实证），无 cudaKernel_t。
# 手术：include 块后追加 typedef（HCKernel=struct HCfunc_st*，hpcc.h:10 实证）。
# 影响面：kernel_ref<...> 重载在 26.12 树内零调用方（grep 实证）——纯解析面；
#   launch_kernel 主路径走 cudaLaunchKernelExC（桥 wcudaLaunchKernelExC 在位）。
# ---------------------------------------------------------------------------
F=$PP/raft/util/kernel_launch.hpp
if grep -q "MARS-PATCH-S12" "$F"; then
  log "S12 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
anchor = "#include <utility>\n"
assert anchor in src, "S12 anchor not found"
add = anchor + """
// MARS-PATCH-S12: cudaKernel_t (CUDA 13-generation kernel handle type) has no
// bridge counterpart; the bridge maps CUkernel -> HCKernel (struct HCfunc_st*).
// raft's kernel_ref consumer surface is empty in-tree (parse-only fix).
typedef HCKernel cudaKernel_t;
"""
src = src.replace(anchor, add, 1)
open(path, "w").write(src)
print("S12 applied")
PYEOF
  log "S12 applied"
fi

# ---------------------------------------------------------------------------
# S13: staged CCCL cuda/__memory/address_space.h — __isConstant 内建缺口
# 现象：htcc 无 __isConstant/__isGeneric（探针实证：__isGlobal/__isShared/
#   __isLocal 在位）；cudf patch_cccl_walls.py 已把 'l' asm 分支强制走
#   builtin 分支，但 __isConstant 调用残留 → undeclared identifier。
# 手术：`static_cast<bool>(::__isConstant(__ptr))` → `false`。
# 依据：raft 全树零 __constant__ 使用（grep 实证）——constant 空间检测为
#   死路径；返回 false 语义安全（无 constant 指针进入该检测）。
# ---------------------------------------------------------------------------
if [ -n "$CCCL_DIR" ]; then
  F=$CCCL_DIR/cuda/__memory/address_space.h
  if grep -q "MARS-PATCH-S13" "$F"; then
    log "S13 already applied"
  else
    python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = "const bool __p = static_cast<bool>(::__isConstant(__ptr));"
new = "const bool __p = false; // MARS-PATCH-S13: htcc lacks __isConstant; raft has zero __constant__ usage (dead path)"
assert old in src, "S13 anchor not found"
src = src.replace(old, new)
open(path, "w").write(src)
print("S13 applied")
PYEOF
    log "S13 applied"
  fi
else
  log "S13 skipped (CCCL_DIR unset)"
fi

# ---------------------------------------------------------------------------
# S14: random/detail/rng_device.cuh — 自包含 Random123 Philox4x32-10（重命名法）
# 现象：raft 设备侧 RNG 直接消费 CUDA 内部头 <curand_philox4x32_x.h>
#   （curandStatePhilox4_32_10_t 的 STATE/output/ctr/key 字段 +
#   curand_Philox4x32_10/Philox_State_Incr）；hc 侧无对应物——hcrand 的
#   philox 状态布局不同构（hcrandStatePhilox4_32_10 无 STATE/output 成员）。
# 桥接实证：curandStatePhilox4_32_10_t→hcrand 类型映射在位
#   （curand_to_hcrand_adaptor.h:176-177）；curand_Philox4x32_10/
#   Philox_State_Incr 无映射（curand 内部内核头未桥接）→ 重命名法避冲突。
# 手术：自包含 MarsPhiloxState + mars_philox4x32_10/mars_philox_state_incr
#   （Random123 规范算法：M4x32_0/1、W32_0/1 常量、10 轮；64-bit 块计数器
#   ctr.x:ctr.y 递增；subsequence=ctr.z:ctr.w）；字段名 STATE/output/ctr/key
#   逐字保留；4 调用点机械替换（类型声明 ×1 + 哈希 ×2 + 递增 ×1）。
# 语义口径：RNG 流值为实现定义——RngState 仅序列化 seed/base_subsequence
#   （rng_state.hpp 实证），无上游位级契约；统计性质 + 确定性（同 seed 同流）
#   由验证阶段对拍 CPU Random123 参考。
# ---------------------------------------------------------------------------
F=$PP/raft/random/detail/rng_device.cuh
if grep -q "MARS-PATCH-S14" "$F"; then
  log "S14 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old_inc = "#include <curand_philox4x32_x.h>"
new_inc = """// MARS-PATCH-S14: self-contained Random123 Philox4x32-10 — replaces CUDA
// internal header <curand_philox4x32_x.h> (no hc counterpart; hcrand's philox
// state layout differs and the bridge maps curandStatePhilox4_32_10_t ->
// hcrandStatePhilox4_32_10_t, which has no STATE/output members). Renamed
// symbols avoid the bridge type mapping; field names STATE/output/ctr/key
// preserved verbatim. Stream semantics: canonical Random123 Philox4x32-10;
// 64-bit block counter (ctr.x:ctr.y) incremented on 4-word buffer exhaustion;
// subsequence lives in ctr.z:ctr.w (set at construction). RNG stream values
// are implementation-defined: RngState serializes only seed/base_subsequence
// (rng_state.hpp).
#include <stdint.h>

struct MarsPhiloxState {
  uint32_t STATE;
  uint4 output;
  uint4 ctr;
  uint2 key;
};

__device__ __forceinline__ uint4 mars_philox4x32_10(const uint4 ctr, const uint2 key)
{
  const uint32_t M0 = 0xD2511F53U;
  const uint32_t M1 = 0xCD9E8D57U;
  const uint32_t W0 = 0x9E3779B9U;
  const uint32_t W1 = 0xBB67AE85U;
  uint4 result = ctr;
  uint32_t key0 = key.x;
  uint32_t key1 = key.y;
  for (int i = 0; i < 10; ++i) {
    const uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(result.x);
    const uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(result.z);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    const uint32_t key0b = key0 + W0;
    const uint32_t key1b = key1 + W1 + (key0b < key0 ? 1U : 0U);
    result.x = hi1 ^ result.y ^ key0b;
    result.y = lo1 ^ key1b;
    result.z = hi0 ^ result.w ^ key0b;
    result.w = lo0 ^ key1b;
    key0 = key0b;
    key1 = key1b;
  }
  return result;
}

__device__ __forceinline__ void mars_philox_state_incr(MarsPhiloxState* state)
{
  // 64-bit block-counter increment (ctr.x:ctr.y); subsequence (ctr.z:ctr.w)
  // untouched — advanced by PhiloxGenerator(seed, state, subsequence) ctor.
  if (++state->ctr.x == 0U) { ++state->ctr.y; }
}"""
assert old_inc in src, "S14 include anchor not found"
src = src.replace(old_inc, new_inc, 1)
n1 = src.count("curandStatePhilox4_32_10_t philox_state;")
assert n1 == 1, f"S14 decl sites {n1} != 1"
src = src.replace("curandStatePhilox4_32_10_t philox_state;", "MarsPhiloxState philox_state;")
n2 = src.count("curand_Philox4x32_10(philox_state.ctr, philox_state.key)")
assert n2 == 2, f"S14 hash sites {n2} != 2"
src = src.replace("curand_Philox4x32_10(philox_state.ctr, philox_state.key)",
                  "mars_philox4x32_10(philox_state.ctr, philox_state.key)")
n3 = src.count("Philox_State_Incr(&philox_state)")
assert n3 == 1, f"S14 incr sites {n3} != 1"
src = src.replace("Philox_State_Incr(&philox_state)", "mars_philox_state_incr(&philox_state)")
open(path, "w").write(src)
print("S14 applied")
PYEOF
  log "S14 applied"
fi

# ---------------------------------------------------------------------------
# S15: staged CCCL cuda/__device/logical_device.h — green-ctx ctor 中和
# 现象：桥接 CUgreenCtx→HCcontext（整型）→ __logical_device(device_ref,
#   CUgreenCtx) 的基类初始化解析到 deleted (device_ref, int) 重载 →
#   "use of deleted function"（非模板 ctor 定义期即报错）。
# 依据：本平台无 green context；CCCL 树内该 ctor 零调用方（physical_device
#   路径走单参 ctor——grep 实证）；CTK 12.2 < 12.5 → green-ctx 驱动调用段
#   已被版本门排除。cudf patch_cccl_walls.py 已禁 __logical_device_ref 的
#   同型 ctor（签名重复根因），本项补齐 __logical_device 侧。
# ---------------------------------------------------------------------------
if [ -n "$CCCL_DIR" ]; then
  F=$CCCL_DIR/cuda/__device/logical_device.h
  if grep -q "MARS-PATCH-S15" "$F"; then
    log "S15 already applied"
  else
    python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """  _CCCL_HOST_API explicit __logical_device(device_ref __device, ::CUgreenCtx __gctx)
      : __logical_device_ref{__device, __gctx}
  {}"""
new = """#if 0 // MARS-PATCH-S15: green-ctx ctor — CUgreenCtx aliases HCcontext (integer)
      // on the bridge -> base init resolves to deleted (device_ref, int) overload;
      // no green contexts on this platform; zero in-tree callers.
  _CCCL_HOST_API explicit __logical_device(device_ref __device, ::CUgreenCtx __gctx)
      : __logical_device_ref{__device, __gctx}
  {}
#endif"""
assert old in src, "S15 anchor not found"
src = src.replace(old, new, 1)
# S15b: from_native_handle(dev, CUgreenCtx) calls the disabled ctor -> neutralize
old_fn = """  [[nodiscard]] _CCCL_HOST_API static __logical_device from_native_handle(device_ref __device, ::CUgreenCtx __gctx)
  {
    return __logical_device{__device, __gctx};
  }"""
new_fn = """  [[nodiscard]] _CCCL_HOST_API static __logical_device from_native_handle(device_ref __device, ::CUgreenCtx __gctx)
  {
    // MARS-PATCH-S15: green-ctx path — CUgreenCtx aliases HCcontext (integer) on
    // the bridge; no green contexts on this platform. Falls back to primary ctx.
    (void)__gctx;
    return __logical_device{__device};
  }"""
if old_fn in src:
    src = src.replace(old_fn, new_fn, 1)
else:
    # S15b fallback: line-based replacement (anchor whitespace mismatch guard)
    lines = src.splitlines(keepends=True)
    done = False
    for i, l in enumerate(lines):
        if 'return __logical_device{__device, __gctx};' in l:
            indent = l[:len(l) - len(l.lstrip())]
            lines[i] = (indent + '// MARS-PATCH-S15: green-ctx path — CUgreenCtx aliases HCcontext (integer) on\n'
                        + indent + '// the bridge; no green contexts on this platform. Falls back to primary ctx.\n'
                        + indent + '(void)__gctx;\n'
                        + indent + 'return __logical_device{__device};\n')
            done = True
            break
    if not done:
        print("S15b: no replacement site found")
    src = "".join(lines)
open(path, "w").write(src)
print("S15 applied")
PYEOF
    log "S15 applied"
  fi
else
  log "S15 skipped (CCCL_DIR unset)"
fi

# ---------------------------------------------------------------------------
# S1: util/integer_utils.hpp — wmul_64bit 64 位乘 asm 墙 → 上游自带 emulation
# 现象：mul.hi.u64/mul.lo.u64 'l' 约束（64 位）——htcc asm 仅 32 位整型 → 拒。
# 手术：`#ifdef __CUDA_ARCH__` → `#if 0`（走上游自带 #else C++ emulation 分支——
#   32-bit 分块乘，与 mul.hi/lo.u64 逐位等价；两分支均保留可审计）。
# 消费面：random/detail/rng_device.cuh philox 乘法（cugraph rng_device +
#   cuml rng 直接消费——正确性关键路径）。
# ---------------------------------------------------------------------------
F=$PP/raft/util/integer_utils.hpp
if grep -q "MARS-PATCH-S1" "$F"; then
  log "S1 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """#ifdef __CUDA_ARCH__
  asm("mul.hi.u64 %0, %1, %2;" : "=l"(res_hi) : "l"(a), "l"(b));
  asm("mul.lo.u64 %0, %1, %2;" : "=l"(res_lo) : "l"(a), "l"(b));
#else"""
new = """#if 0  // MARS-PATCH-S1: 64-bit asm wall ('l' constraints); use emulation branch below (bit-identical)
  asm("mul.hi.u64 %0, %1, %2;" : "=l"(res_hi) : "l"(a), "l"(b));
  asm("mul.lo.u64 %0, %1, %2;" : "=l"(res_lo) : "l"(a), "l"(b));
#else"""
assert old in src, "S1 anchor not found"
src = src.replace(old, new, 1)
open(path, "w").write(src)
print("S1 applied")
PYEOF
  log "S1 applied"
fi

# ---------------------------------------------------------------------------
# S2: util/cuda_dev_essentials.cuh — laneId() %%laneid PTX → threadIdx.x & 31
# 现象：mov.s32 %%laneid 内联 PTX（特殊寄存器读）——内核可达内联 PTX 全拒
#   （工作区已证口径）。
# 语义：threadIdx.x & 31 = 32-group 内通道号——与 width-32 shuffle 的
#   64-lane warp 双 32-group 硬件行为严格等价（laneid&31 == threadIdx.x%32
#   恒成立）。消费面全部为 32-group 语义：select_warpsort（Pow2<32>::mod
#   自动 &31）、reduce_rows_by_key（kTileCols=kVecs*VecLen*WarpSize=32 列
#   分块 + warp_id=gid/32 分 tile）；histogram 的 64-lane match 路径由 S16
#   直接用 threadIdx.x & 63（不经 laneId()）。
# ---------------------------------------------------------------------------
F=$PP/raft/util/cuda_dev_essentials.cuh
if grep -q "MARS-PATCH-S2" "$F"; then
  log "S2 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """DI int laneId()
{
  int id;
  asm("mov.s32 %0, %%laneid;" : "=r"(id));
  return id;
}"""
new = """DI int laneId()
{
  // MARS-PATCH-S2: %%laneid inline PTX rejected; threadIdx.x & 31 == laneid & 31
  // (32-group lane number — exact match for width-32 shuffle semantics on the
  // 64-lane warp: two independent 32-lane groups).
  int id = static_cast<int>(threadIdx.x) & 31;
  return id;
}"""
assert old in src, "S2 anchor not found"
src = src.replace(old, new, 1)
open(path, "w").write(src)
print("S2 applied")
PYEOF
  log "S2 applied"
fi

# ---------------------------------------------------------------------------
# S4: sparse/linalg/detail/utils.cuh — prefetch.global.L2 删除
# 现象：prefetch.global.L2 'l' 约束——拒。性能提示指令，零语义影响 → 删除。
# 消费面：sparse linalg 点积热循环（cugraph mst/sparse 面）。
# ---------------------------------------------------------------------------
F=$PP/raft/sparse/linalg/detail/utils.cuh
if grep -q "MARS-PATCH-S4" "$F"; then
  log "S4 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = '        asm("prefetch.global.L2 [%0];" ::"l"(B_col + k + blockDim.x));\n'
new = '        // MARS-PATCH-S4: prefetch.global.L2 removed (64-bit asm wall; perf hint only, zero semantic impact)\n'
assert old in src, "S4 anchor not found"
src = src.replace(old, new, 1)
open(path, "w").write(src)
print("S4 applied")
PYEOF
  log "S4 applied"
fi

# ---------------------------------------------------------------------------
# S3: util/device_loads_stores.cuh — sts/lds/ldg/stg/stg_wb 全 C++ 等价改写
# 现象：94 处内联 asm（st.shared.*/ld.shared.*/st.global.*/st.b32/b64）用
#   'l'（64 位地址）/'h'（16 位）/'f'/'d' 约束——htcc asm 仅 32 位整型寄存器
#   → 全拒（真机实证 2026-12-23）。
# 手术：按签名重生成函数体（签名/doc 注释保留）：
#   sts 标量 → *addr = x;        sts 数组[N] → 逐元素存
#   lds/ldg 标量 → x = *addr;    lds/ldg 数组[N] → 逐元素载
#   stg(reg,addr,guard) → if(guard) reinterpret 存（谓词存语义等价；
#     asm "memory"clobber 丢失——记录）
#   stg_wb → sizeof 分支 reinterpret 存（st.b32/b64 无语义增益；缓存提示丢失）
# 语义口径：sts/lds/ldg 入参本就是（泛型地址空间的）shared/global 指针——
#   cvta+asm 纯优化路径；C++ 直存/直载逐位等价。ldg 的只读缓存提示丢失
#   （值语义不变）。v2/v4 向量存 → 逐元素（单线程槽位模式，无并发假设变化）。
# 影响面：消费点 mst_kernels/bitmap_to_csr/contractions（cugraph mst 面）等。
# ---------------------------------------------------------------------------
F=$PP/raft/util/device_loads_stores.cuh
if grep -q "MARS-PATCH-S3" "$F"; then
  log "S3 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys, re
path = sys.argv[1]
lines = open(path).read().splitlines(keepends=True)
out = []
i = 0
n_repl = 0
sig_re = re.compile(r'^DI void (sts|lds|ldg|stg|stg_wb)\((.*)\)\s*$')
while i < len(lines):
    line = lines[i]
    m = sig_re.match(line)
    if not m:
        out.append(line)
        i += 1
        continue
    func, sig = m.group(1), m.group(2)
    out.append(line)                      # signature line kept
    i += 1
    # expect '{' line
    assert lines[i].strip() == '{', f"S3: expected {{ after {func}({sig}): {lines[i]!r}"
    out.append(lines[i])
    i += 1
    # skip old body until closing '}' at col 0
    while not (lines[i].rstrip() == '}'):
        i += 1
    out.append(lines[i])
    i += 1
    # generate new body (inserted before closing brace is not possible here;
    # instead we already emitted '}' — so insert body before it by rewriting:
    # simpler: pop the '}' we appended, emit body + '}'
    out.pop()
    arr = re.search(r'\(&x\)\[(\d+)\]', sig)
    if func == 'sts':
        if arr:
            N = arr.group(1)
            out.append(f"  for (int i = 0; i < {N}; ++i) {{ addr[i] = x[i]; }}  // MARS-PATCH-S3\n")
        else:
            out.append("  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)\n")
    elif func in ('lds', 'ldg'):
        if arr:
            N = arr.group(1)
            out.append(f"  for (int i = 0; i < {N}; ++i) {{ x[i] = addr[i]; }}  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)\n")
        else:
            out.append("  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)\n")
    elif func == 'stg':
        ty = 'int64_t' if 'int64_t& reg' in sig else 'int'
        out.append(f"  if (guard) {{ *reinterpret_cast<{ty}*>(addr) = reg; }}  // MARS-PATCH-S3: predicated global store (asm wall; memory-clobber lost)\n")
    elif func == 'stg_wb':
        out.append("  // MARS-PATCH-S3: plain store (st.b32/b64 asm wall); cache hint lost\n")
        out.append("  if constexpr (sizeof(T) == 4) { *reinterpret_cast<uint32_t*>(addr) = static_cast<uint32_t>(val); }\n")
        out.append("  else { *reinterpret_cast<uint64_t*>(addr) = static_cast<uint64_t>(val); }\n")
    out.append('}\n')
    n_repl += 1
open(path, 'w').writelines(out)
print(f"S3 applied: {n_repl} functions rewritten")
PYEOF
  log "S3 applied"
fi

# ---------------------------------------------------------------------------
# S3b: util/device_loads_stores.cuh — ldg_ca 模板（S3 签名模式未覆盖族）
# 现象：ldg_ca（integral 4/8B 缓存全载）ld.b32/ld.b64 'l' 约束——拒。
# 手术：直接 reinterpret 载（值语义逐位等价；缓存策略提示丢失——记录）。
# ---------------------------------------------------------------------------
F=$PP/raft/util/device_loads_stores.cuh
if grep -q "MARS-PATCH-S3b" "$F"; then
  log "S3b already applied"
else
  python3 - "$F" <<'PYEOF'
import sys
path = sys.argv[1]
lines = open(path).read().splitlines(keepends=True)
out = []
i = 0
n = 0
while i < len(lines):
    line = lines[i]
    out.append(line)
    if line.startswith('DI T ldg_ca('):
        i += 1
        assert lines[i].strip() == '{', "S3b: expected { after ldg_ca sig"
        out.append(lines[i])
        i += 1
        while lines[i].rstrip() != '}':
            i += 1
        out.append("  // MARS-PATCH-S3b: ld.b32/ld.b64 asm wall ('l'); direct reinterpret load —\n")
        out.append('  // value-identical (cache-policy hint lost).\n')
        out.append('  if constexpr (sizeof(T) == 4) {\n')
        out.append('    return static_cast<T>(*reinterpret_cast<const uint32_t*>(addr));\n')
        out.append('  } else {\n')
        out.append('    return static_cast<T>(*reinterpret_cast<const uint64_t*>(addr));\n')
        out.append('  }\n')
        out.append(lines[i])
        i += 1
        n += 1
        continue
    i += 1
assert n == 1, f"S3b ldg_ca sites {n} != 1"
open(path, 'w').writelines(out)
print("S3b applied")
PYEOF
  log "S3b applied"
fi

# ---------------------------------------------------------------------------
# S16: stats/detail/histogram.cuh — __match_any_sync 歧义消解 + 64-lane 掩码
# 现象：htcc __match_any_sync 四值型重载（int/unsigned/long/unsigned long）
#   对 IdxT(64-bit) 实参全等rank → ambiguous。htcc 非宽度 warp 原语为
#   64-lane 语义（__activemask/__match_any_sync 返回 u64——实现实证），
#   raft __ffs/__popc（32 位）+ laneId()（& 31，32-group 模型——select_warpsort/
#   reduce_rows_by_key 的 width-32 shuffle 需要）在 match 路径需真通道号 +
#   64 位计数。
# 手术（2 调用点）：binId→static_cast<unsigned>（消歧）；__ffs→__builtin_ctzll、
#   __popc→__builtin_popcountll（clang 内建；mask 对执行通道恒非零——自匹配）；
#   laneId()==leader → (threadIdx.x & 63)==leader（leader ∈ [0,63]）。
# 影响面：raft/stats histogram（cuml preprocessing/metrics 潜在消费）；
#   NNLS ballot（solver/nnls——首批范围外，warp64 状态入 COVERAGE 验证项）。
# ---------------------------------------------------------------------------
F=$PP/raft/stats/detail/histogram.cuh
if grep -q "MARS-PATCH-S16" "$F"; then
  log "S16 already applied"
else
  python3 - "$F" <<'PYEOF'
import sys, re
path = sys.argv[1]
src = open(path).read()
# Indentation-tolerant patterns: match the 3-line match_any/leader/lane block
# at any indent, rewrite preserving indent. Two variants: inline-myAtomicAdd
# (gmemHistKernel) and braced myAtomicAdd<unsigned int> (smem hist op).
pat_inline = re.compile(
    r"( *)auto amask  = __activemask\(\);\n"
    r"\1auto mask   = __match_any_sync\(amask, binId\);\n"
    r"\1auto leader = __ffs\(mask\) - 1;\n"
    r"\1if \(raft::laneId\(\) == leader\) \{ raft::myAtomicAdd\(bins \+ binOffset \+ binId, __popc\(mask\)\); \}")
pat_braced = re.compile(
    r"( *)auto amask  = __activemask\(\);\n"
    r"\1auto mask   = __match_any_sync\(amask, binId\);\n"
    r"\1auto leader = __ffs\(mask\) - 1;\n"
    r"\1if \(raft::laneId\(\) == leader\) \{\n"
    r"\1  raft::myAtomicAdd<unsigned int>\(sbins \+ binId, __popc\(mask\)\);\n"
    r"\1\}")
AMASK = ("{i}hpcc_uint64_t amask = __activemask();"
         "  // MARS-PATCH-S16: exact mask type — htcc has u64 AND u32 mask families;"
         " auto(ull) ties both -> ambiguous\n")
def repl_inline(m):
    i = m.group(1)
    return (AMASK.format(i=i)
            + f"{i}auto mask   = __match_any_sync(amask, static_cast<unsigned>(binId));  // MARS-PATCH-S16: disambiguate htcc overloads\n"
            + f"{i}auto leader = static_cast<int>(__builtin_ctzll(static_cast<unsigned long long>(mask))) - 1;  // MARS-PATCH-S16: 64-lane mask\n"
            + f"{i}if ((static_cast<int>(threadIdx.x) & 63) == leader) {{ raft::myAtomicAdd(bins + binOffset + binId, static_cast<int>(__builtin_popcountll(static_cast<unsigned long long>(mask)))); }}  // MARS-PATCH-S16: true lane + 64-bit count")
def repl_braced(m):
    i = m.group(1)
    return (AMASK.format(i=i)
            + f"{i}auto mask   = __match_any_sync(amask, static_cast<unsigned>(binId));  // MARS-PATCH-S16: disambiguate htcc overloads\n"
            + f"{i}auto leader = static_cast<int>(__builtin_ctzll(static_cast<unsigned long long>(mask))) - 1;  // MARS-PATCH-S16: 64-lane mask\n"
            + f"{i}if ((static_cast<int>(threadIdx.x) & 63) == leader) {{\n"
            + f"{i}  raft::myAtomicAdd<unsigned int>(sbins + binId, static_cast<int>(__builtin_popcountll(static_cast<unsigned long long>(mask))));  // MARS-PATCH-S16\n"
            + f"{i}}}")
src, n1 = pat_inline.subn(repl_inline, src)
src, n2 = pat_braced.subn(repl_braced, src)
assert n1 + n2 >= 1, "S16 anchors not found"
open(path, "w").write(src)
print(f"S16 applied (sites: {n1}+{n2})")
PYEOF
  log "S16 applied"
fi

# ---------------------------------------------------------------------------
# S17: 扩展 lambda 宿主探测桩——mars_compat.hpp 宏（生成段，非源码补丁）
# CCCL invoke_result 宿主路径在 __CUDACC_EXTENDED_LAMBDA__ 下 static_assert
#   引用 __nv_is_extended_device_lambda_closure_type（CUDA 12.3+ 内部探测；
#   桥 11.6 代头无 → "expected '(' for function-style cast"）。桩 → false →
#   static_assert(!false) 通过；放弃 NVIDIA 工具链误用诊断（htcc 扩展 lambda
#   经 --expt-extended-lambda 正常）。桩体在 build/spike 的 mars_compat.hpp
#   生成段（force-include 先于一切头）。
# ---------------------------------------------------------------------------
log "S17 = mars_compat.hpp macro stub (generated)"

echo "[patch] done"
