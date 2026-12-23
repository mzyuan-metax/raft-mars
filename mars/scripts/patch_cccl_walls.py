#!/usr/bin/env python3
"""patch_cccl_walls.py — patch staged vanilla CCCL 3.6 headers for the htcc 64-bit asm wall.

Wall: htcc inline-asm constraints are 32-bit integer registers only; "l" (64-bit),
"f" (float), "h" (16-bit) constraints are rejected (workspace-wide known hard wall;
cccl barrier mbarrier '=l' precedent from cugraph spike).

Patches (idempotent, each logged):
  1. cuda/__memory/address_space.h — for every asm line with an "l" input constraint,
     force the enclosing version-guarded #if to 0 so the __isGlobal() builtin branch
     (device-only functions, _CCCL_DEVICE_API verified) is taken instead of the
     isspacep PTX block.
  2. cuda/__ptx/instructions/generated/bfind.h — replace the four 64-bit bfind/bfind_shiftamt
     asm bodies with portable C fallbacks (__builtin_clzll-free bit loop; semantics per
     PTX ISA: bfind = MSB-set index or 0xFFFFFFFF when zero; bfind.shiftamt = shift-to-
     left-justify amount, type width when zero). Insurance only: the vendor-first include
     chain normally resolves cuda/std/__bit/integral.h to the vendor tree (no bfind).

Usage: patch_cccl_walls.py <libcudacxx_include_dir>
"""
import re
import sys
from pathlib import Path


def patch_address_space(root: Path) -> int:
    p = root / "cuda" / "__memory" / "address_space.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    lines = p.read_text().splitlines(keepends=True)
    patched = 0
    for i, line in enumerate(lines):
        if '"l"(__ptr)' not in line:
            continue
        # walk back to the nearest enclosing #if directive
        for j in range(i - 1, -1, -1):
            s = lines[j].lstrip()
            if re.match(r"#\s*if\b", s):
                if "Mars HTHPCC port" in lines[j]:
                    break  # already patched
                lines[j] = re.sub(
                    r"^(\s*)#\s*if\b.*$",
                    r"\1#if 0 // Mars HTHPCC port: 64-bit asm wall; use __isGlobal branch",
                    lines[j],
                )
                patched += 1
                break
            if re.match(r"#\s*(endif|else)\b", s):
                break  # no guard found; leave alone
    # Remaining site family: isspacep.param inside NV_IF_ELSE_TARGET under the
    # "no functional __isGridConstant()" #else branch (no #if guard to flip).
    # Replace the asm branch with the macro's own false branch (return false):
    # kernel-param-space detection is not needed on this platform.
    src = "".join(lines)
    src, k = re.subn(
        r"NV_IF_ELSE_TARGET\(\s*NV_PROVIDES_SM_70,\s*\(unsigned __ret;.*?isspacep\.param.*?return static_cast<bool>\(__ret\);\),\s*\(return false;\)\)",
        "NV_IF_ELSE_TARGET(\n        NV_PROVIDES_SM_70,\n        (return false;), // Mars HTHPCC port: param-space detection unavailable\n        (return false;))",
        src,
        flags=re.S,
    )
    patched += k
    if k:
        lines = src.splitlines(keepends=True)
    if patched:
        p.write_text("".join(lines))
    print(f"  address_space.h: forced {patched} guard(s)/site(s)")
    return patched


def patch_bfind(root: Path) -> int:
    p = root / "cuda" / "__ptx" / "instructions" / "generated" / "bfind.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port" in src:
        print("  bfind.h: already patched")
        return 0
    helper = """
// Mars HTHPCC port: 64-bit asm wall fallback helpers (bit-loop MSB index; no builtins).
_CCCL_DEVICE_API ::cuda::std::uint32_t __cccl_mars_bfind_msb(::cuda::std::uint64_t __a)
{
  ::cuda::std::uint32_t __idx = 0;
  if (__a >> 32) { __idx += 32; __a >>= 32; }
  if (__a >> 16) { __idx += 16; __a >>= 16; }
  if (__a >> 8)  { __idx += 8;  __a >>= 8; }
  if (__a >> 4)  { __idx += 4;  __a >>= 4; }
  if (__a >> 2)  { __idx += 2;  __a >>= 2; }
  if (__a >> 1)  { __idx += 1; }
  return __idx;
}
"""
    n = 0
    # bfind.u64 / bfind.s64 -> MSB index or 0xFFFFFFFF
    src, k = re.subn(
        r'asm\("bfind\.(u64|s64) %0, %1;" : "=r"\(__dest\) : "l"\(\*reinterpret_cast<const ::cuda::std::(u?int64_t)\*>\(&__a_reg\)\) :\);',
        lambda m: "__dest = __a_reg ? __cccl_mars_bfind_msb(static_cast<::cuda::std::uint64_t>(__a_reg)) : 0xFFFFFFFFu; // Mars port",
        src,
    )
    n += k
    # bfind.shiftamt.u64 / .s64 -> shift-to-left-justify amount, or type width when zero
    src, k = re.subn(
        r'asm\("bfind\.shiftamt\.(u64|s64) %0, %1;" : "=r"\(__dest\) : "l"\(\*reinterpret_cast<const ::cuda::std::(u?int64_t)\*>\(&__a_reg\)\) :\);',
        lambda m: "__dest = __a_reg ? (63u - __cccl_mars_bfind_msb(static_cast<::cuda::std::uint64_t>(__a_reg))) : 64u; // Mars port",
        src,
    )
    n += k
    if n:
        # insert helper before the first real code block (first `#if __cccl_ptx_isa`);
        # NOTE: do NOT match inside doc comments — the generated files carry
        # prototype comments whose lines start with _CCCL_DEVICE_API/template.
        m = re.search(r"^#if __cccl_ptx_isa", src, re.M)
        if m:
            src = src[: m.start()] + helper.lstrip("\n") + "\n" + src[m.start() :]
        p.write_text(src)
    print(f"  bfind.h: replaced {n} 64-bit asm body(ies) with C fallbacks")
    return n


def patch_ptx_isa(root: Path) -> int:
    """Stub cuda/std/__cccl/ptx_isa.h so __cccl_ptx_isa stays undefined.

    Every generated PTX instruction wrapper (cuda/__ptx/instructions/generated/*.h)
    is guarded by `#if __cccl_ptx_isa >= N`; with the macro undefined all such
    bodies preprocess out tree-wide (the cugraph-spike pattern for the htcc
    32-bit-asm-only wall). Callers of the vanished wrappers are patched
    separately (check_address.h / __bit/integral.h / ...).
    Original preserved as ptx_isa.h.orig.
    """
    p = root / "cuda" / "std" / "__cccl" / "ptx_isa.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    orig = p.with_suffix(".h.orig")
    if not orig.exists():
        orig.write_text(p.read_text())
    stub = """/* Mars HTHPCC port stub (cugraph-spike pattern): __cccl_ptx_isa intentionally
 * left UNDEFINED so every `#if __cccl_ptx_isa >= N` guarded generated PTX
 * instruction wrapper preprocesses out (htcc inline-asm constraints are
 * 32-bit integer registers only; 64-bit "l"/float "f"/16-bit "h" constraints
 * are a hard wall). Original preserved as ptx_isa.h.orig. */
#ifndef __CCCL_PTX_ISA_H_MARS_STUB
#define __CCCL_PTX_ISA_H_MARS_STUB
/* Defined to 0 (not left undefined): preprocessor `#if __cccl_ptx_isa >= N` guards
 * still evaluate false, AND C++ expressions using the macro (e.g. b128 static_assert)
 * compile instead of failing with 'undeclared identifier'. */
#define __cccl_ptx_isa 0ULL

/* Mars HTHPCC port: native replacements for the PTX sreg/shift/bitfind wrappers
 * that libcudacxx itself calls (ctime system_clock, __bit ops). The generated
 * PTX wrappers are preprocessed out above; these fill the namespace hole.
 *   get_sreg_clock64    -> clock64() builtin (probed working on htcore1000)
 *   get_sreg_globaltimer-> 0 (no %globaltimer builtin on htcc; ctime steady_clock
 *                           degrades to a constant -- documented gap)
 *   shl/shr             -> PTX saturating semantics (shift >= width -> 0)
 *   bfind/bfind_shiftamt-> MSB-set index / shift-to-left-justify (bit loop)
 * Raw __device__ inline (no CCCL macros: ptx_isa.h is included very early),
 * guarded by __CUDACC__ so host TUs (g++ compiling rtcx/cudf host code) do not
 * see the __device__ keyword (these functions are device-only by nature). */
#ifdef __CUDACC__
namespace cuda {
namespace ptx {
__device__ inline unsigned long long get_sreg_clock64() { return clock64(); }
__device__ inline unsigned long long get_sreg_globaltimer() { return 0ULL; }
template <class _U>
__device__ inline _U shl(_U __v, int __s)
{
  return (__s < 0 || __s >= (int)(sizeof(_U) * 8)) ? _U(0) : _U(__v << __s);
}
template <class _U>
__device__ inline _U shr(_U __v, int __s)
{
  return (__s < 0 || __s >= (int)(sizeof(_U) * 8)) ? _U(0) : _U(__v >> __s);
}
template <class _U>
__device__ inline unsigned int bfind(_U __v)
{
  if (_U(0) == __v) { return 0xFFFFFFFFu; }
  unsigned int __idx = 0;
  if (__v >> (sizeof(_U) * 4)) { __idx += sizeof(_U) * 4; __v >>= sizeof(_U) * 4; }
  if (__v >> 8) { __idx += 8; __v >>= 8; }
  if (__v >> 4) { __idx += 4; __v >>= 4; }
  if (__v >> 2) { __idx += 2; __v >>= 2; }
  if (__v >> 1) { __idx += 1; }
  return __idx;
}
template <class _U>
__device__ inline unsigned int bfind_shiftamt(_U __v)
{
  if (_U(0) == __v) { return (unsigned int)(sizeof(_U) * 8); }
  return (unsigned int)(sizeof(_U) * 8 - 1u - bfind(__v));
}
/* Mars HTHPCC port (P14a): cuda::ptx::bmsk_clamp -- PTX bmsk.clamp.b32 (SM70)
 * wrapper preprocessed out (__cccl_ptx_isa=0); cuda/__bit/bitmask.h calls it
 * under NV_PROVIDES_SM_70. Pure-C equivalent: bitmask of __b consecutive 1 bits
 * starting at bit __a, __a clamped to [0, 32-__b]. Identical to bitmask()'s
 * non-SM70 fallback for valid inputs (start+width <= digits). */
__device__ inline unsigned int bmsk_clamp(unsigned int __a, unsigned int __b)
{
  unsigned int __w   = (__b > 32u) ? 32u : __b;
  unsigned int __cap = 32u - __w;
  unsigned int __ac  = (__a > __cap) ? __cap : __a;
  return (__w >= 32u) ? 0xFFFFFFFFu : (((1u << __w) - 1u) << __ac);
}
} // namespace ptx
} // namespace cuda
#endif // __CUDACC__
#endif
"""
    p.write_text(stub)
    print("  ptx_isa.h: stubbed (undefined __cccl_ptx_isa; wrappers off tree-wide)")
    return 1


def patch_check_address(root: Path) -> int:
    """check_address.h:56 calls ::cuda::ptx::get_sreg_total_smem_size() (PTX wrapper,
    preprocessed out by the ptx_isa stub). Replace with a generous constant bound so
    __is_smem_valid_ptr keeps compiling; the range check is a defensive sanity check,
    a permissive bound never falsely rejects valid buffers. See AGENTS.md known limits.
    """
    p = root / "cuda" / "__memory" / "check_address.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port" in src:
        print("  check_address.h: already patched")
        return 0
    src2, k = re.subn(
        r"::cuda::ptx::get_sreg_total_smem_size\(\)",
        "(1u << 20) /* Mars HTHPCC port: PTX sreg unavailable; generous smem bound */",
        src,
    )
    if k:
        p.write_text(src2)
    print(f"  check_address.h: replaced {k} get_sreg_total_smem_size() call(s)")
    return k


def patch_integral(root: Path) -> int:
    """__bit/integral.h: __bit_log2/bit_ceil/bit_floor device branches call
    ::cuda::ptx::bfind/shl (PTX wrappers preprocessed out by the ptx_isa stub).
    Replace with portable helpers (bit-loop MSB index; saturating shift with PTX
    semantics). See AGENTS.md known limits.
    """
    p = root / "cuda" / "std" / "__bit" / "integral.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "__cccl_mars_bfind" in src:
        print("  integral.h: already patched")
        return 0
    helpers = """
// Mars HTHPCC port: portable replacements for PTX bfind/shl (htcc asm = 32-bit int
// constraints only; PTX instruction wrappers preprocessed out via ptx_isa stub).
// bfind semantics: index of most-significant set bit, or all-ones when input is 0.
// shl semantics: left shift; shift >= type width (or negative) yields 0 (PTX saturating).
template <class _U>
_CCCL_API constexpr _U __cccl_mars_bfind(_U __v) noexcept
{
  if (__v == 0)
  {
    return static_cast<_U>(~static_cast<_U>(0));
  }
  _U __idx = 0;
  if (__v >> (sizeof(_U) * 4)) { __idx += sizeof(_U)4; __v >>= sizeof(_U) * 4; }
  if (__v >> 8)                { __idx += 8;                __v >>= 8; }
  if (__v >> 4)                { __idx += 4;                __v >>= 4; }
  if (__v >> 2)                { __idx += 2;                __v >>= 2; }
  if (__v >> 1)                { __idx += 1; }
  return __idx;
}
template <class _U, class _S>
_CCCL_API constexpr _U __cccl_mars_shl(_U __v, _S __s) noexcept
{
  if (__s < 0 || static_cast<unsigned long long>(__s) >= sizeof(_U) * 8)
  {
    return static_cast<_U>(0);
  }
  return static_cast<_U>(static_cast<_U>(__v) << static_cast<int>(__s));
}
"""
    helpers = helpers.replace("sizeof(_U)4", "sizeof(_U) * 4")
    m = re.search(r"^_CCCL_BEGIN_NAMESPACE_CUDA_STD\s*$", src, re.M)
    if m:
        src = src[: m.end()] + "\n" + helpers + src[m.end():]
    n = 0
    src, k = re.subn(r"::cuda::ptx::bfind\(", "__cccl_mars_bfind(", src)
    n += k
    src, k = re.subn(r"::cuda::ptx::shl\(", "__cccl_mars_shl(", src)
    n += k
    if n:
        p.write_text(src)
    print(f"  integral.h: helpers inserted, {n} ptx call site(s) replaced")
    return n


def patch_f128(root: Path) -> int:
    """extended_data_types.h: _CCCL_HAS_FLOAT128() evaluates true on htcc (clang defines
    __SIZEOF_FLOAT128__) but the float128 builtin macros are broken there ->
    numeric_limits_ext.h float128 specialization fails ('no return statement').
    Force the feature macro to 0: cudf never uses __float128.
    """
    p = root / "cuda" / "std" / "__cccl" / "extended_data_types.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port: float128 disabled" in src:
        print("  extended_data_types.h: already patched")
        return 0
    src2, k = re.subn(
        r"^(\s*#\s*define _CCCL_HAS_FLOAT128\(\)) 1\s*$",
        r"\1 0 // Mars HTHPCC port: float128 disabled (builtin macros broken on htcc)",
        src,
        flags=re.M,
    )
    if k:
        p.write_text(src2)
    print(f"  extended_data_types.h: forced {k} _CCCL_HAS_FLOAT128() definition(s) to 0")
    return k


_ATOMIC_MARKER = "__CCCL_MARS_ATOMIC_FALLBACK"

# Operand tags eligible for transformation. ALL families are replaced: even
# 32-bit ops pass the pointer operand with the 64-bit "l" input constraint
# (hard wall on htcc), so no family can keep its PTX body (see _atomic_body).
_CONVERTIBLE_TAGS = {
    "b8", "u8", "s8", "b16", "u16", "s16",
    "b32", "u32", "s32", "f32",
    "b64", "u64", "s64", "f64", "b128",
}

# File-scope helpers inserted once after _CCCL_BEGIN_NAMESPACE_CUDA_STD.
_ATOMIC_HELPERS = """
// Mars HTHPCC port helpers: 64-bit bit-cast + sortable-float ordering for the
// atomic fallback bodies below (htcc 32-bit-asm-only wall; native 64-bit atomic
// builtins probed working: atomicAdd/Min/Max/And/Or/Xor/Exch/CAS on ull*/ll*/double*).
_CCCL_DEVICE_API inline unsigned long long __cccl_mars_bits64(double __d)
{
  unsigned long long __r;
  __builtin_memcpy(&__r, &__d, 8);
  return __r;
}
_CCCL_DEVICE_API inline double __cccl_mars_f64FromBits64(unsigned long long __u)
{
  double __r;
  __builtin_memcpy(&__r, &__u, 8);
  return __r;
}
// Total-order mapping for doubles (involution): sortable = u ^ (sign ? ~0 : signbit)
_CCCL_DEVICE_API inline unsigned long long __cccl_mars_sortF64(unsigned long long __u)
{
  return __u ^ ((__u >> 63) ? ~0ULL : (1ULL << 63));
}
_CCCL_DEVICE_API inline unsigned int __cccl_mars_bits32(float __f)
{
  unsigned int __r;
  __builtin_memcpy(&__r, &__f, 4);
  return __r;
}
_CCCL_DEVICE_API inline float __cccl_mars_f32FromBits32(unsigned int __u)
{
  float __r;
  __builtin_memcpy(&__r, &__u, 4);
  return __r;
}
_CCCL_DEVICE_API inline unsigned int __cccl_mars_sortF32(unsigned int __u)
{
  return __u ^ ((__u >> 31) ? ~0U : (1U << 31));
}
"""


def _atomic_body(op: str, tag: str, sig: str, old_body: str) -> str:
    """Build a portable replacement body for one generated atomic function.

    EVERY family needs replacement: even 32-bit ops pass the pointer operand with
    the 64-bit "l" input constraint (hard wall on htcc). Per-width native maps
    (all probed/standard CUDA builtins available on htcc):
      8/16-bit  : volatile approximations (cudf never uses them)
      32-bit    : native atomic* on unsigned*/int*/float*
      64-bit    : native atomic* on ull*/ll*/double* (bitwise via ull bit-cast)
      float min/max (32/64): sortable-integer CAS loop (no native float atomic min/max)
      b128      : neutralized (__trap; upstream static_assert-gated, cudf never uses)
    Signature shapes:
      load:  (backend, const _Type* __ptr, __unv<_Type>& __dst, order, tag, scope[, mmio])
      store: (backend, _Type* __ptr, __unv<_Type> __val, order, tag, scope[, mmio])
      exchange/fetch_*: (backend, _Type* __ptr, __unv<_Type>& __dst/__old, __unv<_Type> __op/__new, ...)
      compare_exchange: (backend, _Type* __ptr, __unv<_Type>& __dst, __unv<_Type> __cmp, __unv<_Type> __op, ...) -> bool
    """
    fence = ""
    m = re.search(r"(cuda::std::)?__cuda_atomic_ptx_maybe_sc_fence\([^;]*\);", old_body)
    if m:
        fence = m.group(0) + " "
    params = re.findall(r"__unv<_Type>&?\s+(__\w+)", sig)

    if tag == "b128":
        return ("{ __trap(); /* Mars HTHPCC port: 128-bit atomics unsupported "
                "(upstream static_assert-gated; never instantiated by cudf) */ }")

    # per-tag type table: (narrow, value_type, unsigned_ptr_type, signed_ptr_type, float_ptr_type)
    TABLE = {
        "b8":  (True,  "unsigned char",      "unsigned char*",      None, None),
        "u8":  (True,  "unsigned char",      "unsigned char*",      None, None),
        "s8":  (True,  "signed char",        "unsigned char*",      "signed char*", None),
        "b16": (True,  "unsigned short",     "unsigned short*",     None, None),
        "u16": (True,  "unsigned short",     "unsigned short*",     None, None),
        "s16": (True,  "signed short",       "unsigned short*",     "signed short*", None),
        "b32": (False, "unsigned int",       "unsigned int*",       None, None),
        "u32": (False, "unsigned int",       "unsigned int*",       None, None),
        "s32": (False, "int",                "unsigned int*",       "int*", None),
        "f32": (False, "float",              "unsigned int*",       None, "float*"),
        "b64": (False, "unsigned long long", "unsigned long long*", None, None),
        "u64": (False, "unsigned long long", "unsigned long long*", None, None),
        "s64": (False, "long long",          "unsigned long long*", "long long*", None),
        "f64": (False, "double",             "unsigned long long*", None, "double*"),
    }
    if tag not in TABLE:
        return old_body
    narrow, VT, uptr, sptr, fptr = TABLE[tag]
    is_float = fptr is not None
    U64 = "unsigned long long"

    def p_of():
        """Pointer cast target for the op (per op-category)."""
        return uptr  # default: unsigned-width pointer (bitwise ops, exchange, cas, add-unsigned)

    stmt = None
    if op == "load":
        stmt = f"{params[0] if params else '__dst'} = static_cast<__unv<_Type>>(*reinterpret_cast<const volatile {VT}*>(__ptr));"
    elif op == "store":
        v = params[0] if params else "__val"
        stmt = f"*reinterpret_cast<volatile {VT}*>(__ptr) = static_cast<{VT}>({v});"
    elif op == "exchange":
        old, new = (params[0], params[1]) if len(params) >= 2 else ("__old", "__new")
        if narrow:
            stmt = (f"{{ volatile {VT}* __mp = reinterpret_cast<volatile {VT}*>(__ptr); "
                    f"{old} = static_cast<__unv<_Type>>(*__mp); *__mp = static_cast<{VT}>({new}); }} "
                    f"/* Mars: non-atomic RMW approx (8/16-bit unused by cudf) */")
        elif is_float:
            stmt = (f"{old} = static_cast<__unv<_Type>>(atomicExch("
                    f"const_cast<{fptr}>(__ptr), static_cast<{VT}>({new})));")
        else:
            stmt = (f"{old} = static_cast<__unv<_Type>>(atomicExch("
                    f"const_cast<{uptr}>(__ptr), static_cast<{VT}>({new})));")
    elif op in ("fetch_add", "fetch_and", "fetch_or", "fetch_xor"):
        d = params[0] if params else "__dst"
        v = params[1] if len(params) >= 2 else "__op"
        builtin = {"fetch_add": "atomicAdd", "fetch_and": "atomicAnd",
                   "fetch_or": "atomicOr", "fetch_xor": "atomicXor"}[op]
        if narrow:
            sym = "+" if op == "fetch_add" else ("&" if op == "fetch_and" else ("|" if op == "fetch_or" else "^"))
            stmt = (f"{{ volatile {VT}* __mp = reinterpret_cast<volatile {VT}*>(__ptr); "
                    f"const {VT} __cur = *__mp; *__mp = static_cast<{VT}>(__cur {sym} static_cast<{VT}>({v})); "
                    f"{d} = static_cast<__unv<_Type>>(__cur); }} "
                    f"/* Mars: non-atomic RMW approx (8/16-bit unused by cudf) */")
        elif op == "fetch_add" and is_float:
            stmt = (f"{d} = static_cast<__unv<_Type>>(atomicAdd("
                    f"const_cast<{fptr}>(__ptr), static_cast<{VT}>({v})));")
        elif op == "fetch_add" and tag == "s32":
            stmt = (f"{d} = static_cast<__unv<_Type>>(atomicAdd("
                    f"const_cast<int*>(__ptr), static_cast<int>({v})));")
        elif op == "fetch_add" and tag == "s64":
            stmt = (f"{d} = static_cast<__unv<_Type>>(atomicAdd("
                    f"const_cast<long long*>(__ptr), static_cast<long long>({v})));")
        elif op == "fetch_add":
            stmt = (f"{d} = static_cast<__unv<_Type>>(atomicAdd("
                    f"const_cast<{uptr}>(__ptr), static_cast<{VT}>({v})));")
        else:  # bitwise and/or/xor: unsigned-width pointer, bit-cast value
            stmt = (f"{d} = static_cast<__unv<_Type>>({builtin}(const_cast<{uptr}>(__ptr), "
                    f"static_cast<{VT}>({v})));")
    elif op in ("fetch_min", "fetch_max"):
        d = params[0] if params else "__dst"
        v = params[1] if len(params) >= 2 else "__op"
        builtin = "atomicMin" if op == "fetch_min" else "atomicMax"
        cmp_op = "<" if op == "fetch_min" else ">"
        if narrow:
            stmt = (f"{{ volatile {VT}* __mp = reinterpret_cast<volatile {VT}*>(__ptr); "
                    f"const {VT} __cur = *__mp; const {VT} __cand = static_cast<{VT}>({v}); "
                    f"if (__cand {cmp_op} __cur) {{ *__mp = __cand; }} "
                    f"{d} = static_cast<__unv<_Type>>(__cur); }} "
                    f"/* Mars: non-atomic min/max approx (8/16-bit unused by cudf) */")
        elif is_float:
            # sortable-integer CAS loop (float bits -> total order)
            bits = "__cccl_mars_bits32" if tag == "f32" else "__cccl_mars_bits64"
            unbits = "__cccl_mars_f32FromBits32" if tag == "f32" else "__cccl_mars_f64FromBits64"
            sort = "__cccl_mars_sortF32" if tag == "f32" else "__cccl_mars_sortF64"
            ubits_t = "unsigned int" if tag == "f32" else U64
            shift = 31 if tag == "f32" else 63
            stmt = (f"{{ {ubits_t} __ob = {bits}(static_cast<{VT}>(*reinterpret_cast<const volatile {VT}*>(__ptr))); "
                    f"{ubits_t} __ns = {sort}({bits}(static_cast<{VT}>({v}))); "
                    f"{ubits_t} __os = {sort}(__ob); "
                    f"{ubits_t} __cs = (__os {cmp_op} __ns) ? __os : __ns; "
                    f"{ubits_t} __r = atomicCAS(const_cast<{ubits_t}*>(__ptr), __ob, __cs); "
                    f"while (__r != __ob) {{ __ob = __r; __os = {sort}(__ob); "
                    f"__cs = (__os {cmp_op} __ns) ? __os : __ns; "
                    f"__r = atomicCAS(const_cast<{ubits_t}*>(__ptr), __ob, __cs); }} "
                    f"{d} = static_cast<__unv<_Type>>({unbits}(__r)); }}")
        elif tag in ("s32", "s64"):
            stmt = (f"{d} = static_cast<__unv<_Type>>({builtin}(const_cast<{sptr}>(__ptr), "
                    f"static_cast<{VT}>({v})));")
        else:
            stmt = (f"{d} = static_cast<__unv<_Type>>({builtin}(const_cast<{uptr}>(__ptr), "
                    f"static_cast<{VT}>({v})));")
    elif op == "compare_exchange":
        dst = params[0] if len(params) >= 1 else "__dst"
        cmpv = params[1] if len(params) >= 2 else "__cmp"
        opv = params[2] if len(params) >= 3 else "__op"
        if narrow:
            stmt = (f"{{ volatile {VT}* __mp = reinterpret_cast<volatile {VT}*>(__ptr); "
                    f"const {VT} __c = static_cast<{VT}>({cmpv}); const {VT} __old = *__mp; "
                    f"if (__old == __c) {{ *__mp = static_cast<{VT}>({opv}); }} "
                    f"{dst} = static_cast<__unv<_Type>>(__old); "
                    f"return __old == __c; }} "
                    f"/* Mars: non-atomic CAS approx (8/16-bit unused by cudf) */")
        elif is_float:
            ubits_t = "unsigned int" if tag == "f32" else U64
            bits = "__cccl_mars_bits32" if tag == "f32" else "__cccl_mars_bits64"
            unbits = "__cccl_mars_f32FromBits32" if tag == "f32" else "__cccl_mars_f64FromBits64"
            stmt = (f"{{ const {ubits_t} __c = {bits}(static_cast<{VT}>({cmpv})); "
                    f"const {ubits_t} __r = atomicCAS(const_cast<{ubits_t}*>(__ptr), __c, "
                    f"{bits}(static_cast<{VT}>({opv}))); "
                    f"{dst} = static_cast<__unv<_Type>>({unbits}(__r)); return __r == __c; }}")
        else:
            stmt = (f"{{ const {uptr and VT} __c = static_cast<{VT}>({cmpv}); "
                    f"const {VT} __r = atomicCAS(const_cast<{uptr}>(__ptr), __c, static_cast<{VT}>({opv})); "
                    f"{dst} = static_cast<__unv<_Type>>(__r); return __r == __c; }}")
    else:
        return old_body

    if stmt is None:
        return old_body
    return "{ " + fence + stmt + " /* Mars HTHPCC port: native/volatile fallback */ }"


def patch_atomic_generated(root: Path) -> int:
    """cuda/std/__atomic/functions/cuda_ptx_generated.h: generated PTX atomic wrappers
    use 8/16-bit ("=h") and 64-bit ("=l") asm constraints = hard wall on htcc (eager
    constraint checking fires even for uninstantiated templates).

    Transform b8/b16/b64 family bodies in place:
      - b64 -> native htcc builtins (atomicExch/atomicCAS on unsigned long long*,
               volatile 64-bit load/store) -- probed working on the real machine.
      - b8/b16 -> volatile approximations (cudf does not use 8/16-bit atomics).
    b32 ("=r") and b128 (static_assert-gated) families untouched.
    """
    p = root / "cuda" / "std" / "__atomic" / "functions" / "cuda_ptx_generated.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if _ATOMIC_MARKER in src:
        print("  cuda_ptx_generated.h: already patched")
        return 0
    # Line-based block parser (brace-counting desyncs on `{}` inside bodies such as
    # `__thread_scope_block_tag{}`; the generated file has two body formats:
    #   single-line:  )\n{ stmts }
    #   multi-line:   )\n\n{\n  stmts\n}
    lines = src.splitlines(keepends=True)
    out = []
    i = 0
    n = 0
    helpers_inserted = False
    while i < len(lines):
        line = lines[i]
        if (line.lstrip().startswith("template <class _Type>")
                and i + 1 < len(lines)
                and lines[i + 1].lstrip().startswith("_CCCL_DEVICE_API")):
            op_m = re.match(r"\s*_CCCL_DEVICE_API (?:\w+ )?(__cuda_atomic_\w+)\(", lines[i + 1])
            op = op_m.group(1) if op_m else None
            # signature: lines[i+2 .. ] until a line whose rstrip ends with ')'
            j = i + 2
            sig_parts = []
            while j < len(lines) and not lines[j].rstrip().endswith(")"):
                sig_parts.append(lines[j])
                j += 1
            if j >= len(lines):
                out.append(line)
                i += 1
                continue
            sig_parts.append(lines[j])  # closing ')' line
            sig = "".join(sig_parts)
            wm = re.search(r"__cuda_atomic_operand_([a-z0-9]+)", sig)
            tag = wm.group(1) if wm else None
            # body: skip blank lines, then the '{' opener
            k = j + 1
            while k < len(lines) and lines[k].strip() == "":
                k += 1
            if k < len(lines) and lines[k].lstrip().startswith("{"):
                opener = lines[k]
                if opener.rstrip().endswith("}") and len(opener.strip()) > 1:
                    # single-line body: '{ ... }'
                    body = opener
                    k_end = k + 1
                else:
                    # multi-line body: collect until a line that is exactly '}'
                    body_lines = []
                    k_end = k
                    while k_end < len(lines) and lines[k_end].rstrip() != "}":
                        body_lines.append(lines[k_end])
                        k_end += 1
                    body = opener + "".join(body_lines) + (lines[k_end] if k_end < len(lines) else "")
                    k_end += 1
                # one-time helper insertion after the namespace opens
                if not helpers_inserted and any("_CCCL_BEGIN_NAMESPACE_CUDA_STD" in l for l in lines[:i]):
                    out.append(_ATOMIC_HELPERS)
                    helpers_inserted = True
                out.append(line)          # template line
                out.append(lines[i + 1])  # "_CCCL_DEVICE_API void NAME(" line
                out.extend(sig_parts)     # ALL signature param lines (lines[i+2..j])
                if tag in _CONVERTIBLE_TAGS and op:
                    # NOTE: op = "__cuda_atomic_load"; strip the FULL double-underscore
                    # prefix (single-underscore replace leaves "_load" -> op mismatch).
                    opname = op.lstrip("_").replace("cuda_atomic_", "")
                    new_body = _atomic_body(opname, tag, sig, body)
                    out.append(new_body + ("\n" if not new_body.endswith("\n") else ""))
                    n += 1
                else:
                    out.append(body)
                i = k_end
                continue
        out.append(line)
        i += 1
    if n:
        header = (f"/* {_ATOMIC_MARKER}: Mars HTHPCC port — b8/b16/b64 PTX atomic bodies\n"
                  " * replaced (htcc 32-bit-asm-only wall). b64 uses native htcc builtins\n"
                  " * (atomicExch/atomicCAS ull*, volatile 64-bit ld/st); b8/b16 use volatile\n"
                  " * approximations (unused by cudf). b32/b128 families untouched.\n"
                  " * Original preserved as cuda_ptx_generated.h.orig */\n")
        orig = p.with_suffix(".h.orig")
        if not orig.exists():
            orig.write_text(src)
        p.write_text(header + "".join(out))
    print(f"  cuda_ptx_generated.h: transformed {n} b8/b16/b64 body(ies)")
    return n


def patch_int128(root: Path) -> int:
    """W2 REVERSAL (no-op): the earlier global _CCCL_HAS_INT128()->0 forcing is
    RETRACTED. Probes (real machine, htcore1000) showed htcc rejects __int128
    only in expression/body contexts (declarations, initializers, casts, sizeof
    inside function bodies) while ACCEPTING it in type contexts (template
    arguments, namespace-scope typedefs). The global forcing broke two things
    the main libcudf build needs:
      * host g++ passes: cuda/std/__floating_point/storage.h gates the fp80_x86
        (x87 80-bit long double) storage type on _CCCL_HAS_INT128() -> with 0,
        fabs<long double>/copysign<long double>/bit_cast<long double> (pulled
        in unconditionally by fabsl via cuda/cmath) fail with "Unsupported
        floating point format" in EVERY host TU;
      * device passes: __unsigned_types/__signed_types lose the 128-bit entries
        -> cuda::std::make_unsigned<__int128> (instantiated via
        cudf/fixed_point/temporary.hpp numeric_limits<__int128_t>) hits an
        empty type list -> _CCCL_BUILTIN_TYPE_PACK_ELEMENT out-of-bounds.
    Natural detection (host g++ -> 1; htcc -> 1 via __SIZEOF_INT128__) is
    restored: build_cudf.sh phase_extract restores the pristine
    extended_data_types.h before this patcher runs. Residual htcc expression
    walls (e.g. numeric_limits<__int128>::max bodies on device-referenced
    templates, decimal128 device arithmetic) are handled per-site as the
    build surfaces them (see PROGRESS.md §9+).
    FLOAT128 stays forced to 0 (patch_f128): different reason (broken
    float128 builtin macros on htcc; cudf never uses __float128)."""
    print("  extended_data_types.h: int128 forcing RETRACTED (W2) -- natural detection kept")
    return 0


def patch_assert_wall(root: Path) -> int:
    """cuda/std/__cccl/assert.h (P11a): under NDEBUG, CCCL re-declares
    __assert_fail as _CCCL_HOST_DEVICE __attribute__((noreturn)) -- but htcc
    PREDEFINES __device__ __assert_fail (inline, with body: fprintf+trap) in
    __clang_hpcc_assert.h (auto-included in every htcc TU). clang-cuda rejects
    the execution-space overload of an identical signature:
      "error: __host__ __device__ function '__assert_fail' cannot overload
       __device__ function '__assert_fail'"
    -> every .cu device pass dies at parse time (this was the JIT-fragment
    wall AND the main libcudf wall). Fix: skip CCCL's re-declaration under
    __HPCCCC__ (htcc device compilation). Device asserts then resolve to the
    htcc builtin (same signature, same semantics: message + trap); _CCCL_VERIFY
    (unconditional) and _CCCL_ASSERT (debug) both work. Host passes (g++,
    __HPCCCC__ undefined) keep the upstream declaration untouched."""
    p = root / "cuda" / "std" / "__cccl" / "assert.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port (P11a)" in src:
        print("  assert.h: P11a already applied")
        return 0
    anchor_open = '// Reintroduce the __assert_fail / __assert_rtn declaration\nextern "C" {'
    if anchor_open not in src:
        print("  assert.h: P11a open anchor missing -- skip")
        return 0
    guard_open = (
        '// Reintroduce the __assert_fail / __assert_rtn declaration\n'
        '#    if !defined(__HPCCCC__) // Mars HTHPCC port (P11a): htcc predefines '
        '__device__ __assert_fail (inline, with body) in __clang_hpcc_assert.h; '
        're-declaring it _CCCL_HOST_DEVICE clashes (clang-cuda rejects '
        'execution-space overloads of identical signatures). Skip under htcc; '
        'device asserts resolve to the builtin. Host passes keep upstream.'
        '\nextern "C" {')
    src = src.replace(anchor_open, guard_open, 1)
    anchor_close = '#    endif // !_CCCL_OS(APPLE)\n}\n#  endif // NDEBUG'
    if anchor_close not in src:
        print("  assert.h: P11a close anchor missing -- skip")
        return 0
    guard_close = ('#    endif // !_CCCL_OS(APPLE)\n}\n'
                   '#    endif // !defined(__HPCCCC__) // Mars HTHPCC port (P11a)\n'
                   '#  endif // NDEBUG')
    src = src.replace(anchor_close, guard_close, 1)
    p.write_text(src)
    print("  assert.h: P11a applied (NDEBUG __assert_fail re-declaration gated on !__HPCCCC__)")
    return 1


def patch_assert_host_impl(root: Path) -> int:
    """cuda/std/__cccl/assert.h (P11b): under htcc passes the builtin
    __assert_fail is __device__-ONLY (__clang_hpcc_assert.h). _CCCL_VERIFY
    (unconditional) inside constexpr/host function bodies compiled by htcc
    expands to _CCCL_ASSERT_IMPL_HOST -> __assert_fail(...) from __host__
    context -> "call to __device__ function from __host__ function" ->
    "no matching function for call to '__assert_fail'" (device_ref.h:58 et al).
    Fix: _CCCL_ASSERT_IMPL_HOST -> ((void)0) under __HPCCCC__ (host-side
    asserts inert in htcc passes; the g++ host pass -- no __HPCCCC__ -- keeps
    the upstream implementation; device asserts use the builtin via
    _CCCL_ASSERT_IMPL_DEVICE, which is correct)."""
    p = root / "cuda" / "std" / "__cccl" / "assert.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port (P11b)" in src:
        print("  assert.h: P11b already applied")
        return 0
    old = ("#    define _CCCL_ASSERT_IMPL_HOST(expression, message)      \\\n"
           "      _CCCL_BUILTIN_EXPECT(static_cast<bool>(expression), 1) \\\n"
           "      ? (void) 0 : __assert_fail(message, __FILE__, __LINE__, __func__)")
    new = ("#    if defined(__HPCCCC__) // Mars HTHPCC port (P11b): htcc builtin "
           "__assert_fail is __device__-only; host-context _CCCL_VERIFY calls "
           "would mismatch. Host asserts inert in htcc passes; g++ host pass "
           "(no __HPCCCC__) keeps upstream.\n"
           "#      define _CCCL_ASSERT_IMPL_HOST(expression, message) ((void) 0)\n"
           "#    else\n"
           "#    define _CCCL_ASSERT_IMPL_HOST(expression, message)      \\\n"
           "      _CCCL_BUILTIN_EXPECT(static_cast<bool>(expression), 1) \\\n"
           "      ? (void) 0 : __assert_fail(message, __FILE__, __LINE__, __func__)\n"
           "#    endif")
    if old not in src:
        print("  assert.h: P11b anchor missing -- SKIP (inspect manually)")
        return 0
    p.write_text(src.replace(old, new, 1))
    print("  assert.h: P11b applied (_CCCL_ASSERT_IMPL_HOST inert under __HPCCCC__)")
    return 1


def patch_bit_reverse_int128(root: Path) -> int:
    """cuda/std/__bit/bit_reverse.h (P14b): the __uint128_t branch carries
    CONCRETE __uint128_t constexpr initializers (__c1..__c6) inside the
    bit_reverse template body. htcc analyzes such concrete int128 constructs
    even when the template is uninstantiated (the mul_overflow include-time
    pattern) -> "Int128 or UInt128 is not supported" in every TU including
    cuda/bit (cudf/utilities/bit.hpp). Remove the branch textually under
    __HPCCCC__; bit_reverse<128-bit> then has no matching branch (a
    decimal128 device gap -- no known caller)."""
    p = root / "cuda" / "std" / "__bit" / "bit_reverse.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port (P14b)" in src:
        print("  bit_reverse.h: P14b already applied")
        return 0
    old = ("#if _CCCL_HAS_INT128()\n"
           "  else if constexpr (sizeof(_Tp) == sizeof(__uint128_t))\n")
    new = ("// Mars HTHPCC port (P14b): concrete __uint128_t constexpr initializers below\n"
           "// are analyzed eagerly by htcc even uninstantiated (mul_overflow pattern);\n"
           "// branch removed under htcc -- bit_reverse<128-bit> = decimal128 device gap.\n"
           "#if _CCCL_HAS_INT128() && !defined(__HPCCCC__)\n"
           "  else if constexpr (sizeof(_Tp) == sizeof(__uint128_t))\n")
    if old not in src:
        print("  bit_reverse.h: P14b anchor missing -- SKIP (inspect manually)")
        return 0
    p.write_text(src.replace(old, new, 1))
    print("  bit_reverse.h: P14b applied (__uint128_t branch gated off under __HPCCCC__)")
    return 1


_P12_MARKER = "Mars HTHPCC port (P12"

_P12_GATE_ADD = """#if defined(__HPCCCC__)
  // Mars HTHPCC port (P12): htcc rejects the inline PTX (add.cc/addc), the
  // 'l'/'h' register constraints and __int128 expressions used by the upstream
  // device paths. 128-bit types: trap (decimal128 device overflow arithmetic is
  // an honest platform gap; see COVERAGE.md). <=64-bit: the pure-C generic
  // implementation. Host passes (__HPCCCC__ undefined) keep the upstream body.
  if constexpr (sizeof(_Tp) > 8)
  {
    __builtin_trap();
  }
  else
  {
    return ::cuda::__add_overflow_generic_impl(__lhs, __rhs);
  }
#else
"""

_P12_GATE_SUB = """#if defined(__HPCCCC__)
  // Mars HTHPCC port (P12): htcc rejects the inline PTX (sub.cc/subc), the
  // 'l'/'h' register constraints and __int128 expressions used by the upstream
  // device paths. 128-bit types: trap (decimal128 device overflow arithmetic is
  // an honest platform gap; see COVERAGE.md). <=64-bit: the pure-C generic
  // implementation. Host passes (__HPCCCC__ undefined) keep the upstream body.
  if constexpr (sizeof(_Tp) > 8)
  {
    __builtin_trap();
  }
  else
  {
    return ::cuda::__sub_overflow_generic_impl(__lhs, __rhs);
  }
#else
"""

_P12_MUL_OVERFLOW_GATE = """#if defined(__HPCCCC__)
  // Mars HTHPCC port (P12): 64/128-bit multiply overflow -- the upcast target
  // (__int128 via __make_nbit_int_t<128>) and the __cccl_uintmax_t product are
  // unavailable on htcc (no __int128 arithmetic). Trap; <64-bit operands keep
  // the pure-C upcast path below. decimal64/128 device multiply = gap.
  if constexpr (sizeof(_Lhs) >= 8 || sizeof(_Rhs) >= 8)
  {
    __builtin_trap();
  }
  else
#endif
"""

_P12_MUL_HI_GATE = """#if defined(__HPCCCC__)
  // Mars HTHPCC port (P12): 128-bit mul_hi -- no __int128 on htcc; trap. 64-bit
  // is excluded from the __int128 upcast branch (falls through to the pure-C
  // __mul_hi_fallback with a 32-bit half split, which htcc compiles fine).
  if constexpr (sizeof(_Tp) > sizeof(int64_t))
  {
    __builtin_trap();
  }
  else if constexpr (sizeof(_Tp) < sizeof(int64_t))
#else
  if constexpr (sizeof(_Tp) < sizeof(int64_t) || (sizeof(_Tp) == sizeof(int64_t) && _CCCL_HAS_INT128()))
#endif
"""

_P12_SAT_HELPER = """// ============================================================================
// Mars HTHPCC port (P12e): generic saturating cast in pure C. htcc rejects the
// cvt.sat.* PTX mnemonics and the 'h'/'l' register constraints used by the
// upstream device implementations below. Saturating semantics:
// clamp(__x, min(_To), max(_To)). 128-bit sources trap (no __int128 on htcc).
template <class _To, class _From>
[[nodiscard]] _CCCL_DEVICE_API _To __cccl_mars_saturating_cast(_From __x) noexcept
{
  if constexpr (sizeof(_From) > 8)
  {
    __builtin_trap();
  }
  else if constexpr (sizeof(_To) >= sizeof(_From) && is_signed_v<_To> == is_signed_v<_From>)
  {
    return static_cast<_To>(__x);
  }
  else if constexpr (is_signed_v<_From>)
  {
    if constexpr (sizeof(_From) <= 4)
    {
      const int __v = static_cast<int>(__x);
      if constexpr (is_signed_v<_To>)
      {
        constexpr auto __lo = static_cast<int>(::cuda::std::numeric_limits<_To>::min());
        constexpr auto __hi = static_cast<int>(::cuda::std::numeric_limits<_To>::max());
        return __v < __lo ? static_cast<_To>(__lo)
                          : (__v > __hi ? static_cast<_To>(__hi) : static_cast<_To>(__v));
      }
      else
      {
        // unsigned target: compare the upper bound in the uint64 domain (it may
        // exceed int, e.g. uint32 max). __v < 0 short-circuits first.
        constexpr auto __himax = static_cast<uint64_t>(::cuda::std::numeric_limits<_To>::max());
        return __v < 0 ? static_cast<_To>(0)
                       : (static_cast<uint64_t>(__v) > __himax
                              ? static_cast<_To>(::cuda::std::numeric_limits<_To>::max())
                              : static_cast<_To>(__v));
      }
    }
    else
    {
      const int64_t __v = static_cast<int64_t>(__x);
      if constexpr (is_signed_v<_To>)
      {
        constexpr auto __lo = static_cast<int64_t>(::cuda::std::numeric_limits<_To>::min());
        constexpr auto __hi = static_cast<int64_t>(::cuda::std::numeric_limits<_To>::max());
        return __v < __lo ? static_cast<_To>(__lo)
                          : (__v > __hi ? static_cast<_To>(__hi) : static_cast<_To>(__v));
      }
      else
      {
        constexpr auto __himax = static_cast<uint64_t>(::cuda::std::numeric_limits<_To>::max());
        return __v < 0 ? static_cast<_To>(0)
                       : (static_cast<uint64_t>(__v) > __himax
                              ? static_cast<_To>(::cuda::std::numeric_limits<_To>::max())
                              : static_cast<_To>(__v));
      }
    }
  }
  else
  {
    if constexpr (sizeof(_From) <= 4)
    {
      const unsigned __v = static_cast<unsigned>(__x);
      if constexpr (is_signed_v<_To>)
      {
        constexpr auto __hi = static_cast<unsigned>(::cuda::std::numeric_limits<_To>::max());
        return __v > __hi ? static_cast<_To>(__hi) : static_cast<_To>(__v);
      }
      else
      {
        constexpr auto __himax = static_cast<unsigned>(::cuda::std::numeric_limits<_To>::max());
        return __v > __himax ? static_cast<_To>(__himax) : static_cast<_To>(__v);
      }
    }
    else
    {
      const uint64_t __v = static_cast<uint64_t>(__x);
      if constexpr (is_signed_v<_To>)
      {
        constexpr auto __hi = static_cast<uint64_t>(::cuda::std::numeric_limits<_To>::max());
        return __v > __hi ? static_cast<_To>(__hi) : static_cast<_To>(__v);
      }
      else
      {
        constexpr auto __himax = static_cast<uint64_t>(::cuda::std::numeric_limits<_To>::max());
        return __v > __himax ? static_cast<_To>(__himax) : static_cast<_To>(__v);
      }
    }
  }
}

"""

_P12_SAT_GATE = """#if defined(__HPCCCC__)
  // Mars HTHPCC port (P12e): pure-C clamp (htcc rejects cvt.sat.* PTX + 'h'/'l').
  return ::cuda::std::__cccl_mars_saturating_cast<_To>(__x);
#else
"""


def _p12_match_brace(src: str, open_idx: int) -> int:
    """Index of the '}' matching the '{' at open_idx (skips strings/comments)."""
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"':
            i += 1
            while i < n and src[i] != '"':
                if src[i] == '\\':
                    i += 1
                i += 1
        elif c == "'":
            i += 1
            while i < n and src[i] != "'":
                if src[i] == '\\':
                    i += 1
                i += 1
        elif c == '/' and i + 1 < n and src[i + 1] == '/':
            while i < n and src[i] != '\n':
                i += 1
            continue
        elif c == '/' and i + 1 < n and src[i + 1] == '*':
            i += 2
            while i + 1 < n and not (src[i] == '*' and src[i + 1] == '/'):
                i += 1
            i += 1
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("P12: unbalanced braces")


def _p12_patch_saturating_cast(p: Path) -> int:
    src = p.read_text()
    if _P12_MARKER in src:
        print("  saturating_cast.h: P12e already applied")
        return 0
    n = 0
    # include for numeric_limits
    inc_anchor = "#include <cuda/std/cstdint>\n"
    if inc_anchor in src and "#include <cuda/std/limits>" not in src:
        src = src.replace(inc_anchor, inc_anchor + "#include <cuda/std/limits> // Mars HTHPCC port (P12e)\n", 1)
        n += 1
    # helper before the first device function
    first_anchor = ("_CCCL_TEMPLATE(class _To, class _From)\n"
                    "_CCCL_REQUIRES((sizeof(_To) == sizeof(int8_t)))\n"
                    "[[nodiscard]] _CCCL_DEVICE_API _To __saturating_cast_impl_device(_From __x, int) noexcept\n"
                    "{")
    if first_anchor in src:
        src = src.replace(first_anchor, _P12_SAT_HELPER + first_anchor, 1)
        n += 1
    else:
        print("  saturating_cast.h: P12e first-function anchor missing -- skip")
        return n
    # gate every device function body
    sigs = ["__saturating_cast_impl_device(_From __x, int) noexcept\n{",
            "__saturating_cast_impl_device(_From __x, long) noexcept\n{"]
    pos = 0
    count = 0
    while True:
        found = None
        found_sig = None
        for sig in sigs:
            i = src.find(sig, pos)
            if i != -1 and (found is None or i < found):
                found = i
                found_sig = sig  # track the MATCHED sig (loop var rebinds!)
        if found is None:
            break
        open_brace = found + len(found_sig) - 1
        close_brace = _p12_match_brace(src, open_brace)
        # insert gate after '{' and #endif before matching '}'
        src = (src[:open_brace + 1] + "\n" + _P12_SAT_GATE +
               src[open_brace + 1:close_brace] +
               "#endif // Mars HTHPCC port (P12e)\n" + src[close_brace:])
        pos = close_brace + len("#endif // Mars HTHPCC port (P12e)\n") + 1
        count += 1
    p.write_text(src)
    print(f"  saturating_cast.h: P12e applied (helper + {count} device function gates + include)")
    return n + count


def patch_int128_device_walls(root: Path) -> int:
    """P12: neutralize the htcc-dead 128-bit/asm paths in CCCL numeric headers
    (device passes only; host passes keep the full upstream implementation).

    Evidence (real machine, htcore1000 probes + main build errors):
      * htcc rejects __int128/__uint128_t in expression/body contexts (locals,
        initializers, casts, arithmetic, sizeof) but accepts them in type
        contexts (template arguments, namespace typedefs, parameter passing,
        struct member copy).
      * htcc rejects inline PTX mnemonics (add.cc/addc/sub.cc/cvt.sat.*) and
        the 'l'/'h' register constraints -- even with valid 32-bit constraints.
      * The pure-C generic implementations (__add/__sub_overflow_generic_impl,
        the __mul_hi_fallback 32-bit half split, upcast-to-<=64-bit paths) are
        fine on htcc.

    Surgery (all gated on __HPCCCC__ = htcc device compilation):
      add_overflow.h / sub_overflow.h : device entry -> trap for >64-bit types,
        pure-C generic impl for <=64-bit (upstream body kept for host/other).
      mul_overflow.h : __mul_overflow_generic -> trap for >=64-bit operands
        (upcast target __int128 unavailable); <64-bit keeps the pure-C upcast.
      mul_hi.h : 128-bit -> trap; 64-bit excluded from the __int128 upcast
        branch (falls to the pure-C fallback).
      saturating_cast.h : pure-C clamp helper (__cccl_mars_saturating_cast)
        replaces the cvt.sat.* asm bodies of all device implementations.
    Idempotent via the 'Mars HTHPCC port (P12' marker."""
    total = 0

    def patch_file(rel: str, old: str, new: str, label: str) -> None:
        nonlocal total
        p = root / rel
        if not p.exists():
            print(f"  skip (missing): {p}")
            return
        src = p.read_text()
        if _P12_MARKER in src:
            print(f"  {label}: P12 already applied")
            return
        if old not in src:
            print(f"  {label}: P12 anchor missing -- SKIP (inspect manually)")
            return
        p.write_text(src.replace(old, new, 1))
        print(f"  {label}: P12 applied")
        total += 1

    # --- add_overflow.h: gate __add_overflow_device body -----------------------
    ao = root / "cuda" / "__numeric" / "add_overflow.h"
    if ao.exists() and _P12_MARKER not in ao.read_text():
        src = ao.read_text()
        o1 = ("[[nodiscard]] _CCCL_DEVICE_API overflow_result<_Tp> __add_overflow_device(_Tp __lhs, _Tp __rhs) noexcept\n"
              "{\n"
              "  if constexpr (::cuda::std::is_unsigned_v<_Tp>)")
        n1 = ("[[nodiscard]] _CCCL_DEVICE_API overflow_result<_Tp> __add_overflow_device(_Tp __lhs, _Tp __rhs) noexcept\n"
              "{\n" + _P12_GATE_ADD +
              "  if constexpr (::cuda::std::is_unsigned_v<_Tp>)")
        o2 = ("      // For 32 and 64 bit ints, this seems to be the more efficient path.\n"
              "      return ::cuda::__add_overflow_generic_impl(__lhs, __rhs);\n"
              "    }\n"
              "  }\n"
              "}\n"
              "\n"
              "#endif // _CCCL_DEVICE_COMPILATION()")
        # NOTE: the '#endif Mars P12' MUST sit BEFORE the function-closing '}'
        # (the '}' closes the function body in BOTH preprocessor branches; the
        # #else region -- original body incl. its closing braces -- is skipped
        # under __HPCCCC__, so a trailing #endif would leave the body unclosed).
        n2 = ("      // For 32 and 64 bit ints, this seems to be the more efficient path.\n"
              "      return ::cuda::__add_overflow_generic_impl(__lhs, __rhs);\n"
              "    }\n"
              "  }\n"
              "#endif // Mars HTHPCC port (P12)\n"
              "}\n"
              "\n"
              "#endif // _CCCL_DEVICE_COMPILATION()")
        if o1 in src and o2 in src:
            src = src.replace(o1, n1, 1).replace(o2, n2, 1)
            ao.write_text(src)
            print("  add_overflow.h: P12 applied")
            total += 1
        else:
            print(f"  add_overflow.h: P12 anchor missing (o1={o1 in src} o2={o2 in src}) -- SKIP")

    # --- sub_overflow.h: gate __sub_overflow_device body -----------------------
    so = root / "cuda" / "__numeric" / "sub_overflow.h"
    if so.exists() and _P12_MARKER not in so.read_text():
        src = so.read_text()
        o1 = ("[[nodiscard]] _CCCL_DEVICE_API overflow_result<_Tp> __sub_overflow_device(_Tp __lhs, _Tp __rhs) noexcept\n"
              "{\n"
              "  if constexpr (::cuda::std::is_unsigned_v<_Tp>)")
        n1 = ("[[nodiscard]] _CCCL_DEVICE_API overflow_result<_Tp> __sub_overflow_device(_Tp __lhs, _Tp __rhs) noexcept\n"
              "{\n" + _P12_GATE_SUB +
              "  if constexpr (::cuda::std::is_unsigned_v<_Tp>)")
        o2 = ("      // For 32 and 64 bit types, this seems to be the more efficient path.\n"
              "      return ::cuda::__sub_overflow_generic_impl(__lhs, __rhs);\n"
              "    }\n"
              "  }\n"
              "}\n"
              "\n"
              "#endif // _CCCL_DEVICE_COMPILATION()")
        n2 = ("      // For 32 and 64 bit types, this seems to be the more efficient path.\n"
              "      return ::cuda::__sub_overflow_generic_impl(__lhs, __rhs);\n"
              "    }\n"
              "  }\n"
              "#endif // Mars HTHPCC port (P12)\n"
              "}\n"
              "\n"
              "#endif // _CCCL_DEVICE_COMPILATION()")
        if o1 in src and o2 in src:
            src = src.replace(o1, n1, 1).replace(o2, n2, 1)
            so.write_text(src)
            print("  sub_overflow.h: P12 applied")
            total += 1
        else:
            print(f"  sub_overflow.h: P12 anchor missing (o1={o1 in src} o2={o2 in src}) -- SKIP")

    # --- mul_overflow.h: WHOLE-CHAIN preprocessor wrap in __mul_overflow_generic --
    # Probe evidence (real machine): htcc analyzes the concrete int128 constructs
    # (__cccl_uintmax_t braced-inits, sizeof(__cccl_uintmax_t)) inside this
    # template body EVEN UNINSTANTIATED (include-only repro fails at the signed
    # branch; if-constexpr discarding does NOT protect). The add/sub_overflow
    # whole-body preprocessor wrap is the proven pattern: under __HPCCCC__ the
    # int128 branches never reach the frontend; <64-bit operands keep the
    # pure-C upcast path; >=64-bit trap.
    mo = root / "cuda" / "__numeric" / "mul_overflow.h"
    if mo.exists() and _P12_MARKER not in mo.read_text():
        src = mo.read_text()
        o = ("using ::cuda::std::is_signed_v;\n"
             "\n"
             "  // If there is a wider type available, upcast the operands and check for overflow\n"
             "  if constexpr (sizeof(_Lhs) < sizeof(__cccl_uintmax_t) && sizeof(_Rhs) < sizeof(__cccl_uintmax_t))\n"
             "  {\n"
             "    constexpr auto __max_nbits = ::cuda::std::max(__num_bits_v<_Lhs>, __num_bits_v<_Rhs>);\n"
             "    using _Up           = ::cuda::std::__make_nbit_int_t<2 * __max_nbits, is_signed_v<_Lhs> || is_signed_v<_Rhs>>;\n"
             "    const auto __result = static_cast<_Up>(__lhs) * static_cast<_Up>(__rhs);\n"
             "    return ::cuda::overflow_cast<_Result>(__result);\n"
             "  }\n"
             "  else if constexpr (is_signed_v<_Lhs> || is_signed_v<_Rhs>)\n"
             "  {\n"
             "    constexpr auto __min = ::cuda::std::numeric_limits<_Result>::min();\n"
             "    constexpr auto __max = ::cuda::std::numeric_limits<_Result>::max();\n"
             "\n"
             "    const auto __negative_result =\n"
             "      (::cuda::std::cmp_greater_equal(__lhs, 0) != ::cuda::std::cmp_greater_equal(__rhs, 0));\n"
             "    const auto __ulhs        = __cccl_uintmax_t{::cuda::uabs(__lhs)};\n"
             "    const auto __urhs        = __cccl_uintmax_t{::cuda::uabs(__rhs)};\n"
             "    const auto __uresult_lo  = __ulhs * __urhs;\n"
             "    const auto __uresult_hi  = ::cuda::mul_hi(__ulhs, __urhs);\n"
             "    const auto __uresult_max = __cccl_uintmax_t{::cuda::uabs((__negative_result) ? __min : __max)};\n"
             "\n"
             "    const auto __result = static_cast<_Result>((__negative_result) ? ::cuda::neg(__uresult_lo) : __uresult_lo);\n"
             "    return {__result, __uresult_hi != 0 || __uresult_lo > __uresult_max};\n"
             "  }\n"
             "  else\n"
             "  {\n"
             "    const auto [__result, __overflow] = ::cuda::overflow_cast<_Result>(__lhs * __rhs);\n"
             "    return {__result, __overflow || ::cuda::mul_hi(__cccl_uintmax_t{__lhs}, __cccl_uintmax_t{__rhs}) != 0};\n"
             "  }\n"
             "}")
        n = ("using ::cuda::std::is_signed_v;\n"
             "\n"
             "#if defined(__HPCCCC__)\n"
             "  // Mars HTHPCC port (P12): the int128-based branches below are removed at the\n"
             "  // PREPROCESSOR level. htcc analyzes concrete int128 constructs inside this\n"
             "  // template body even when uninstantiated (include-time \"Int128 not supported\"\n"
             "  // errors; if-constexpr discarding does NOT protect -- probe-verified).\n"
             "  // <64-bit operands: the pure-C upcast path (upcast target <= 64-bit).\n"
             "  // >=64-bit operands: trap -- decimal64/128 device multiply is an honest\n"
             "  // platform gap (no __int128 arithmetic on htcc; see COVERAGE.md).\n"
             "  if constexpr (sizeof(_Lhs) < 8 && sizeof(_Rhs) < 8)\n"
             "  {\n"
             "    constexpr auto __max_nbits = ::cuda::std::max(__num_bits_v<_Lhs>, __num_bits_v<_Rhs>);\n"
             "    using _Up           = ::cuda::std::__make_nbit_int_t<2 * __max_nbits, is_signed_v<_Lhs> || is_signed_v<_Rhs>>;\n"
             "    const auto __result = static_cast<_Up>(__lhs) * static_cast<_Up>(__rhs);\n"
             "    return ::cuda::overflow_cast<_Result>(__result);\n"
             "  }\n"
             "  __builtin_trap();\n"
             "#else\n"
             "  // If there is a wider type available, upcast the operands and check for overflow\n"
             "  if constexpr (sizeof(_Lhs) < sizeof(__cccl_uintmax_t) && sizeof(_Rhs) < sizeof(__cccl_uintmax_t))\n"
             "  {\n"
             "    constexpr auto __max_nbits = ::cuda::std::max(__num_bits_v<_Lhs>, __num_bits_v<_Rhs>);\n"
             "    using _Up           = ::cuda::std::__make_nbit_int_t<2 * __max_nbits, is_signed_v<_Lhs> || is_signed_v<_Rhs>>;\n"
             "    const auto __result = static_cast<_Up>(__lhs) * static_cast<_Up>(__rhs);\n"
             "    return ::cuda::overflow_cast<_Result>(__result);\n"
             "  }\n"
             "  else if constexpr (is_signed_v<_Lhs> || is_signed_v<_Rhs>)\n"
             "  {\n"
             "    constexpr auto __min = ::cuda::std::numeric_limits<_Result>::min();\n"
             "    constexpr auto __max = ::cuda::std::numeric_limits<_Result>::max();\n"
             "\n"
             "    const auto __negative_result =\n"
             "      (::cuda::std::cmp_greater_equal(__lhs, 0) != ::cuda::std::cmp_greater_equal(__rhs, 0));\n"
             "    const auto __ulhs        = __cccl_uintmax_t{::cuda::uabs(__lhs)};\n"
             "    const auto __urhs        = __cccl_uintmax_t{::cuda::uabs(__rhs)};\n"
             "    const auto __uresult_lo  = __ulhs * __urhs;\n"
             "    const auto __uresult_hi  = ::cuda::mul_hi(__ulhs, __urhs);\n"
             "    const auto __uresult_max = __cccl_uintmax_t{::cuda::uabs((__negative_result) ? __min : __max)};\n"
             "\n"
             "    const auto __result = static_cast<_Result>((__negative_result) ? ::cuda::neg(__uresult_lo) : __uresult_lo);\n"
             "    return {__result, __uresult_hi != 0 || __uresult_lo > __uresult_max};\n"
             "  }\n"
             "  else\n"
             "  {\n"
             "    const auto [__result, __overflow] = ::cuda::overflow_cast<_Result>(__lhs * __rhs);\n"
             "    return {__result, __overflow || ::cuda::mul_hi(__cccl_uintmax_t{__lhs}, __cccl_uintmax_t{__rhs}) != 0};\n"
             "  }\n"
             "#endif // Mars HTHPCC port (P12)\n"
             "}")
        if o in src:
            mo.write_text(src.replace(o, n, 1))
            print("  mul_overflow.h: P12 applied (whole-chain wrap)")
            total += 1
        else:
            print("  mul_overflow.h: P12 anchor missing -- SKIP (inspect manually)")

    # --- mul_hi.h: trap + branch-condition gate ---------------------------------
    patch_file("cuda/__cmath/mul_hi.h",
               "  if constexpr (sizeof(_Tp) < sizeof(int64_t) || (sizeof(_Tp) == sizeof(int64_t) && _CCCL_HAS_INT128()))\n"
               "  {\n"
               "    constexpr auto __bits = ::cuda::std::__num_bits_v<_Tp>;",
               _P12_MUL_HI_GATE +
               "  {\n"
               "    constexpr auto __bits = ::cuda::std::__num_bits_v<_Tp>;",
               "mul_hi.h")

    # --- saturating_cast.h: pure-C clamp ----------------------------------------
    sc = root / "cuda" / "std" / "__numeric" / "saturating_cast.h"
    if sc.exists():
        total += _p12_patch_saturating_cast(sc)

    print(f"  P12 total files patched: {total}")
    return total


def patch_attributes_dedup(root: Path, bridge_header: str) -> int:
    """cuda/__device/attributes.h: the platform bridge maps many unsupported
    cudaDevAttr* values to the SAME hcDeviceAttributeUnknow enum (47 mappings in
    cuda_to_hpcc_hcr_adaptor.h), so attributes.h's per-attribute
    `template <> struct __dev_attr<::cudaDevAttrX>` specializations collapse onto
    duplicate template arguments -> 'redefinition of __dev_attr<hcDeviceAttributeUnknow>'.
    Fix: #if 0 every specialization whose argument is in the collision set (these
    attributes are never queried at runtime on this platform)."""
    bh = Path(bridge_header)
    if not bh.exists():
        print(f"  skip (bridge header missing): {bridge_header}")
        return 0
    bsrc = bh.read_text()
    # (a) attributes the bridge maps to the single hcDeviceAttributeUnknow enum
    #     (duplicate template specializations), and
    # (b) attributes the bridge does not define at all (undeclared identifiers,
    #     e.g. cudaDevAttrIpcEventSupport).
    unknow = set(re.findall(r"#\s*define\s+(cudaDevAttr\w+)\s+hcDeviceAttributeUnknow\b", bsrc))
    defined = set(re.findall(r"#\s*define\s+(cudaDevAttr\w+)\b", bsrc))
    p = root / "cuda" / "__device" / "attributes.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    attrs_in_h = set(re.findall(r"cudaDevAttr\w+", p.read_text()))
    collide = unknow | (attrs_in_h - defined)
    if not collide:
        print("  attributes.h: no collision/undeclared mappings found")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port: attribute specialization dedup" in src:
        print("  attributes.h: already patched")
        return 0
    n = 0
    def repl(m):
        nonlocal n
        arg = m.group(1) or m.group(2)
        if arg in collide:
            n += 1
            return ("/* Mars HTHPCC port: attribute specialization dedup -- deleted "
                    "(maps to hcDeviceAttributeUnknow / undeclared in bridge; "
                    "never queried at runtime) */\n")
        return m.group(0)
    # Pass 1: compound-body specializations ({\n static constexpr type x = ...; ... \n};)
    #         -- match to the column-0 closing "};" (first inner ";" would leave
    #         orphaned members). The "\{\n" anchor excludes simple "{};" specializations
    #         (without it, ".*?" over-spans from a simple spec to a far-away "};",
    #         swallowing #if/#endif directives).
    src2 = re.sub(
        r"template <>\s*\nstruct __dev_attr<::(cudaDevAttr\w+)>[^;]*\{\n.*?\n\};\s*",
        repl, src, flags=re.S)
    # Pass 2: simple specializations (base clause + "{};")
    src2 = re.sub(
        r"template <>\s*\nstruct __dev_attr<::(cudaDevAttr\w+)>[^;]*;\s*",
        repl, src2)
    # Pass 3: type-alias + instance lines referencing deduped attributes
    #   (using X_t = __dev_attr<::cudaDevAttrY>; inline constexpr X_t X{};)
    def repl_alias(m):
        nonlocal n
        if m.group(2) in collide:
            n += 1
            return ("/* Mars HTHPCC port: attribute alias dedup -- deleted "
                    "(undeclared/hcDeviceAttributeUnknow in bridge) */\n")
        return m.group(0)
    src2 = re.sub(
        r"using (\w+) = __dev_attr<::(cudaDevAttr\w+)>;\s*\ninline constexpr \1 (\w+)\{\};\s*\n",
        repl_alias, src2)
    if n:
        p.write_text(src2)
    print(f"  attributes.h: deduped {n} specialization(s) ({len(collide)} collision/undeclared)")
    return n


def patch_atomic_fences(root: Path) -> int:
    """cuda_ptx_generated.h __cuda_atomic_fence/__cuda_atomic_membar: pure PTX
    instruction asm (fence.sc.gpu / membar.cta / ...) -- htcc's assembler rejects
    these PTX mnemonics ("invalid instruction"; no constraint involved). Replace
    with the native htcc fence builtins (probed working):
      fence.*.cta / membar.cta        -> __threadfence_block()
      fence.*.gpu / membar.gl         -> __threadfence()
      fence.*.sys / membar.sys        -> __threadfence_system()
      fence.*.cluster                 -> __threadfence()  (no clusters here)
    """
    p = root / "cuda" / "std" / "__atomic" / "functions" / "cuda_ptx_generated.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port: native fence builtins" in src:
        print("  atomic fences: already patched")
        return 0
    n = 0
    mapping = [
        (r'asm volatile\("fence\.(?:sc|acq_rel)\.cta;" ::: "memory"\)', "__threadfence_block()"),
        (r'asm volatile\("fence\.(?:sc|acq_rel)\.cluster;" ::: "memory"\)', "__threadfence()"),
        (r'asm volatile\("fence\.(?:sc|acq_rel)\.gpu;" ::: "memory"\)', "__threadfence()"),
        (r'asm volatile\("fence\.(?:sc|acq_rel)\.sys;" ::: "memory"\)', "__threadfence_system()"),
        (r'asm volatile\("membar\.cta;" ::: "memory"\)', "__threadfence_block()"),
        (r'asm volatile\("membar\.gl;" ::: "memory"\)', "__threadfence()"),
        (r'asm volatile\("membar\.sys;" ::: "memory"\)', "__threadfence_system()"),
    ]
    for pat, repl in mapping:
        src, k = re.subn(pat, repl + " /* Mars HTHPCC port: native fence builtins */", src)
        n += k
    if n:
        p.write_text(src)
    print(f"  atomic fences: replaced {n} PTX fence/membar site(s) with native builtins")
    return n


def patch_memory_pool_maxsize(root: Path) -> int:
    """cuda/__memory_pool/memory_pool_base.h: the CTK>=12.2 branch assigns
    __pool_properties.maxSize, but the platform's hcMemPoolProps (bridge type
    for cudaMemPoolProps) has no maxSize field (pre-12.8 mempool API). Force
    the #else branch, which throws "Max pool size is not supported" at runtime
    for max_pool_size requests (honest; unset max_pool_size works)."""
    p = root / "cuda" / "__memory_pool" / "memory_pool_base.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    lines = p.read_text().splitlines(keepends=True)
    target = None
    for i, l in enumerate(lines):
        if "__pool_properties.maxSize" in l:
            target = i
            break
    if target is None:
        print("  memory_pool_base.h: maxSize site not found")
        return 0
    # scan backwards for the innermost ENCLOSING #if (tracking nested blocks:
    # #endif increments, #if decrements; first #if seen at counter 0 encloses target)
    counter = 0
    for j in range(target - 1, -1, -1):
        s = lines[j].lstrip()
        if re.match(r"#\s*endif\b", s):
            counter += 1
        elif re.match(r"#\s*if\b", s):
            if counter == 0:
                if "Mars HTHPCC port" in lines[j]:
                    print("  memory_pool_base.h: already patched")
                    return 0
                lines[j] = re.sub(
                    r"^(\s*)#\s*if\b.*$",
                    r"\1#if 0 // Mars HTHPCC port: hcMemPoolProps has no maxSize; use unsupported branch",
                    lines[j],
                )
                p.write_text("".join(lines))
                print("  memory_pool_base.h: maxSize branch forced to unsupported path")
                return 1
            counter -= 1
        elif re.match(r"#\s*else\b", s):
            pass  # belongs to an enclosing or inner block; keep scanning
    print("  memory_pool_base.h: WARN no guard found above maxSize")
    return 0


def patch_buffer_fill(root: Path) -> int:
    """cuda/__container/buffer.h: fallback branch calls cub::DeviceTransform::Fill
    -- hcCUB has no Fill member (vendor API gap). Replace with CCCL's own
    __fill_n<device> (the same primitive the host_device branch uses; strictly
    more general than memset for non-trivial types). The branch only executes
    for device-accessible non-memset-able exotic types (plain types take the
    __memsetAsync branch), so semantic exposure is nil for cudf usage."""
    p = root / "cuda" / "__container" / "buffer.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port: DeviceTransform::Fill replacement" in src:
        print("  buffer.h: already patched")
        return 0
    old = "    CUB_NS_QUALIFIER::DeviceTransform::Fill(__first, __count, __value, __stream.get());"
    new = ("    // Mars HTHPCC port: DeviceTransform::Fill replacement -- hcCUB lacks Fill;\n"
           "    // use CCCL's own device-side fill_n (host_device branch primitive).\n"
           "    __fill_n<_Tp, mr::__memory_accessibility ::__device>(__stream, __first, __count, __value);")
    if old not in src:
        print("  buffer.h: WARN Fill call site not found")
        return 0
    src = src.replace(old, new, 1)
    p.write_text(src)
    print("  buffer.h: DeviceTransform::Fill replaced with __fill_n<device>")
    return 1


def patch_logical_device(root: Path) -> int:
    """cuda/__device/logical_device_ref.h: the bridge aliases CUgreenCtx -> HCcontext
    (same underlying type as CUcontext), so the (device_ref, CUgreenCtx) and
    (device_ref, CUcontext) constructors collapse to one signature ->
    'constructor cannot be redeclared'. Green contexts do not exist on this
    platform; disable the CUgreenCtx constructor (the CUcontext one serves all
    real uses)."""
    p = root / "cuda" / "__device" / "logical_device_ref.h"
    if not p.exists():
        print(f"  skip (missing): {p}")
        return 0
    src = p.read_text()
    if "Mars HTHPCC port: green-ctx constructor disabled" in src:
        print("  logical_device_ref.h: already patched")
        return 0
    old = """  _CCCL_HOST_API __logical_device_ref(device_ref __dev, ::CUgreenCtx __gctx)
      : __logical_device_ref{__dev,
#  if _CCCL_CTK_AT_LEAST(12, 5)
                             ::cuda::__driver::__ctxFromGreenCtx(__gctx),
#  else // ^^^ 12.5+ ^^^ / vvv 12.4- vvv
                             ::CUcontext{},
#  endif // ^^^ 12.4- ^^^
                             __gctx}
  {}
"""
    new = """#if 0 // Mars HTHPCC port: green-ctx constructor disabled (CUgreenCtx aliases
      // CUcontext on the bridge -> duplicate signature; no green contexts here)
  _CCCL_HOST_API __logical_device_ref(device_ref __dev, ::CUgreenCtx __gctx)
      : __logical_device_ref{__dev,
#  if _CCCL_CTK_AT_LEAST(12, 5)
                             ::cuda::__driver::__ctxFromGreenCtx(__gctx),
#  else // ^^^ 12.5+ ^^^ / vvv 12.4- vvv
                             ::CUcontext{},
#  endif // ^^^ 12.4- ^^^
                             __gctx}
  {}
#endif
"""
    if old in src:
        src = src.replace(old, new)
        p.write_text(src)
        print("  logical_device_ref.h: green-ctx constructor disabled")
        return 1
    print("  logical_device_ref.h: WARN ctor block not found (layout drift?)")
    return 0


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1])
    print(f"patching CCCL walls under {root}")
    a = patch_address_space(root)
    b = patch_bfind(root)
    c = patch_ptx_isa(root)
    d = patch_check_address(root)
    e = patch_integral(root)
    f = patch_f128(root)
    f2 = patch_int128(root)
    aw = patch_assert_wall(root)
    ah = patch_assert_host_impl(root)
    br = patch_bit_reverse_int128(root)
    p12 = patch_int128_device_walls(root)
    g = patch_atomic_generated(root)
    h = patch_logical_device(root)
    import os
    bh = os.environ.get('MARS_BRIDGE_HEADER',
        os.path.expanduser('~/fa-cudir/include/bridge/runtime/cuda_to_hpcc_hcr_adaptor.h'))
    at = patch_attributes_dedup(root, bh)
    fr = patch_atomic_fences(root)
    mp = patch_memory_pool_maxsize(root)
    bf = patch_buffer_fill(root)
    print(f"done: address_space={a} bfind={b} ptx_isa={c} check_address={d} "
          f"integral={e} f128={f} int128={f2} assert_wall={aw} assert_host={ah} bitrev={br} p12={p12} atomic={g} logdev={h} attrs={at} fences={fr} mempool={mp} bufill={bf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
