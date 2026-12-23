/*
 * cu_driver_facade.cpp — CUDA driver API facade for the Mars HTHPCC platform.
 *
 * Problem:
 *   CCCL 3.x (used by rmm 26.x stream internals) resolves driver entry points
 *   at runtime via cuda::__driver: it dlopen("libcuda.so.1") and dlsyms
 *   "cuGetProcAddress_v2", then resolves every driver function by name through
 *   it. This platform provides no libcuda.so.1 and the CUDA-compatibility
 *   bridge libraries export wcu*, wcuda*, hc* names only (zero cu* exports), so
 *   every CCCL driver call fails with "Failed to load libcuda.so.1".
 *
 * Solution:
 *   A small facade library installed as libcuda.so.1 (on the process's
 *   LD_LIBRARY_PATH) that implements the cuGetProcAddress_v2 / cuGetProcAddress
 *   entry-point resolvers. For a requested symbol "cuXxx" it resolves, in
 *   order: "cuXxx" itself, "wcuXxx" (driver bridge), "wcudaXxx" (runtime
 *   bridge), "hcXxx" (native platform runtime) — via dlsym over the process
 *   global scope, falling back to explicit handles for the bridge libraries.
 *   Signatures are ABI-identical across the four families (the bridge itself
 *   is a macro/alias layer over the same implementations), so the resolved
 *   pointer is directly callable.
 *
 *   This keeps rmm and CCCL sources byte-identical to upstream; the facade is
 *   a platform adapter at the driver-name boundary, mirroring the existing
 *   bridge architecture (which does the same for cuda* -> wcuda* -> hc*).
 *
 * Scope note:
 *   Only the driver-API surface CCCL resolves through cuGetProcAddress is
 *   served. rmm's own runtime calls (cudaMalloc/cudaMemcpyAsync/...) go
 *   through the compile-time bridge macros and are unaffected.
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Optional debug tracing: RMM_FACADE_DEBUG=1 -> stderr trace of resolutions. */
static int facade_debug_enabled = -1;
static int facade_debug(void)
{
  if (facade_debug_enabled < 0) {
    const char *e = getenv("RMM_FACADE_DEBUG");
    facade_debug_enabled = (e && e[0] == '1') ? 1 : 0;
  }
  return facade_debug_enabled;
}

/* Platform enum values (hcDrvProcAddressQueryResult, fa-cudir
 * cuda_driver_types.h): SUCCESS=0, SYMBOL_NOT_FOUND=1,
 * VERSION_NOT_SUFFICIENT=2. NOTE: differs from NVIDIA CUDA where
 * CU_GET_PROC_ADDRESS_SUCCESS=1 — the CCCL build here compiles against the
 * bridge's mapping (CU_GET_PROC_ADDRESS_SUCCESS -> HC_GET_PROC_ADDRESS_SUCCESS),
 * so the platform values are the ones CCCL compares against. */
#if !defined(CU_GET_PROC_ADDRESS_SUCCESS)
#define CU_GET_PROC_ADDRESS_SUCCESS 0
#endif
#if !defined(CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND)
#define CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND 1
#endif
#if !defined(CUDA_SUCCESS)
#define CUDA_SUCCESS 0
#endif
#if !defined(CUDA_ERROR_UNKNOWN)
#define CUDA_ERROR_UNKNOWN 999
#endif

typedef int CUresult_facade;

/* Resolve one symbol name across the loaded bridge/runtime libraries. */
static void *resolve_symbol(const char *name)
{
  void *p = dlsym(RTLD_DEFAULT, name);
  if (p) {
    return p;
  }
  /* Explicit fallback handles: the native runtime (linked into the process
   * through _librmm.so, but Python dlopens extensions without RTLD_GLOBAL, so
   * its symbols may not be in the global scope) and the two bridge libraries. */
  static void *h_runtime = NULL;
  static void *h_native = NULL;
  static void *h_bridge = NULL;
  static int tried = 0;
  if (!tried) {
    tried = 1;
    h_runtime = dlopen("libruntime_cu.so", RTLD_NOW | RTLD_GLOBAL);
    h_native = dlopen("libhcruntime.so", RTLD_NOW | RTLD_GLOBAL);
    h_bridge = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
  }
  if (h_runtime) {
    p = dlsym(h_runtime, name);
    if (p) {
      return p;
    }
  }
  if (h_native) {
    p = dlsym(h_native, name);
    if (p) {
      return p;
    }
  }
  if (h_bridge) {
    p = dlsym(h_bridge, name);
    if (p) {
      return p;
    }
  }
  return NULL;
}

/* Candidate name chain for a requested "cuXxx" symbol:
 *   cuXxx -> wcuXxx -> wcudaXxx -> hcXxx                       */
static void *resolve_cuda_driver_symbol(const char *name)
{
  if (!name || !name[0]) {
    return NULL;
  }
  void *p = resolve_symbol(name);
  if (p) {
    return p;
  }
  char buf[128];
  size_t n = strlen(name);
  if (n + 4 < sizeof(buf)) {
    /* w + name */
    buf[0] = 'w';
    memcpy(buf + 1, name, n + 1);
    p = resolve_symbol(buf);
    if (p) {
      return p;
    }
    /* name starts with "cu": build "wcuda" + name[2:] and "hc" + name[2:] */
    if (n > 2 && name[0] == 'c' && name[1] == 'u') {
      size_t rest = n - 2;
      if (6 + rest < sizeof(buf)) {
        memcpy(buf, "wcuda", 5);
        memcpy(buf + 5, name + 2, rest + 1);
        p = resolve_symbol(buf);
        if (p) {
          return p;
        }
      }
      if (2 + rest < sizeof(buf)) {
        memcpy(buf, "hc", 2);
        memcpy(buf + 2, name + 2, rest + 1);
        p = resolve_symbol(buf);
        if (p) {
          return p;
        }
      }
    }
  }
  return NULL;
}

/* CUDA 12.8+ entry-point resolver (5-arg). CCCL calls this with
 * (symbol, &pfn, version, flags, &status). */
extern "C" CUresult_facade cuGetProcAddress_v2(const char *symbol, void **pfn,
                                              int cudaVersion,
                                              uint64_t flags, int *symbolStatus)
{
  (void)cudaVersion;
  (void)flags;
  if (!symbol || !pfn) {
    if (symbolStatus) {
      *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    }
    return CUDA_ERROR_UNKNOWN;
  }
  void *p = resolve_cuda_driver_symbol(symbol);
  if (facade_debug()) {
    fprintf(stderr, "[facade] %s -> %p\n", symbol, p);
  }
  if (p) {
    *pfn = p;
    if (symbolStatus) {
      *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
    }
    return CUDA_SUCCESS;
  }
  *pfn = NULL;
  if (symbolStatus) {
    *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  }
  return CUDA_ERROR_UNKNOWN;
}

/* Legacy 3-arg resolver (kept for any consumer still on v1). */
extern "C" CUresult_facade cuGetProcAddress(const char *symbol, void **pfn,
                                           int cudaVersion)
{
  return cuGetProcAddress_v2(symbol, pfn, cudaVersion, 0, NULL);
}