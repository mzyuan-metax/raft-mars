/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_span.hpp>
#include <raft/util/cuda_dev_essentials.cuh>  // DI

#include <cuda_fp16.h>

#include <cstdint>  // uintX_t
#include <type_traits>

namespace raft {

/**
 * @defgroup SmemStores Shared memory store operations
 * @{
 * @brief Stores to shared memory (both vectorized and non-vectorized forms)
 *        requires the given shmem pointer to be aligned by the vector
          length, like for float4 lds/sts shmem pointer should be aligned
          by 16 bytes else it might silently fail or can also give
          runtime error.
 * @param[out] addr shared memory address (should be aligned to vector size)
 * @param[in]  x    data to be stored at this address
 */
DI void sts(uint8_t* addr, const uint8_t& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(uint8_t* addr, const uint8_t (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(uint8_t* addr, const uint8_t (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(uint8_t* addr, const uint8_t (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(int8_t* addr, const int8_t& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(int8_t* addr, const int8_t (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(int8_t* addr, const int8_t (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(int8_t* addr, const int8_t (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(uint32_t* addr, const uint32_t& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(uint32_t* addr, const uint32_t (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(uint32_t* addr, const uint32_t (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(uint32_t* addr, const uint32_t (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(int32_t* addr, const int32_t& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(int32_t* addr, const int32_t (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(int32_t* addr, const int32_t (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(int32_t* addr, const int32_t (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(half* addr, const half& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(half* addr, const half (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(half* addr, const half (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(half* addr, const half (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(half* addr, const half (&x)[8])
{
  for (int i = 0; i < 8; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(float* addr, const float& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(float* addr, const float (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(float* addr, const float (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(float* addr, const float (&x)[4])
{
  for (int i = 0; i < 4; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}

DI void sts(double* addr, const double& x)
{
  *addr = x;  // MARS-PATCH-S3: C++ store (st.shared asm wall)
}
DI void sts(double* addr, const double (&x)[1])
{
  for (int i = 0; i < 1; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
DI void sts(double* addr, const double (&x)[2])
{
  for (int i = 0; i < 2; ++i) { addr[i] = x[i]; }  // MARS-PATCH-S3
}
/** @} */

/**
 * @defgroup SmemLoads Shared memory load operations
 * @{
 * @brief Loads from shared memory (both vectorized and non-vectorized forms)
          requires the given shmem pointer to be aligned by the vector
          length, like for float4 lds/sts shmem pointer should be aligned
          by 16 bytes else it might silently fail or can also give
          runtime error.
 * @param[out] x    the data to be loaded
 * @param[in]  addr shared memory address from where to load
 *                  (should be aligned to vector size)
 */

DI void lds(uint8_t& x, const uint8_t* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(uint8_t (&x)[1], const uint8_t* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(uint8_t (&x)[2], const uint8_t* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(uint8_t (&x)[4], const uint8_t* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(int8_t& x, const int8_t* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(int8_t (&x)[1], const int8_t* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(int8_t (&x)[2], const int8_t* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(int8_t (&x)[4], const int8_t* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(uint32_t (&x)[4], const uint32_t* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(uint32_t (&x)[2], const uint32_t* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(uint32_t (&x)[1], const uint32_t* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(uint32_t& x, const uint32_t* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(int32_t (&x)[4], const int32_t* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(int32_t (&x)[2], const int32_t* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(int32_t (&x)[1], const int32_t* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(int32_t& x, const int32_t* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(half& x, const half* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(half (&x)[1], const half* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(half (&x)[2], const half* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(half (&x)[4], const half* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(half (&x)[8], const half* addr)
{
  for (int i = 0; i < 8; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float& x, const float* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[1], const float* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[2], const float* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[4], const float* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void lds(float& x, float* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[1], float* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[2], float* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(float (&x)[4], float* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(double& x, double* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(double (&x)[1], double* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void lds(double (&x)[2], double* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
/** @} */

/**
 * @defgroup GlobalLoads Global cached load operations
 * @{
 * @brief Load from global memory with caching at L1 level
 * @param[out] x    data to be loaded from global memory
 * @param[in]  addr address in global memory from where to load
 */
DI void ldg(float& x, const float* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(float (&x)[1], const float* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(float (&x)[2], const float* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(float (&x)[4], const float* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(half& x, const half* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(half (&x)[1], const half* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(half (&x)[2], const half* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(half (&x)[4], const half* addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(half (&x)[8], const half* addr)
{
  for (int i = 0; i < 8; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(double& x, const double* addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(double (&x)[1], const double* addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}
DI void ldg(double (&x)[2], const double* addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint32_t (&x)[4], const uint32_t* const& addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint32_t (&x)[2], const uint32_t* const& addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint32_t (&x)[1], const uint32_t* const& addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint32_t& x, const uint32_t* const& addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int32_t (&x)[4], const int32_t* const& addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int32_t (&x)[2], const int32_t* const& addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int32_t (&x)[1], const int32_t* const& addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int32_t& x, const int32_t* const& addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint8_t (&x)[4], const uint8_t* const& addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint8_t (&x)[2], const uint8_t* const& addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint8_t (&x)[1], const uint8_t* const& addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(uint8_t& x, const uint8_t* const& addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int8_t (&x)[4], const int8_t* const& addr)
{
  for (int i = 0; i < 4; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int8_t (&x)[2], const int8_t* const& addr)
{
  for (int i = 0; i < 2; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int8_t& x, const int8_t* const& addr)
{
  x = *addr;  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

DI void ldg(int8_t (&x)[1], const int8_t* const& addr)
{
  for (int i = 0; i < 1; ++i) { x[i] = addr[i]; }  // MARS-PATCH-S3: C++ load (ld.shared/ldg asm wall)
}

/**
 * @brief Executes a 1D block strided copy
 * @param dst destination pointer
 * @param src source pointer
 * @param size number of items to copy
 */
template <typename T>
DI void block_copy(T* dst, const T* src, const size_t size)
{
  for (auto i = threadIdx.x; i < size; i += blockDim.x) {
    dst[i] = src[i];
  }
}

/**
 * @brief Executes a 1D block strided copy
 * @param dst span of destination pointer
 * @param src span of source pointer
 * @param size number of items to copy
 */
template <typename T>
DI void block_copy(raft::device_span<T> dst,
                   const raft::device_span<const T> src,
                   const size_t size)
{
  assert(src.size() >= size);
  assert(dst.size() >= size);
  block_copy(dst.data(), src.data(), size);
}

/**
 * @brief Executes a 1D block strided copy
 * @param dst span of destination pointer
 * @param src span of source pointer
 * @param size number of items to copy
 */
template <typename T>
DI void block_copy(raft::device_span<T> dst, const raft::device_span<T> src, const size_t size)
{
  assert(src.size() >= size);
  assert(dst.size() >= size);
  block_copy(dst.data(), src.data(), size);
}

/**
 * @brief Executes a 1D block strided copy
 * @param dst span of destination pointer
 * @param src span of source pointer
 */
template <typename T>
DI void block_copy(raft::device_span<T> dst, const raft::device_span<T> src)
{
  assert(dst.size() >= src.size());
  block_copy(dst, src, src.size());
}

/** @} */

/**
 * @defgroup GlobalStores Global Store Operations
 * @{
 * @brief Perform conditional stores to global memory.
 *
 * These functions store data to a specified global memory address,
 * controlled by a guard flag to enable conditional execution.
 *
 * @param[in] reg   The data to store in global memory.
 *                  The type of `reg` determines the size of the store.
 * @param[in] addr  The global memory address where the data will be stored.
 * @param[in] guard A flag to conditionally enable the store operation.
 *                  If `true`, the store is performed; otherwise, it is skipped
 */
DI void stg(const int& reg, void* addr, bool guard)
{
  if (guard) { *reinterpret_cast<int*>(addr) = reg; }  // MARS-PATCH-S3: predicated global store (asm wall; memory-clobber lost)
}

DI void stg(const int64_t& reg, void* addr, bool guard)
{
  if (guard) { *reinterpret_cast<int64_t*>(addr) = reg; }  // MARS-PATCH-S3: predicated global store (asm wall; memory-clobber lost)
}

/** @} */

/**
 * @defgroup PlainWordAccess Single-instruction word loads/stores
 * @{
 * @brief Pin a 4- or 8-byte access to one load/store instruction with the
 *        default cache policy (.ca loads / .wb stores), keeping L1.
 *
 * For intentionally racy algorithms (e.g. concurrent union-find): a single
 * instruction cannot be torn or fused by the compiler, and uniform-size data
 * races are defined under the PTX memory model (ISA 8.7.2: a racing scalar
 * read returns the value committed by some write). Unlike `ldg`
 * (ld.global.cg) or atomics, these do not bypass the non-coherent L1.
 */
/**
 * @brief Load an integer with a single instruction using the default cache policy.
 * @tparam T A 4- or 8-byte integral type.
 * @param[in] addr Address to load from.
 * @return The integer stored at addr.
 */
template <typename T,
          typename = std::enable_if_t<std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8)>>
DI T ldg_ca(const T* addr)
{
  // MARS-PATCH-S3b: ld.b32/ld.b64 asm wall ('l'); direct reinterpret load —
  // value-identical (cache-policy hint lost).
  if constexpr (sizeof(T) == 4) {
    return static_cast<T>(*reinterpret_cast<const uint32_t*>(addr));
  } else {
    return static_cast<T>(*reinterpret_cast<const uint64_t*>(addr));
  }
}

/**
 * @brief Store an integer with a single instruction using the default cache policy.
 * @tparam T A 4- or 8-byte integral type.
 * @param[out] addr Address to store to.
 * @param[in] val Integer to store.
 */
template <typename T,
          typename = std::enable_if_t<std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8)>>
DI void stg_wb(T* addr, T val)
{
  // MARS-PATCH-S3: plain store (st.b32/b64 asm wall); cache hint lost
  if constexpr (sizeof(T) == 4) { *reinterpret_cast<uint32_t*>(addr) = static_cast<uint32_t>(val); }
  else { *reinterpret_cast<uint64_t*>(addr) = static_cast<uint64_t>(val); }
}

/** @} */

}  // namespace raft
