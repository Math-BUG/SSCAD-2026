/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

template <typename ParameterIndex>
__global__ void compute_core_limits_kernel(const int* counts,
                                           int n,
                                           int n_eps,
                                           const int* minpts,
                                           int n_minpts,
                                           ParameterIndex* core_limits)
{
  const std::int64_t total  = static_cast<std::int64_t>(n) * n_eps;
  const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
       index < total;
       index += stride) {
    const int degree = counts[index];

    // upper_bound(minpts, degree): the returned count is limit_plus_one.
    int first = 0;
    int last  = n_minpts;
    while (first < last) {
      const int middle = first + (last - first) / 2;
      if (minpts[middle] <= degree) {
        first = middle + 1;
      } else {
        last = middle;
      }
    }
    core_limits[index] = static_cast<ParameterIndex>(first);
  }
}

template <typename ParameterIndex>
void launch_typed(const int* counts,
                  int n,
                  int n_eps,
                  const int* minpts,
                  int n_minpts,
                  void* core_limits,
                  int threads,
                  cudaStream_t stream)
{
  const std::int64_t total = static_cast<std::int64_t>(n) * n_eps;
  const int blocks = static_cast<int>(
    std::min<std::int64_t>(65535, (total + threads - 1) / threads));
  compute_core_limits_kernel<<<blocks, threads, 0, stream>>>(counts,
                                                             n,
                                                             n_eps,
                                                             minpts,
                                                             n_minpts,
                                                             static_cast<ParameterIndex*>(
                                                               core_limits));
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace

void launch_compute_core_limits(const int* counts,
                                int n,
                                int n_eps,
                                const int* minpts,
                                int n_minpts,
                                void* core_limits,
                                ParameterIndexStorage limit_storage,
                                int threads,
                                cudaStream_t stream)
{
  switch (limit_storage) {
    case ParameterIndexStorage::kUint8:
      launch_typed<std::uint8_t>(
        counts, n, n_eps, minpts, n_minpts, core_limits, threads, stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_typed<std::uint16_t>(
        counts, n, n_eps, minpts, n_minpts, core_limits, threads, stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_typed<std::int32_t>(
        counts, n, n_eps, minpts, n_minpts, core_limits, threads, stream);
      return;
  }
  throw std::logic_error("unknown core limit storage");
}

} // namespace detail
} // namespace dbscan_multi
