/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Independent brute-force epsilon-neighborhood implementation. It follows the
 * two-pass degree/CSR shape used by cuML, but depends only on CUDA Runtime and
 * the CUB distribution shipped with the CUDA Toolkit.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

__device__ __forceinline__ float squared_distance_with_cutoff(const float* data,
                                                               int lhs,
                                                               int rhs,
                                                               int dimensions,
                                                               float cutoff)
{
  float sum          = 0.0f;
  const std::int64_t lhs_base = static_cast<std::int64_t>(lhs) * dimensions;
  const std::int64_t rhs_base = static_cast<std::int64_t>(rhs) * dimensions;
  for (int feature = 0; feature < dimensions; ++feature) {
    const float delta = data[lhs_base + feature] - data[rhs_base + feature];
    sum += delta * delta;
    if (sum > cutoff) { break; }
  }
  return sum;
}

__device__ __forceinline__ int first_compatible_eps(float distance_squared,
                                                     const float* eps_squared,
                                                     int n_eps)
{
  int first = 0;
  int last  = n_eps;
  while (first < last) {
    const int middle = first + (last - first) / 2;
    if (distance_squared <= eps_squared[middle]) {
      last = middle;
    } else {
      first = middle + 1;
    }
  }
  return first;
}

__global__ void count_neighbors_kernel(const float* data,
                                       int n,
                                       int dimensions,
                                       const float* eps_squared,
                                       int n_eps,
                                       int* counts,
                                       int* max_degree,
                                       int row_start,
                                       int row_count)
{
  const std::int64_t local_row =
    static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_row >= row_count) { return; }
  const int row =
    static_cast<int>(static_cast<std::int64_t>(row_start) + local_row);

  // This row is owned by one thread. Before the prefix pass these locations
  // are a histogram of first_eps_index, so no atomics or E*N boolean matrix
  // are needed.
  for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
    counts[static_cast<std::size_t>(eps_index) * n + row] = 0;
  }

  const float max_eps_squared = eps_squared[n_eps - 1];
  for (int column = 0; column < n; ++column) {
    const float distance =
      squared_distance_with_cutoff(data, row, column, dimensions, max_eps_squared);
    if (distance > max_eps_squared) { continue; }
    const int first_eps = first_compatible_eps(distance, eps_squared, n_eps);
    if (first_eps < n_eps) {
      ++counts[static_cast<std::size_t>(first_eps) * n + row];
    }
  }

  int cumulative = 0;
  for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
    const std::size_t offset = static_cast<std::size_t>(eps_index) * n + row;
    cumulative += counts[offset];
    counts[offset] = cumulative;
  }
  max_degree[row] = cumulative;
}

__global__ void sum_degrees_kernel(const int* degree, int n, unsigned long long* total)
{
  unsigned long long local = 0;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n;
       index += stride) {
    local += static_cast<unsigned long long>(degree[index]);
  }
  if (local != 0) { atomicAdd(total, local); }
}

template <typename ParameterIndex>
__global__ void build_adjacency_kernel(const float* data,
                                       int n,
                                       int dimensions,
                                       const float* eps_squared,
                                       int n_eps,
                                       const int* row_offsets,
                                       int* column_indices,
                                       ParameterIndex* edge_levels,
                                       int row_start,
                                       int row_count)
{
  const std::int64_t local_row =
    static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_row >= row_count) { return; }
  const int row = static_cast<int>(
    static_cast<std::int64_t>(row_start) + local_row);
  int write_position          = row_offsets[row];
  const float max_eps_squared = eps_squared[n_eps - 1];

  for (int column = 0; column < n; ++column) {
    const float distance =
      squared_distance_with_cutoff(data, row, column, dimensions, max_eps_squared);
    if (distance > max_eps_squared) { continue; }
    const int first_eps = first_compatible_eps(distance, eps_squared, n_eps);
    if (first_eps < n_eps) {
      column_indices[write_position] = column;
      edge_levels[write_position]    = static_cast<ParameterIndex>(first_eps);
      ++write_position;
    }
  }
}

template <typename ParameterIndex>
void launch_build_typed(const float* data,
                        int n,
                        int d,
                        const float* eps_squared,
                        int n_eps,
                        const int* row_offsets,
                        int* column_indices,
                        void* edge_levels,
                        int batch_rows,
                        int threads,
                        cudaStream_t stream)
{
  auto* typed_levels = static_cast<ParameterIndex*>(edge_levels);
  for (int row_start = 0; row_start < n;) {
    const int rows   = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + threads - 1) / threads);
    build_adjacency_kernel<<<blocks, threads, 0, stream>>>(data,
                                                           n,
                                                           d,
                                                           eps_squared,
                                                           n_eps,
                                                           row_offsets,
                                                           column_indices,
                                                           typed_levels,
                                                           row_start,
                                                           rows);
    row_start += rows;
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace

std::size_t scan_temp_storage_bytes(const int* degree,
                                    int* row_offsets,
                                    int n,
                                    cudaStream_t stream)
{
  std::size_t bytes = 0;
  DBSCAN_CUDA_TRY(
    cub::DeviceScan::InclusiveSum(nullptr, bytes, degree, row_offsets + 1, n, stream));
  return bytes;
}

void inclusive_scan_degrees(const int* degree,
                            int* row_offsets,
                            int n,
                            void* temporary_storage,
                            std::size_t temporary_storage_bytes,
                            cudaStream_t stream)
{
  DBSCAN_CUDA_TRY(cudaMemsetAsync(row_offsets, 0, sizeof(int), stream));
  DBSCAN_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    temporary_storage, temporary_storage_bytes, degree, row_offsets + 1, n, stream));
}

void launch_count_neighbors(const float* data,
                            int n,
                            int d,
                            const float* eps_squared,
                            int n_eps,
                            int* counts,
                            int* max_degree,
                            int batch_rows,
                            int threads,
                            cudaStream_t stream)
{
  if (batch_rows < 1 || threads < 1) {
    throw std::invalid_argument("batch_rows and threads must be positive");
  }
  for (int row_start = 0; row_start < n;) {
    const int rows   = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + threads - 1) / threads);
    count_neighbors_kernel<<<blocks, threads, 0, stream>>>(
      data, n, d, eps_squared, n_eps, counts, max_degree, row_start, rows);
    row_start += rows;
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_sum_degrees(const int* degree,
                        int n,
                        unsigned long long* total,
                        int threads,
                        cudaStream_t stream)
{
  DBSCAN_CUDA_TRY(cudaMemsetAsync(total, 0, sizeof(unsigned long long), stream));
  const int blocks = static_cast<int>(std::min<std::int64_t>(
    65535, (static_cast<std::int64_t>(n) + threads - 1) / threads));
  sum_degrees_kernel<<<blocks, threads, 0, stream>>>(degree, n, total);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_build_adjacency(const float* data,
                            int n,
                            int d,
                            const float* eps_squared,
                            int n_eps,
                            const int* row_offsets,
                            int* column_indices,
                            void* edge_levels,
                            ParameterIndexStorage edge_storage,
                            int batch_rows,
                            int threads,
                            cudaStream_t stream)
{
  switch (edge_storage) {
    case ParameterIndexStorage::kUint8:
      launch_build_typed<std::uint8_t>(data,
                                       n,
                                       d,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       batch_rows,
                                       threads,
                                       stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_build_typed<std::uint16_t>(data,
                                        n,
                                        d,
                                        eps_squared,
                                        n_eps,
                                        row_offsets,
                                        column_indices,
                                        edge_levels,
                                        batch_rows,
                                        threads,
                                        stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_build_typed<std::int32_t>(data,
                                       n,
                                       d,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       batch_rows,
                                       threads,
                                       stream);
      return;
  }
  throw std::logic_error("unknown edge level storage");
}

} // namespace detail
} // namespace dbscan_multi
