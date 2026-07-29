/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * The project intentionally uses an independent atomic Union-Find instead of
 * depending on raft::sparse::weak_cc_batched. Each configuration batch owns an
 * independent parent vector.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"
#include "union_find.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

__global__ void initialize_parents_kernel(int* parents, std::int64_t total, int n)
{
  const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
       index < total;
       index += stride) {
    parents[index] = static_cast<int>(index % n);
  }
}

template <typename EdgeIndex, typename LimitIndex>
__global__ void connect_components_kernel(const int* row_offsets,
                                          const int* column_indices,
                                          const EdgeIndex* edge_levels,
                                          const LimitIndex* core_limits,
                                          int* parents,
                                          int n,
                                          int n_eps,
                                          int n_minpts,
                                          int group_offset,
                                          int batch_groups)
{
  const std::int64_t total  = static_cast<std::int64_t>(batch_groups) * n;
  const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       item < total;
       item += stride) {
    const int local_group  = static_cast<int>(item / n);
    const int row          = static_cast<int>(item - static_cast<std::int64_t>(local_group) * n);
    const int global_group = group_offset + local_group;
    const int eps_index    = global_group / n_minpts;
    const int minpts_index = global_group - eps_index * n_minpts;
    if (eps_index >= n_eps) { continue; }

    const std::size_t row_core_offset = static_cast<std::size_t>(eps_index) * n + row;
    if (static_cast<int>(core_limits[row_core_offset]) <= minpts_index) { continue; }

    const std::int64_t parent_base = static_cast<std::int64_t>(local_group) * n;
    for (int edge = row_offsets[row]; edge < row_offsets[row + 1]; ++edge) {
      if (static_cast<int>(edge_levels[edge]) > eps_index) { continue; }
      const int column = column_indices[edge];
      const std::size_t column_core_offset =
        static_cast<std::size_t>(eps_index) * n + column;
      if (static_cast<int>(core_limits[column_core_offset]) > minpts_index) {
        union_roots(parents, parent_base, row, column);
      }
    }
  }
}

__global__ void flatten_parents_kernel(int* parents, std::int64_t total, int n)
{
  const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       item < total;
       item += stride) {
    const int local_group = static_cast<int>(item / n);
    const int point       = static_cast<int>(item - static_cast<std::int64_t>(local_group) * n);
    const std::int64_t base = static_cast<std::int64_t>(local_group) * n;
    const int root = find_root(parents, base, point);
    atomicExch(parents + item, root);
  }
}

inline int launch_blocks(std::int64_t total, int threads)
{
  return static_cast<int>(std::min<std::int64_t>(65535, (total + threads - 1) / threads));
}

template <typename EdgeIndex, typename LimitIndex>
void launch_connect_typed(const int* row_offsets,
                          const int* column_indices,
                          const void* edge_levels,
                          const void* core_limits,
                          int* parents,
                          int n,
                          int n_eps,
                          int n_minpts,
                          int group_offset,
                          int batch_groups,
                          int threads,
                          cudaStream_t stream)
{
  const std::int64_t total = static_cast<std::int64_t>(batch_groups) * n;
  connect_components_kernel<<<launch_blocks(total, threads), threads, 0, stream>>>(
    row_offsets,
    column_indices,
    static_cast<const EdgeIndex*>(edge_levels),
    static_cast<const LimitIndex*>(core_limits),
    parents,
    n,
    n_eps,
    n_minpts,
    group_offset,
    batch_groups);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

template <typename EdgeIndex>
void dispatch_limit_storage(const int* row_offsets,
                            const int* column_indices,
                            const void* edge_levels,
                            const void* core_limits,
                            ParameterIndexStorage limit_storage,
                            int* parents,
                            int n,
                            int n_eps,
                            int n_minpts,
                            int group_offset,
                            int batch_groups,
                            int threads,
                            cudaStream_t stream)
{
  switch (limit_storage) {
    case ParameterIndexStorage::kUint8:
      launch_connect_typed<EdgeIndex, std::uint8_t>(row_offsets,
                                                    column_indices,
                                                    edge_levels,
                                                    core_limits,
                                                    parents,
                                                    n,
                                                    n_eps,
                                                    n_minpts,
                                                    group_offset,
                                                    batch_groups,
                                                    threads,
                                                    stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_connect_typed<EdgeIndex, std::uint16_t>(row_offsets,
                                                     column_indices,
                                                     edge_levels,
                                                     core_limits,
                                                     parents,
                                                     n,
                                                     n_eps,
                                                     n_minpts,
                                                     group_offset,
                                                     batch_groups,
                                                     threads,
                                                     stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_connect_typed<EdgeIndex, std::int32_t>(row_offsets,
                                                    column_indices,
                                                    edge_levels,
                                                    core_limits,
                                                    parents,
                                                    n,
                                                    n_eps,
                                                    n_minpts,
                                                    group_offset,
                                                    batch_groups,
                                                    threads,
                                                    stream);
      return;
  }
  throw std::logic_error("unknown core limit storage");
}

} // namespace

void launch_initialize_parents(int* parents,
                               int batch_groups,
                               int n,
                               int threads,
                               cudaStream_t stream)
{
  const std::int64_t total = static_cast<std::int64_t>(batch_groups) * n;
  initialize_parents_kernel<<<launch_blocks(total, threads), threads, 0, stream>>>(
    parents, total, n);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_connect_components(const int* row_offsets,
                               const int* column_indices,
                               const void* edge_levels,
                               ParameterIndexStorage edge_storage,
                               const void* core_limits,
                               ParameterIndexStorage limit_storage,
                               int* parents,
                               int n,
                               int n_eps,
                               int n_minpts,
                               int group_offset,
                               int batch_groups,
                               int threads,
                               cudaStream_t stream)
{
  switch (edge_storage) {
    case ParameterIndexStorage::kUint8:
      dispatch_limit_storage<std::uint8_t>(row_offsets,
                                           column_indices,
                                           edge_levels,
                                           core_limits,
                                           limit_storage,
                                           parents,
                                           n,
                                           n_eps,
                                           n_minpts,
                                           group_offset,
                                           batch_groups,
                                           threads,
                                           stream);
      return;
    case ParameterIndexStorage::kUint16:
      dispatch_limit_storage<std::uint16_t>(row_offsets,
                                            column_indices,
                                            edge_levels,
                                            core_limits,
                                            limit_storage,
                                            parents,
                                            n,
                                            n_eps,
                                            n_minpts,
                                            group_offset,
                                            batch_groups,
                                            threads,
                                            stream);
      return;
    case ParameterIndexStorage::kInt32:
      dispatch_limit_storage<std::int32_t>(row_offsets,
                                           column_indices,
                                           edge_levels,
                                           core_limits,
                                           limit_storage,
                                           parents,
                                           n,
                                           n_eps,
                                           n_minpts,
                                           group_offset,
                                           batch_groups,
                                           threads,
                                           stream);
      return;
  }
  throw std::logic_error("unknown edge level storage");
}

void launch_flatten_parents(int* parents,
                            int batch_groups,
                            int n,
                            int threads,
                            cudaStream_t stream)
{
  const std::int64_t total = static_cast<std::int64_t>(batch_groups) * n;
  flatten_parents_kernel<<<launch_blocks(total, threads), threads, 0, stream>>>(
    parents, total, n);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace detail
} // namespace dbscan_multi
