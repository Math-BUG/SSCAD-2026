/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Border assignment is intentionally a separate pass. A non-core point never
 * connects two core components; it receives the smallest adjacent core root.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

template <typename EdgeIndex, typename LimitIndex>
__global__ void assign_borders_kernel(const int* row_offsets,
                                      const int* column_indices,
                                      const EdgeIndex* edge_levels,
                                      const LimitIndex* core_limits,
                                      const int* parents,
                                      int* labels,
                                      std::uint8_t* core_mask,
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
    const int point        = static_cast<int>(item - static_cast<std::int64_t>(local_group) * n);
    const int global_group = group_offset + local_group;
    const int eps_index    = global_group / n_minpts;
    const int minpts_index = global_group - eps_index * n_minpts;
    if (eps_index >= n_eps) { continue; }

    const std::int64_t parent_base = static_cast<std::int64_t>(local_group) * n;
    const std::size_t core_slot = static_cast<std::size_t>(eps_index) * n + point;
    const bool is_core          = static_cast<int>(core_limits[core_slot]) > minpts_index;
    core_mask[item]             = is_core ? std::uint8_t{1} : std::uint8_t{0};

    if (is_core) {
      labels[item] = parents[parent_base + point];
      continue;
    }

    int selected_root = std::numeric_limits<int>::max();
    for (int edge = row_offsets[point]; edge < row_offsets[point + 1]; ++edge) {
      if (static_cast<int>(edge_levels[edge]) > eps_index) { continue; }
      const int neighbor = column_indices[edge];
      const std::size_t neighbor_core_slot =
        static_cast<std::size_t>(eps_index) * n + neighbor;
      if (static_cast<int>(core_limits[neighbor_core_slot]) <= minpts_index) { continue; }
      selected_root = min(selected_root, parents[parent_base + neighbor]);
    }
    labels[item] =
      selected_root == std::numeric_limits<int>::max() ? -1 : selected_root;
  }
}

inline int launch_blocks(std::int64_t total, int threads)
{
  return static_cast<int>(std::min<std::int64_t>(65535, (total + threads - 1) / threads));
}

template <typename EdgeIndex, typename LimitIndex>
void launch_typed(const int* row_offsets,
                  const int* column_indices,
                  const void* edge_levels,
                  const void* core_limits,
                  const int* parents,
                  int* labels,
                  std::uint8_t* core_mask,
                  int n,
                  int n_eps,
                  int n_minpts,
                  int group_offset,
                  int batch_groups,
                  int threads,
                  cudaStream_t stream)
{
  const std::int64_t total = static_cast<std::int64_t>(batch_groups) * n;
  assign_borders_kernel<<<launch_blocks(total, threads), threads, 0, stream>>>(
    row_offsets,
    column_indices,
    static_cast<const EdgeIndex*>(edge_levels),
    static_cast<const LimitIndex*>(core_limits),
    parents,
    labels,
    core_mask,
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
                            const int* parents,
                            int* labels,
                            std::uint8_t* core_mask,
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
      launch_typed<EdgeIndex, std::uint8_t>(row_offsets,
                                            column_indices,
                                            edge_levels,
                                            core_limits,
                                            parents,
                                            labels,
                                            core_mask,
                                            n,
                                            n_eps,
                                            n_minpts,
                                            group_offset,
                                            batch_groups,
                                            threads,
                                            stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_typed<EdgeIndex, std::uint16_t>(row_offsets,
                                             column_indices,
                                             edge_levels,
                                             core_limits,
                                             parents,
                                             labels,
                                             core_mask,
                                             n,
                                             n_eps,
                                             n_minpts,
                                             group_offset,
                                             batch_groups,
                                             threads,
                                             stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_typed<EdgeIndex, std::int32_t>(row_offsets,
                                            column_indices,
                                            edge_levels,
                                            core_limits,
                                            parents,
                                            labels,
                                            core_mask,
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

void launch_assign_borders(const int* row_offsets,
                           const int* column_indices,
                           const void* edge_levels,
                           ParameterIndexStorage edge_storage,
                           const void* core_limits,
                           ParameterIndexStorage limit_storage,
                           const int* parents,
                           int* labels,
                           std::uint8_t* core_mask,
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
                                           labels,
                                           core_mask,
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
                                            labels,
                                            core_mask,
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
                                           labels,
                                           core_mask,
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

} // namespace detail
} // namespace dbscan_multi
