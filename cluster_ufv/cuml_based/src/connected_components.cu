/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * The project intentionally uses an independent atomic Union-Find instead of
 * depending on raft::sparse::weak_cc_batched. Each configuration batch owns an
 * independent parent vector. Consecutive epsilon configurations may seed that
 * vector from an in-batch predecessor, but never alias its storage.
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
__global__ void connect_eps_segment_kernel(const int* row_offsets,
                                           const int* column_indices,
                                           const EdgeIndex* edge_levels,
                                           const LimitIndex* core_limits,
                                           int* parents,
                                           int n,
                                           int eps_index,
                                           int minpts_begin,
                                           int minpts_count,
                                           int local_group_begin,
                                           bool reused_previous_eps)
{
  constexpr int warp_width = 32;
  const int lane = threadIdx.x % warp_width;
  const int warp_in_block = threadIdx.x / warp_width;
  const int warps_per_block = blockDim.x / warp_width;
  const std::int64_t first_warp =
    static_cast<std::int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  const std::int64_t stride =
    static_cast<std::int64_t>(warps_per_block) * gridDim.x;

  // One warp owns a CSR row. Its lanes split a high-degree row while the
  // atomic Union-Find safely absorbs hooks in any arrival order.
  for (std::int64_t row = first_warp;
       row < n;
       row += stride) {
    const std::size_t row_core_offset =
      static_cast<std::size_t>(eps_index) * n + static_cast<std::size_t>(row);
    const int row_limit = static_cast<int>(core_limits[row_core_offset]);
    const int segment_end = minpts_begin + minpts_count;
    const int row_active_end = min(row_limit, segment_end);
    if (row_active_end <= minpts_begin) { continue; }

    int previous_row_limit = 0;
    if (reused_previous_eps) {
      previous_row_limit = static_cast<int>(
        core_limits[static_cast<std::size_t>(eps_index - 1) * n +
                    static_cast<std::size_t>(row)]);
    }

    for (int edge = row_offsets[row] + lane; edge < row_offsets[row + 1];
         edge += warp_width) {
      const int column = column_indices[edge];
      // Neighborhood construction emits a symmetric directed CSR.  A
      // self-edge has no connectivity effect and each off-diagonal pair only
      // needs one hook, so retain its upper-triangular representative.
      if (column <= row) { continue; }

      // Fixed-eps CSR omits the all-zero edge-level array entirely.
      const int edge_level =
        edge_levels == nullptr ? 0 : static_cast<int>(edge_levels[edge]);
      if (edge_level > eps_index) { continue; }

      const std::size_t column_core_offset =
        static_cast<std::size_t>(eps_index) * n + column;
      const int column_limit = static_cast<int>(core_limits[column_core_offset]);
      const int active_end = min(min(row_active_end, column_limit), segment_end);
      if (active_end <= minpts_begin) { continue; }

      int first_minpts = minpts_begin;
      if (reused_previous_eps && edge_level < eps_index) {
        const int previous_column_limit = static_cast<int>(
          core_limits[static_cast<std::size_t>(eps_index - 1) * n + column]);
        // This edge already connected both previous-eps core points in the
        // copied forest.  Only configurations at/after the first newly-core
        // endpoint still need a hook.
        first_minpts =
          max(first_minpts, min(previous_row_limit, previous_column_limit));
      }

      for (int minpts_index = first_minpts; minpts_index < active_end;
           ++minpts_index) {
        const int local_group =
          local_group_begin + (minpts_index - minpts_begin);
        const std::int64_t parent_base =
          static_cast<std::int64_t>(local_group) * n;
        union_roots(
          parents, parent_base, static_cast<int>(row), column);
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
  int local_group = 0;
  while (local_group < batch_groups) {
    const int global_group = group_offset + local_group;
    const int eps_index = global_group / n_minpts;
    const int minpts_begin = global_group - eps_index * n_minpts;
    int minpts_count =
      std::min(batch_groups - local_group, n_minpts - minpts_begin);
    if (eps_index >= n_eps) { break; }

    // A configuration can reuse eps-1 exactly when its predecessor is still
    // present in this configuration batch.  Split a segment at that boundary
    // so each launch has one uniform reuse policy.
    const bool reused_previous_eps = local_group >= n_minpts;
    if (!reused_previous_eps && local_group + minpts_count > n_minpts) {
      minpts_count = n_minpts - local_group;
    }

    if (reused_previous_eps) {
      const std::size_t copy_items =
        static_cast<std::size_t>(minpts_count) * static_cast<std::size_t>(n);
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        parents + static_cast<std::int64_t>(local_group) * n,
        parents + static_cast<std::int64_t>(local_group - n_minpts) * n,
        copy_items * sizeof(int),
        cudaMemcpyDeviceToDevice,
        stream));
    }

    const int component_threads =
      std::max(32, threads - threads % 32);
    const std::int64_t logical_threads =
      static_cast<std::int64_t>(n) * 32;
    connect_eps_segment_kernel<<<launch_blocks(logical_threads, component_threads),
                                 component_threads,
                                 0,
                                 stream>>>(
      row_offsets,
      column_indices,
      static_cast<const EdgeIndex*>(edge_levels),
      static_cast<const LimitIndex*>(core_limits),
      parents,
      n,
      eps_index,
      minpts_begin,
      minpts_count,
      local_group,
      reused_previous_eps);
    DBSCAN_CUDA_TRY(cudaGetLastError());
    local_group += minpts_count;
  }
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
  // DeviceBuffer deliberately represents a zero-length CSR with null column
  // and edge-level pointers.  That graph has no levels to materialize and the
  // row loops below never dereference either pointer.  A non-empty multi-eps
  // CSR, however, must retain the level associated with every stored edge.
  if (n_eps > 1 && column_indices != nullptr && edge_levels == nullptr) {
    throw std::invalid_argument(
      "multi-eps CSR connectivity requires materialized edge levels");
  }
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
