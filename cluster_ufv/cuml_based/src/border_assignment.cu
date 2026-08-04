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
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

// Scalar ownership is cheaper for short rows. Long rows are assigned to one
// warp so their edges can be traversed cooperatively.
inline constexpr int kWarpRowThreshold = 128;
inline constexpr int kBorderConfigTile = 8;

template <typename EdgeIndex, typename LimitIndex>
__global__ void assign_eps_segment_kernel(const int* row_offsets,
                                          const int* column_indices,
                                          const EdgeIndex* edge_levels,
                                          const LimitIndex* core_limits,
                                          const int* parents,
                                          int* labels,
                                          std::uint8_t* core_mask,
                                          int n,
                                          int eps_index,
                                          int minpts_begin,
                                          int minpts_count,
                                          int local_group_begin)
{
  const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
       point < n;
       point += stride) {
    const int segment_end = minpts_begin + minpts_count;
    const std::size_t core_slot =
      static_cast<std::size_t>(eps_index) * n + static_cast<std::size_t>(point);
    const int point_limit = static_cast<int>(core_limits[core_slot]);
    const int row_begin = row_offsets[point];
    const int row_end   = row_offsets[point + 1];
    if (row_end - row_begin >= kWarpRowThreshold) { continue; }

    for (int minpts_index = minpts_begin; minpts_index < segment_end;
         ++minpts_index) {
      const int local_group =
        local_group_begin + (minpts_index - minpts_begin);
      const std::int64_t item =
        static_cast<std::int64_t>(local_group) * n + point;
      const bool is_core = minpts_index < point_limit;
      core_mask[item] = is_core ? std::uint8_t{1} : std::uint8_t{0};
      if (is_core) {
        // parents and labels may alias. Avoid an otherwise unnecessary
        // concurrent write to a core root that another point can read.
        if (labels != parents) { labels[item] = parents[item]; }
      } else {
        labels[item] = -1;
      }
    }

    // All configurations below point_limit were completed above as core
    // points.  For the remaining configurations, traverse this CSR row once
    // and update every minPts value for which the neighbor is still core.
    const int first_border_minpts = max(minpts_begin, point_limit);
    if (first_border_minpts >= segment_end) { continue; }

    for (int edge = row_begin; edge < row_end; ++edge) {
      if (edge_levels != nullptr &&
          static_cast<int>(edge_levels[edge]) > eps_index) {
        continue;
      }
      const int neighbor = column_indices[edge];
      const std::size_t neighbor_core_slot =
        static_cast<std::size_t>(eps_index) * n + neighbor;
      const int neighbor_limit =
        min(static_cast<int>(core_limits[neighbor_core_slot]), segment_end);
      for (int minpts_index = first_border_minpts;
           minpts_index < neighbor_limit;
           ++minpts_index) {
        const int local_group =
          local_group_begin + (minpts_index - minpts_begin);
        const std::int64_t item =
          static_cast<std::int64_t>(local_group) * n + point;
        const std::int64_t parent_slot =
          static_cast<std::int64_t>(local_group) * n + neighbor;
        const int neighbor_root = parents[parent_slot];
        const int selected_root = labels[item];
        labels[item] =
          selected_root < 0 ? neighbor_root : min(selected_root, neighbor_root);
      }
    }
  }
}

__device__ __forceinline__ int reduce_warp_min(int value,
                                               unsigned warp_mask,
                                               int lane_id,
                                               int active_lanes)
{
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other = __shfl_down_sync(warp_mask, value, offset);
    if (lane_id + offset < active_lanes && other < value) { value = other; }
  }
  return value;
}

template <typename EdgeIndex, typename LimitIndex>
__global__ void assign_eps_segment_warp_kernel(
  const int* row_offsets,
  const int* column_indices,
  const EdgeIndex* edge_levels,
  const LimitIndex* core_limits,
  const int* parents,
  int* labels,
  std::uint8_t* core_mask,
  int n,
  int eps_index,
  int minpts_begin,
  int minpts_count,
  int local_group_begin)
{
  const int lane_id            = threadIdx.x & 31;
  const int warp_in_block      = threadIdx.x >> 5;
  const int warps_per_block    = (static_cast<int>(blockDim.x) + 31) / 32;
  const int remaining_threads  =
    static_cast<int>(blockDim.x) - warp_in_block * 32;
  const int active_lanes       = remaining_threads < 32 ? remaining_threads : 32;
  const unsigned warp_mask     = __activemask();
  const std::int64_t point_stride =
    static_cast<std::int64_t>(gridDim.x) * warps_per_block;

  for (std::int64_t point =
         static_cast<std::int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
       point < n;
       point += point_stride) {
    const int row_begin = row_offsets[point];
    const int row_end   = row_offsets[point + 1];
    if (row_end - row_begin < kWarpRowThreshold) { continue; }

    const int segment_end = minpts_begin + minpts_count;
    const std::size_t core_slot =
      static_cast<std::size_t>(eps_index) * n + static_cast<std::size_t>(point);
    const int point_limit = static_cast<int>(core_limits[core_slot]);

    for (int minpts_index = minpts_begin + lane_id;
         minpts_index < segment_end;
         minpts_index += active_lanes) {
      const int local_group =
        local_group_begin + (minpts_index - minpts_begin);
      const std::int64_t item =
        static_cast<std::int64_t>(local_group) * n + point;
      const bool is_core = minpts_index < point_limit;
      core_mask[item] = is_core ? std::uint8_t{1} : std::uint8_t{0};
      if (is_core && labels != parents) { labels[item] = parents[item]; }
    }
    __syncwarp(warp_mask);

    // A core neighbor may have a different final root at each minPts value.
    // Keep one exact minimum per configuration in registers while the warp
    // scans each edge only once per small configuration tile. No atomics are
    // required because one warp exclusively owns this target point.
    const int first_border_minpts =
      point_limit > minpts_begin ? point_limit : minpts_begin;
    for (int chunk_begin = first_border_minpts;
         chunk_begin < segment_end;
         chunk_begin += kBorderConfigTile) {
      const int chunk_end =
        chunk_begin + kBorderConfigTile < segment_end
          ? chunk_begin + kBorderConfigTile
          : segment_end;
      const int chunk_count = chunk_end - chunk_begin;
      int selected[kBorderConfigTile];
#pragma unroll
      for (int config = 0; config < kBorderConfigTile; ++config) {
        selected[config] = n;
      }

      for (int edge = row_begin + lane_id; edge < row_end; edge += active_lanes) {
        if (edge_levels != nullptr &&
            static_cast<int>(edge_levels[edge]) > eps_index) {
          continue;
        }
        const int neighbor = column_indices[edge];
        const std::size_t neighbor_core_slot =
          static_cast<std::size_t>(eps_index) * n + neighbor;
        int neighbor_limit = static_cast<int>(core_limits[neighbor_core_slot]);
        if (neighbor_limit > chunk_end) { neighbor_limit = chunk_end; }
        const int eligible_count =
          neighbor_limit > chunk_begin ? neighbor_limit - chunk_begin : 0;
#pragma unroll
        for (int config = 0; config < kBorderConfigTile; ++config) {
          if (config >= eligible_count) { break; }
          const int minpts_index = chunk_begin + config;
          const int local_group =
            local_group_begin + (minpts_index - minpts_begin);
          const std::int64_t parent_slot =
            static_cast<std::int64_t>(local_group) * n + neighbor;
          const int neighbor_root = parents[parent_slot];
          if (neighbor_root < selected[config]) {
            selected[config] = neighbor_root;
          }
        }
      }

#pragma unroll
      for (int config = 0; config < kBorderConfigTile; ++config) {
        if (config >= chunk_count) { break; }
        selected[config] =
          reduce_warp_min(selected[config], warp_mask, lane_id, active_lanes);
      }
      if (lane_id == 0) {
#pragma unroll
        for (int config = 0; config < kBorderConfigTile; ++config) {
          if (config >= chunk_count) { break; }
          const int minpts_index = chunk_begin + config;
          const int local_group =
            local_group_begin + (minpts_index - minpts_begin);
          const std::int64_t item =
            static_cast<std::int64_t>(local_group) * n + point;
          labels[item] = selected[config] == n ? -1 : selected[config];
        }
      }
    }
  }
}

inline int launch_blocks(std::int64_t total, int threads)
{
  return static_cast<int>(std::min<std::int64_t>(65535, (total + threads - 1) / threads));
}

inline int launch_warp_blocks(std::int64_t total, int threads)
{
  const int warps_per_block = (threads + 31) / 32;
  return static_cast<int>(
    std::min<std::int64_t>(65535, (total + warps_per_block - 1) / warps_per_block));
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
  int local_group = 0;
  while (local_group < batch_groups) {
    const int global_group = group_offset + local_group;
    const int eps_index = global_group / n_minpts;
    const int minpts_begin = global_group - eps_index * n_minpts;
    const int minpts_count =
      std::min(batch_groups - local_group, n_minpts - minpts_begin);
    if (eps_index >= n_eps) { break; }

    assign_eps_segment_kernel<<<launch_blocks(n, threads), threads, 0, stream>>>(
      row_offsets,
      column_indices,
      static_cast<const EdgeIndex*>(edge_levels),
      static_cast<const LimitIndex*>(core_limits),
      parents,
      labels,
      core_mask,
      n,
      eps_index,
      minpts_begin,
      minpts_count,
      local_group);
    DBSCAN_CUDA_TRY(cudaGetLastError());
    assign_eps_segment_warp_kernel
      <<<launch_warp_blocks(n, threads), threads, 0, stream>>>(
        row_offsets,
        column_indices,
        static_cast<const EdgeIndex*>(edge_levels),
        static_cast<const LimitIndex*>(core_limits),
        parents,
        labels,
        core_mask,
        n,
        eps_index,
        minpts_begin,
        minpts_count,
        local_group);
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
  // Null column and edge-level pointers are the canonical representation of
  // an empty CSR.  Border traversal has no edges to inspect in that case.  If
  // columns exist, every multi-eps edge still requires its first-eps level.
  if (n_eps > 1 && column_indices != nullptr && edge_levels == nullptr) {
    throw std::invalid_argument(
      "multi-eps CSR border assignment requires materialized edge levels");
  }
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
