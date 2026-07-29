/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Independent multi-parameter DBSCAN orchestration informed by cuML's
 * degree -> adjacency/CSR -> connected-components decomposition.
 */
#include "dbscan_multi.cuh"

#include "internal.cuh"
#include "parameter_grid.cuh"
#include "workspace.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbscan_multi {
namespace {

void validate_input(DeviceInput input, const RunOptions& options)
{
  if (input.data == nullptr) { throw std::invalid_argument("input.data must be a device pointer"); }
  if (input.n_rows < 1 || input.n_cols < 1) {
    throw std::invalid_argument("N and D must both be >= 1");
  }
  if (!std::isfinite(options.memory_fraction) || options.memory_fraction <= 0.0 ||
      options.memory_fraction > 1.0) {
    throw std::invalid_argument("memory_fraction must be in (0, 1]");
  }
  if (options.batch_rows < 0 || options.configuration_batch_size < 0) {
    throw std::invalid_argument("batch sizes cannot be negative");
  }

  cudaDeviceProp properties{};
  int device = 0;
  DBSCAN_CUDA_TRY(cudaGetDevice(&device));
  DBSCAN_CUDA_TRY(cudaGetDeviceProperties(&properties, device));
  if (options.threads < 1 || options.threads > properties.maxThreadsPerBlock) {
    throw std::invalid_argument("threads must be supported by the selected CUDA device");
  }
}

void compact_one_configuration(std::int32_t* labels, int n)
{
  std::unordered_map<std::int32_t, std::int32_t> compact;
  compact.reserve(static_cast<std::size_t>(n) / 4 + 1);
  std::int32_t next = 0;
  for (int point = 0; point < n; ++point) {
    const std::int32_t label = labels[point];
    if (label < 0) { continue; }
    auto [position, inserted] = compact.emplace(label, next);
    if (inserted) { ++next; }
    labels[point] = position->second;
  }
}

std::size_t as_budget(std::size_t free_bytes, double fraction)
{
  return static_cast<std::size_t>(static_cast<long double>(free_bytes) * fraction);
}

void require_graph_budget(std::size_t graph_bytes,
                          std::size_t fixed_phase_bytes,
                          std::size_t workspace_budget,
                          const RunOptions& options)
{
  const long double graph_mib =
    static_cast<long double>(graph_bytes) / (1024.0L * 1024.0L);
  if (options.max_graph_mib > 0.0 && graph_mib > options.max_graph_mib) {
    throw std::runtime_error("max-eps CSR requires " +
                             std::to_string(static_cast<double>(graph_mib)) +
                             " MiB, exceeding --max-graph-mbytes=" +
                             std::to_string(options.max_graph_mib));
  }
  if (fixed_phase_bytes > workspace_budget ||
      graph_bytes > workspace_budget - fixed_phase_bytes) {
    throw std::runtime_error(
      "insufficient device memory for max-eps CSR and graph-construction workspace");
  }
}

} // namespace

RunResult run_dbscan_grid(DeviceInput input,
                          const float* eps_values,
                          int n_eps,
                          const int* minpts_values,
                          int n_minpts,
                          const RunOptions& options)
{
  validate_input(input, options);
  const ParameterGrid grid =
    ParameterGrid::make(eps_values, n_eps, minpts_values, n_minpts);
  const int n      = input.n_rows;
  const int d      = input.n_cols;
  const int groups = n_eps * n_minpts;
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps), static_cast<std::size_t>(n));
  const std::size_t group_items =
    checked_elements(static_cast<std::size_t>(groups), static_cast<std::size_t>(n));

  RunResult result;
  result.n_rows   = n;
  result.n_cols   = d;
  result.n_eps    = n_eps;
  result.n_minpts = n_minpts;
  result.labels.resize(group_items);
  result.core_mask.resize(group_items);
  result.neighbor_counts.resize(count_items);
  result.workspace.edge_level_storage = choose_edge_level_storage(n_eps);
  result.workspace.core_limit_storage = choose_core_limit_storage(n_minpts);
  result.workspace.batch_rows =
    options.batch_rows > 0 ? std::min(options.batch_rows, n) : std::min(n, 8192);

  std::size_t initial_free_bytes = 0;
  std::size_t device_total_bytes = 0;
  DBSCAN_CUDA_TRY(cudaMemGetInfo(&initial_free_bytes, &device_total_bytes));
  const std::size_t workspace_budget =
    as_budget(initial_free_bytes, options.memory_fraction);
  result.workspace.memory_budget_bytes = workspace_budget;

  CudaStream stream;
  DeviceBuffer<float> device_eps(n_eps);
  DeviceBuffer<int> device_minpts(n_minpts);
  DeviceBuffer<int> counts(count_items);
  DeviceBuffer<int> degree(n);
  DeviceBuffer<int> row_offsets(static_cast<std::size_t>(n) + 1);
  DeviceBuffer<unsigned long long> device_nnz(1);

  DBSCAN_CUDA_TRY(cudaMemcpyAsync(device_eps.data(),
                                  grid.eps_squared.data(),
                                  checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
                                  cudaMemcpyHostToDevice,
                                  stream));
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(device_minpts.data(),
                                  grid.minpts.data(),
                                  checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int)),
                                  cudaMemcpyHostToDevice,
                                  stream));

  const std::size_t scan_bytes =
    detail::scan_temp_storage_bytes(degree.data(), row_offsets.data(), n, stream);
  DeviceBuffer<std::uint8_t> scan_temporary(scan_bytes);

  float count_and_sum_ms = measure_gpu(stream, [&] {
    detail::launch_count_neighbors(input.data,
                                   n,
                                   d,
                                   device_eps.data(),
                                   n_eps,
                                   counts.data(),
                                   degree.data(),
                                   result.workspace.batch_rows,
                                   options.threads,
                                   stream);
    detail::launch_sum_degrees(
      degree.data(), n, device_nnz.data(), options.threads, stream);
  });

  unsigned long long nnz_unsigned = 0;
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(&nnz_unsigned,
                                  device_nnz.data(),
                                  sizeof(nnz_unsigned),
                                  cudaMemcpyDeviceToHost,
                                  stream));
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  if (nnz_unsigned > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(
      "max-eps graph has more than INT_MAX directed edges; int32 CSR is unsupported");
  }
  const int nnz = static_cast<int>(nnz_unsigned);
  result.workspace.nnz = nnz;

  const float scan_ms = measure_gpu(stream, [&] {
    detail::inclusive_scan_degrees(degree.data(),
                                   row_offsets.data(),
                                   n,
                                   scan_temporary.data(),
                                   scan_bytes,
                                   stream);
  });

  const std::size_t edge_level_bytes = checked_bytes(
    static_cast<std::size_t>(nnz),
    parameter_index_width(result.workspace.edge_level_storage));
  const std::size_t core_limit_bytes =
    checked_bytes(count_items, parameter_index_width(result.workspace.core_limit_storage));
  const std::size_t graph_bytes =
    checked_sum({checked_bytes(static_cast<std::size_t>(n) + 1, sizeof(int)),
                 checked_bytes(static_cast<std::size_t>(nnz), sizeof(int)),
                 edge_level_bytes});
  const std::size_t minimum_config_bytes =
    checked_bytes(static_cast<std::size_t>(n), sizeof(int) * 2 + sizeof(std::uint8_t));
  const std::size_t fixed_phase_bytes =
    checked_sum({device_eps.bytes(),
                 device_minpts.bytes(),
                 counts.bytes(),
                 degree.bytes(),
                 device_nnz.bytes(),
                 scan_temporary.bytes(),
                 core_limit_bytes});
  require_graph_budget(graph_bytes,
                       fixed_phase_bytes,
                       workspace_budget,
                       options);

  DeviceBuffer<int> column_indices(nnz);
  DeviceBuffer<std::uint8_t> edge_levels(edge_level_bytes);
  const float adjacency_ms = measure_gpu(stream, [&] {
    detail::launch_build_adjacency(input.data,
                                   n,
                                   d,
                                   device_eps.data(),
                                   n_eps,
                                   row_offsets.data(),
                                   column_indices.data(),
                                   edge_levels.data(),
                                   result.workspace.edge_level_storage,
                                   result.workspace.batch_rows,
                                   options.threads,
                                   stream);
  });
  result.timings.neighborhood_ms = count_and_sum_ms + scan_ms + adjacency_ms;

  DeviceBuffer<std::uint8_t> core_limits(core_limit_bytes);
  result.timings.core_marking_ms = measure_gpu(stream, [&] {
    detail::launch_compute_core_limits(counts.data(),
                                       n,
                                       n_eps,
                                       device_minpts.data(),
                                       n_minpts,
                                       core_limits.data(),
                                       result.workspace.core_limit_storage,
                                       options.threads,
                                       stream);
  });

  for (int sorted_eps = 0; sorted_eps < n_eps; ++sorted_eps) {
    const int original_eps = grid.eps_sorted_to_original[sorted_eps];
    DBSCAN_CUDA_TRY(cudaMemcpyAsync(
      result.neighbor_counts.data() + static_cast<std::size_t>(original_eps) * n,
      counts.data() + static_cast<std::size_t>(sorted_eps) * n,
      checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
      cudaMemcpyDeviceToHost,
      stream));
  }
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));

  // These buffers are not needed by connected components or border
  // assignment. Releasing them before configuration batching keeps the
  // single memory budget valid and increases the number of configurations
  // that can share one batch.
  device_eps.release();
  device_minpts.release();
  counts.release();
  degree.release();
  device_nnz.release();
  scan_temporary.release();

  const std::size_t bytes_per_configuration = minimum_config_bytes;
  const std::size_t live_graph_and_core =
    checked_sum({graph_bytes, core_limits.bytes()});
  if (live_graph_and_core > workspace_budget ||
      bytes_per_configuration > workspace_budget - live_graph_and_core) {
    throw std::runtime_error(
      "the configured memory budget cannot hold one configuration batch");
  }
  const std::size_t configuration_budget =
    workspace_budget - live_graph_and_core;
  int config_batch_size = options.configuration_batch_size;
  if (config_batch_size == 0) {
    const std::size_t possible =
      configuration_budget / bytes_per_configuration;
    config_batch_size =
      static_cast<int>(std::min<std::size_t>(groups, std::max<std::size_t>(1, possible)));
  } else {
    config_batch_size = std::min(config_batch_size, groups);
    const std::size_t requested =
      checked_elements(static_cast<std::size_t>(config_batch_size), bytes_per_configuration);
    if (requested > configuration_budget) {
      throw std::runtime_error("requested configuration batch does not fit the memory budget");
    }
  }
  result.workspace.configuration_batch_size = config_batch_size;

  const std::size_t batch_items =
    checked_elements(static_cast<std::size_t>(config_batch_size), static_cast<std::size_t>(n));
  DeviceBuffer<int> parents(batch_items);
  DeviceBuffer<int> batch_labels(batch_items);
  DeviceBuffer<std::uint8_t> batch_core_mask(batch_items);

  for (int group_offset = 0; group_offset < groups;) {
    const int batch_groups = std::min(config_batch_size, groups - group_offset);
    result.timings.graph_or_union_ms += measure_gpu(stream, [&] {
      detail::launch_initialize_parents(
        parents.data(), batch_groups, n, options.threads, stream);
      detail::launch_connect_components(row_offsets.data(),
                                        column_indices.data(),
                                        edge_levels.data(),
                                        result.workspace.edge_level_storage,
                                        core_limits.data(),
                                        result.workspace.core_limit_storage,
                                        parents.data(),
                                        n,
                                        n_eps,
                                        n_minpts,
                                        group_offset,
                                        batch_groups,
                                        options.threads,
                                        stream);
      detail::launch_flatten_parents(
        parents.data(), batch_groups, n, options.threads, stream);
    });

    result.timings.border_assignment_ms += measure_gpu(stream, [&] {
      detail::launch_assign_borders(row_offsets.data(),
                                    column_indices.data(),
                                    edge_levels.data(),
                                    result.workspace.edge_level_storage,
                                    core_limits.data(),
                                    result.workspace.core_limit_storage,
                                    parents.data(),
                                    batch_labels.data(),
                                    batch_core_mask.data(),
                                    n,
                                    n_eps,
                                    n_minpts,
                                    group_offset,
                                    batch_groups,
                                    options.threads,
                                    stream);
    });

    for (int local_group = 0; local_group < batch_groups; ++local_group) {
      const int sorted_group   = group_offset + local_group;
      const int sorted_eps     = sorted_group / n_minpts;
      const int sorted_minpts  = sorted_group - sorted_eps * n_minpts;
      const int original_eps   = grid.eps_sorted_to_original[sorted_eps];
      const int original_minpts = grid.minpts_sorted_to_original[sorted_minpts];
      const int original_group = original_eps * n_minpts + original_minpts;
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.labels.data() + static_cast<std::size_t>(original_group) * n,
        batch_labels.data() + static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
        cudaMemcpyDeviceToHost,
        stream));
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.core_mask.data() + static_cast<std::size_t>(original_group) * n,
        batch_core_mask.data() + static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(std::uint8_t)),
        cudaMemcpyDeviceToHost,
        stream));
    }
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
    group_offset += batch_groups;
  }

  if (options.compact_labels) {
    for (int group = 0; group < groups; ++group) {
      compact_one_configuration(
        result.labels.data() + static_cast<std::size_t>(group) * n, n);
    }
  }

  result.timings.total_ms = result.timings.neighborhood_ms +
                            result.timings.core_marking_ms +
                            result.timings.graph_or_union_ms +
                            result.timings.border_assignment_ms;
  result.workspace.fixed_bytes = fixed_phase_bytes;
  result.workspace.graph_bytes = graph_bytes;
  result.workspace.config_batch_bytes =
    parents.bytes() + batch_labels.bytes() + batch_core_mask.bytes();
  const std::size_t graph_construction_peak =
    checked_sum({result.workspace.fixed_bytes, result.workspace.graph_bytes});
  const std::size_t configuration_peak =
    checked_sum({result.workspace.graph_bytes,
                 core_limits.bytes(),
                 result.workspace.config_batch_bytes});
  result.workspace.peak_bytes =
    std::max(graph_construction_peak, configuration_peak);
  return result;
}

} // namespace dbscan_multi
