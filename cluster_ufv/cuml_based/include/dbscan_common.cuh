/*
 * Copyright 2026 SSCAD contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * This is an independent implementation informed by the cuML DBSCAN
 * architecture. See THIRD_PARTY_NOTICES.md for provenance.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dbscan_multi {

class CudaError : public std::runtime_error {
 public:
  explicit CudaError(const std::string& message) : std::runtime_error(message) {}
};

inline void cuda_check(cudaError_t status, const char* expression, const char* file, int line)
{
  if (status == cudaSuccess) { return; }
  throw CudaError(std::string{"CUDA failure at "} + file + ":" + std::to_string(line) +
                  " while evaluating " + expression + ": " + cudaGetErrorString(status));
}

#define DBSCAN_CUDA_TRY(expression) \
  ::dbscan_multi::cuda_check((expression), #expression, __FILE__, __LINE__)

enum class ParameterIndexStorage : std::uint8_t {
  kUint8,
  kUint16,
  kInt32,
};

enum class DistanceBackend : std::uint8_t {
  kAuto,
  kDirect,
  kTiled,
  kCublas,
};

enum class GraphBackend : std::uint8_t {
  kAuto,
  kCsr,
  kPacked,
  kStreaming,
};

enum class GraphSelectionReason : std::uint8_t {
  kExplicit,
  kAutoTinyCsr,
  kAutoUltraSparseCsr,
  kAutoMultiMinptsPacked,
  kAutoSparseCsr,
  kAutoPacked,
  kAutoCsrMemoryFallback,
  kAutoStreamingMemoryFallback,
  kAutoCsrCapacityFallbackPacked,
  kAutoCsrCapacityFallbackStreaming,
};

inline const char* distance_backend_name(DistanceBackend backend)
{
  switch (backend) {
    case DistanceBackend::kAuto: return "auto";
    case DistanceBackend::kDirect: return "direct";
    case DistanceBackend::kTiled: return "tiled";
    case DistanceBackend::kCublas: return "cublas";
  }
  return "unknown";
}

inline const char* graph_backend_name(GraphBackend backend)
{
  switch (backend) {
    case GraphBackend::kAuto: return "auto";
    case GraphBackend::kCsr: return "csr";
    case GraphBackend::kPacked: return "packed";
    case GraphBackend::kStreaming: return "streaming";
  }
  return "unknown";
}

inline const char* graph_selection_reason_name(GraphSelectionReason reason)
{
  switch (reason) {
    case GraphSelectionReason::kExplicit: return "explicit";
    case GraphSelectionReason::kAutoTinyCsr: return "auto_tiny_csr";
    case GraphSelectionReason::kAutoUltraSparseCsr:
      return "auto_ultra_sparse_csr";
    case GraphSelectionReason::kAutoMultiMinptsPacked:
      return "auto_multi_minpts_packed";
    case GraphSelectionReason::kAutoSparseCsr: return "auto_sparse_csr";
    case GraphSelectionReason::kAutoPacked: return "auto_packed";
    case GraphSelectionReason::kAutoCsrMemoryFallback:
      return "auto_csr_memory_fallback";
    case GraphSelectionReason::kAutoStreamingMemoryFallback:
      return "auto_streaming_memory_fallback";
    case GraphSelectionReason::kAutoCsrCapacityFallbackPacked:
      return "auto_csr_capacity_fallback_packed";
    case GraphSelectionReason::kAutoCsrCapacityFallbackStreaming:
      return "auto_csr_capacity_fallback_streaming";
  }
  return "unknown";
}

inline std::size_t parameter_index_width(ParameterIndexStorage storage)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8: return sizeof(std::uint8_t);
    case ParameterIndexStorage::kUint16: return sizeof(std::uint16_t);
    case ParameterIndexStorage::kInt32: return sizeof(std::int32_t);
  }
  throw std::logic_error("unknown parameter index storage");
}

inline const char* parameter_index_name(ParameterIndexStorage storage)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8: return "uint8";
    case ParameterIndexStorage::kUint16: return "uint16";
    case ParameterIndexStorage::kInt32: return "int32";
  }
  return "unknown";
}

// Edge levels store [0, n_eps - 1]. Core limits store [0, n_minpts],
// where zero means "not core for any minPts".
inline ParameterIndexStorage choose_edge_level_storage(int n_eps)
{
  if (n_eps <= 0) { throw std::invalid_argument("n_eps must be >= 1"); }
  if (n_eps <= 256) { return ParameterIndexStorage::kUint8; }
  if (n_eps <= 65536) { return ParameterIndexStorage::kUint16; }
  return ParameterIndexStorage::kInt32;
}

// Packed pair levels also store n_eps itself as the no-edge sentinel. Unlike
// CSR edge levels, the sentinel must therefore fit in the selected type.
inline ParameterIndexStorage choose_pair_level_storage(int n_eps)
{
  if (n_eps <= 0) { throw std::invalid_argument("n_eps must be >= 1"); }
  if (n_eps <= 255) { return ParameterIndexStorage::kUint8; }
  if (n_eps <= 65535) { return ParameterIndexStorage::kUint16; }
  return ParameterIndexStorage::kInt32;
}

inline ParameterIndexStorage choose_core_limit_storage(int n_minpts)
{
  if (n_minpts <= 0) { throw std::invalid_argument("n_minpts must be >= 1"); }
  if (n_minpts <= 255) { return ParameterIndexStorage::kUint8; }
  if (n_minpts <= 65535) { return ParameterIndexStorage::kUint16; }
  return ParameterIndexStorage::kInt32;
}

struct DeviceInput {
  // Row-major float32 device memory. The producer must make this allocation
  // visible to the device before run_dbscan_* is called; the implementation
  // uses and synchronizes its own non-blocking CUDA stream.
  const float* data = nullptr;
  int n_rows        = 0;
  int n_cols        = 0;
};

struct RunOptions {
  int batch_rows              = 0;  // 0: choose from the device and N.
  int configuration_batch_size = 0; // 0: choose from free memory.
  int threads                 = 128;
  double max_graph_mib        = 1024.0; // <= 0 disables this explicit cap.
  double memory_fraction      = 0.80;
  bool compact_labels         = true;
  DistanceBackend distance_backend = DistanceBackend::kAuto;
  GraphBackend graph_backend       = GraphBackend::kAuto;
};

struct StageTimings {
  // CUDA-event timings for the four GPU stages only. They intentionally
  // exclude allocation, host/device transfers, I/O, context creation, and
  // the optional host-side compact-label remap.
  float neighborhood_ms      = 0.0f;
  float core_marking_ms      = 0.0f;
  float graph_or_union_ms    = 0.0f;
  float border_assignment_ms = 0.0f;
  float total_ms             = 0.0f;
  // CSR-only neighborhood decomposition. Other graph backends leave these
  // values at zero so existing aggregate timings remain unchanged.
  float csr_count_and_sum_ms   = 0.0f;
  float csr_scan_ms            = 0.0f;
  float csr_adjacency_build_ms = 0.0f;
};

struct WorkspaceInfo {
  std::size_t memory_budget_bytes = 0;
  std::size_t fixed_bytes       = 0;
  std::size_t graph_bytes       = 0;
  std::size_t config_batch_bytes = 0;
  std::size_t peak_bytes        = 0;
  // Logical directed off-diagonal edges at max(eps), for every graph backend.
  // DBSCAN neighbor_counts still include the point itself.
  std::int64_t nnz              = 0;
  int batch_rows                = 0;
  int configuration_batch_size = 0;
  ParameterIndexStorage edge_level_storage = ParameterIndexStorage::kUint8;
  ParameterIndexStorage core_limit_storage = ParameterIndexStorage::kUint8;
  DistanceBackend distance_backend = DistanceBackend::kDirect;
  GraphBackend graph_backend       = GraphBackend::kCsr;
  GraphSelectionReason graph_selection_reason =
    GraphSelectionReason::kExplicit;
  int distance_tile_rows          = 0;
  int distance_tile_columns       = 0;
  int distance_feature_tile       = 0;
  std::size_t distance_workspace_bytes = 0;
  double estimated_graph_density       = -1.0;
  // Conservative (ceil) estimate using the same off-diagonal nnz definition.
  std::int64_t estimated_nnz           = -1;
  std::uint64_t graph_density_sampled_pairs = 0;
  std::uint64_t graph_density_sampled_edges = 0;
  std::size_t estimated_packed_graph_bytes = 0;
  std::size_t estimated_csr_graph_bytes = 0;
  std::size_t estimated_packed_peak_bytes = 0;
  std::size_t estimated_csr_peak_bytes = 0;
  std::uint64_t estimated_packed_distance_evaluations = 0;
  std::uint64_t estimated_csr_distance_evaluations = 0;
  bool estimated_packed_fits = false;
  bool estimated_csr_fits = false;
  bool edge_levels_materialized = true;
  std::size_t fixed_eps_bitset_bytes = 0;
  bool fixed_eps_triangular = false;
  bool fixed_eps_bitset = false;
  float distance_autotune_direct_ms = -1.0f;
  float distance_autotune_tiled_ms = -1.0f;
  float distance_autotune_cublas_ms = -1.0f;
  int distance_autotune_sample_tiles = 0;
  int distance_autotune_samples_per_candidate = 0;
  bool distance_autotune_cache_hit = false;
};

struct RunResult {
  int n_rows    = 0;
  int n_cols    = 0;
  int n_eps     = 0;
  int n_minpts  = 0;

  // Public layout always follows the parameter order supplied by the caller:
  // combo = eps_index * n_minpts + minpts_index; offset = combo * N + point.
  std::vector<std::int32_t> labels;
  std::vector<std::uint8_t> core_mask;
  std::vector<std::int32_t> neighbor_counts; // eps_index * N + point.

  StageTimings timings;
  WorkspaceInfo workspace;
};

} // namespace dbscan_multi
