/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "dbscan_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace dbscan_multi {
namespace detail {

// Classify one row-major pair tile. Both functions write row_count *
// column_count int32 levels, using n_eps as the sentinel. Pairs on or below
// the global diagonal are also written as sentinels. Keeping this producer
// contract independent from the graph consumers lets the cuBLAS backend
// provide the same kind of transient tile.
void launch_first_eps_tile_direct(const float* data,
                                  int n,
                                  int d,
                                  const float* eps_squared,
                                  int n_eps,
                                  int row_start,
                                  int row_count,
                                  int column_start,
                                  int column_count,
                                  int threads,
                                  int* first_eps,
                                  std::size_t first_eps_items,
                                  cudaStream_t stream);

void launch_first_eps_tile_tiled(const float* data,
                                 int n,
                                 int d,
                                 const float* eps_squared,
                                 int n_eps,
                                 int row_start,
                                 int row_count,
                                 int column_start,
                                 int column_count,
                                 int* first_eps,
                                 std::size_t first_eps_items,
                                 cudaStream_t stream);

// Shared dispatcher used by every compact graph backend. Keeping the switch
// here ensures empirical tuning and production execute the identical direct,
// tiled, and exact-FP32 cuBLAS producers.
void launch_first_eps_tile(DistanceBackend backend,
                           const float* data,
                           int n,
                           int d,
                           const float* squared_norms,
                           const float* eps_squared,
                           int n_eps,
                           int row_start,
                           int row_count,
                           int column_start,
                           int column_count,
                           int threads,
                           float* dot_products,
                           std::size_t dot_product_items,
                           int* first_eps,
                           std::size_t first_eps_items,
                           cudaStream_t stream);

bool supports_tiled_distance_backend(const cudaDeviceProp& properties);

struct DistanceAutotuneResult {
  DistanceBackend backend = DistanceBackend::kDirect;
  // A cache miss computes norms before timing the cuBLAS candidate. If cuBLAS
  // wins, production may reuse them and charge this time to neighborhood_ms.
  bool squared_norms_ready = false;
  float squared_norms_ms = 0.0f;
  // Robust median timings collected for each candidate. A negative tiled
  // value means that the device cannot launch that producer. These fields are
  // intentionally part of the shared packed/streaming API so callers can
  // report the decision without repeating the benchmark.
  float direct_median_ms = -1.0f;
  float tiled_median_ms = -1.0f;
  float cublas_median_ms = -1.0f;
  int sample_tiles = 0;
  int timing_samples_per_candidate = 0;
  bool cache_hit = false;
};

// Resolve DistanceBackend::kAuto by measuring the three tile producers on the
// selected GPU. The cache is shared by streaming and packed callers.
DistanceAutotuneResult autotune_first_eps_distance_backend(
  int device,
  bool tiled_supported,
  const float* data,
  int n,
  int d,
  const std::vector<float>& host_eps_squared,
  const float* device_eps_squared,
  int n_eps,
  int tile_side,
  int threads,
  float* squared_norms,
  float* dot_products,
  std::size_t dot_product_items,
  int* first_eps,
  std::size_t first_eps_items,
  cudaStream_t stream);

// Memory-bounded exact DBSCAN pipeline. It visits only the upper triangle of
// the pair matrix and keeps at most one row/column tile of edge levels. The
// full max-eps CSR is never materialized.
RunResult run_dbscan_grid_streaming(DeviceInput input,
                                    const float* eps_values,
                                    int n_eps,
                                    const int* minpts_values,
                                    int n_minpts,
                                    const RunOptions& options);

} // namespace detail
} // namespace dbscan_multi
