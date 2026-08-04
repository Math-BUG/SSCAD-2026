/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Pure host-side policy for the automatic graph backend. Keeping the policy
 * separate from CUDA sampling and allocation makes the decision reproducible
 * and independently testable.
 */
#pragma once

#include "dbscan_common.cuh"

#include <cstddef>
#include <cstdint>

namespace dbscan_multi {
namespace detail {

constexpr int kLargeMultiMinptsRows = 8192;
constexpr double kUltraSparseGraphDensity = 0.001;
constexpr double kSparseCsrGraphDensity = 0.02;
constexpr double kCsrFallbackGraphDensity = 0.10;
constexpr std::size_t kPackedComfortBudgetDivisor = 4;

struct GraphSelectionPolicyInput {
  int n_rows = 0;
  int n_cols = 0;
  int n_eps = 0;
  int n_minpts = 0;
  double density = 0.0;
  bool packed_fits = false;
  bool csr_fits = false;
  std::size_t memory_budget_bytes = 0;
  std::size_t estimated_packed_peak_bytes = 0;
  std::uint64_t estimated_packed_distance_evaluations = 0;
  std::uint64_t estimated_csr_distance_evaluations = 0;
};

struct GraphSelectionPolicyDecision {
  GraphBackend backend = GraphBackend::kStreaming;
  GraphSelectionReason reason =
    GraphSelectionReason::kAutoStreamingMemoryFallback;
};

inline constexpr GraphSelectionPolicyDecision choose_graph_backend_from_estimates(
  const GraphSelectionPolicyInput& input)
{
  const std::int64_t groups =
    static_cast<std::int64_t>(input.n_eps) * input.n_minpts;
  if (input.csr_fits && input.n_rows < 64) {
    return {GraphBackend::kCsr, GraphSelectionReason::kAutoTinyCsr};
  }
  if (input.csr_fits && input.density <= kUltraSparseGraphDensity) {
    return {GraphBackend::kCsr,
            GraphSelectionReason::kAutoUltraSparseCsr};
  }

  // The controlled A100 A/B calibration showed that fixed-eps CSR is the
  // faster and smaller representation in this sparse regime when it has no
  // distance-work disadvantage. Apply that calibrated tie-break before the
  // large multi-minPts packed heuristic without extrapolating it to regimes
  // where packed is estimated to perform strictly fewer distance evaluations.
  const bool sparse_csr_regime =
    input.csr_fits && input.density <= kSparseCsrGraphDensity &&
    groups >= 4 && input.n_cols <= 64;
  const bool csr_has_no_distance_disadvantage =
    input.estimated_csr_distance_evaluations <=
    input.estimated_packed_distance_evaluations;
  if (sparse_csr_regime && csr_has_no_distance_disadvantage) {
    return {GraphBackend::kCsr, GraphSelectionReason::kAutoSparseCsr};
  }

  // Packed and the optimized fixed-eps CSR both avoid directed all-pairs
  // recomputation when their compact pair cache fits. Outside the calibrated
  // sparse-CSR regime, prefer packed for large multi-minPts only when it
  // performs no more distance work and its peak has ample memory headroom.
  const bool packed_has_distance_advantage =
    input.estimated_packed_distance_evaluations <=
    input.estimated_csr_distance_evaluations;
  const bool packed_has_memory_headroom =
    input.memory_budget_bytes != 0 &&
    input.estimated_packed_peak_bytes <=
      input.memory_budget_bytes / kPackedComfortBudgetDivisor;
  const bool large_multi_minpts =
    input.n_eps == 1 && input.n_minpts > 1 &&
    input.n_rows >= kLargeMultiMinptsRows;
  if (input.packed_fits && large_multi_minpts &&
      packed_has_distance_advantage && packed_has_memory_headroom) {
    return {GraphBackend::kPacked,
            GraphSelectionReason::kAutoMultiMinptsPacked};
  }

  // Preserve the original sparse-CSR fallback when the packed heuristic is
  // unavailable because of mode, capacity, or memory headroom.
  if (sparse_csr_regime) {
    return {GraphBackend::kCsr, GraphSelectionReason::kAutoSparseCsr};
  }
  if (input.packed_fits) {
    return {GraphBackend::kPacked, GraphSelectionReason::kAutoPacked};
  }
  if (input.csr_fits && input.density <= kCsrFallbackGraphDensity) {
    return {GraphBackend::kCsr,
            GraphSelectionReason::kAutoCsrMemoryFallback};
  }
  return {GraphBackend::kStreaming,
          GraphSelectionReason::kAutoStreamingMemoryFallback};
}

} // namespace detail
} // namespace dbscan_multi
