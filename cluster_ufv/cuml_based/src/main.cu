/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#include "dbscan_multi.cuh"
#include "workspace.cuh"

#include <cuda_runtime.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#define DBSCAN_HAS_CUDA_PROFILER_API 1
#else
#define DBSCAN_HAS_CUDA_PROFILER_API 0
#endif

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using dbscan_multi::DeviceBuffer;
using dbscan_multi::DeviceInput;
using dbscan_multi::DistanceBackend;
using dbscan_multi::GraphBackend;
using dbscan_multi::RunOptions;
using dbscan_multi::RunResult;

[[noreturn]] void usage_error(const std::string& message)
{
  throw std::invalid_argument(
    message +
    "\nusage:\n"
    "  cuml_based_dbscan seq input labels core N D eps minPts [options]\n"
    "  cuml_based_dbscan multi_eps input labels core N D minPts E eps... [options]\n"
    "  cuml_based_dbscan multi_minpts input labels core N D eps M minPts... [options]\n"
    "  cuml_based_dbscan multi_both input labels core N D E M eps... minPts... [options]\n"
    "options: --batch-rows N --config-batch-size N --max-graph-mbytes MiB\n"
    "         --memory-fraction F --threads N --distance-backend auto|direct|tiled|cublas\n"
    "         --graph-backend auto|csr|packed|streaming\n"
    "         --final-relabel 0|1 --no-warmup");
}

int parse_int(const char* text, const char* name)
{
  if (text == nullptr || *text == '\0') { usage_error(std::string{name} + " is empty"); }
  char* end       = nullptr;
  errno           = 0;
  const long long value = std::strtoll(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' ||
      value < std::numeric_limits<int>::min() ||
      value > std::numeric_limits<int>::max()) {
    usage_error(std::string{"invalid integer for "} + name + ": " + text);
  }
  return static_cast<int>(value);
}

double parse_double(const char* text, const char* name)
{
  if (text == nullptr || *text == '\0') { usage_error(std::string{name} + " is empty"); }
  char* end = nullptr;
  errno     = 0;
  const double value = std::strtod(text, &end);
  if (errno != 0 || end == text || *end != '\0' || !std::isfinite(value)) {
    usage_error(std::string{"invalid finite number for "} + name + ": " + text);
  }
  return value;
}

float parse_float(const char* text, const char* name)
{
  const double value = parse_double(text, name);
  if (value < -std::numeric_limits<float>::max() ||
      value > std::numeric_limits<float>::max()) {
    usage_error(std::string{"float32 overflow for "} + name);
  }
  return static_cast<float>(value);
}

const char* require_argument(int index, int argc, char** argv, const char* name)
{
  if (index >= argc) { usage_error(std::string{"missing argument: "} + name); }
  return argv[index];
}

std::vector<float> read_f32_exact(const std::string& path, std::size_t count)
{
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) { throw std::runtime_error("cannot open input file: " + path); }
  const std::streamoff size = input.tellg();
  const std::size_t expected = dbscan_multi::checked_bytes(count, sizeof(float));
  if (size < 0 || static_cast<unsigned long long>(size) != expected) {
    throw std::runtime_error("input file size mismatch: expected " +
                             std::to_string(expected) + " bytes, got " +
                             std::to_string(static_cast<long long>(size)));
  }
  input.seekg(0);
  std::vector<float> values(count);
  input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(expected));
  if (!input) { throw std::runtime_error("failed while reading input file: " + path); }
  return values;
}

template <typename T>
void write_exact(const std::string& path, const std::vector<T>& values)
{
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) { throw std::runtime_error("cannot open output file: " + path); }
  const std::size_t bytes = dbscan_multi::checked_bytes(values.size(), sizeof(T));
  output.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(bytes));
  if (!output) { throw std::runtime_error("failed while writing output file: " + path); }
}

bool environment_warmup_default()
{
  const char* value = std::getenv("DBSCAN_CUDA_WARMUP");
  if (value == nullptr) { return true; }
  return std::strcmp(value, "0") != 0;
}

DistanceBackend parse_distance_backend(const char* text, const char* name)
{
  if (text == nullptr || *text == '\0') {
    usage_error(std::string{name} + " is empty");
  }
  const std::string value{text};
  if (value == "auto") { return DistanceBackend::kAuto; }
  if (value == "direct") { return DistanceBackend::kDirect; }
  if (value == "tiled") { return DistanceBackend::kTiled; }
  if (value == "cublas") { return DistanceBackend::kCublas; }
  usage_error(std::string{"invalid value for "} + name + ": " + value +
              " (expected auto, direct, tiled, or cublas)");
}

GraphBackend parse_graph_backend(const char* text, const char* name)
{
  if (text == nullptr || *text == '\0') {
    usage_error(std::string{name} + " is empty");
  }
  const std::string value{text};
  if (value == "auto") { return GraphBackend::kAuto; }
  if (value == "csr") { return GraphBackend::kCsr; }
  if (value == "packed" || value == "packed_levels") {
    return GraphBackend::kPacked;
  }
  if (value == "streaming") { return GraphBackend::kStreaming; }
  usage_error(std::string{"invalid value for "} + name + ": " + value +
              " (expected auto, csr, packed, or streaming)");
}

bool has_distance_backend_option(int argc, char** argv)
{
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--distance-backend" || option == "--distance_backend") {
      return true;
    }
  }
  return false;
}

bool has_graph_backend_option(int argc, char** argv)
{
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--graph-backend" || option == "--graph_backend") {
      return true;
    }
  }
  return false;
}

void apply_environment_options(RunOptions& options,
                               bool apply_distance_backend,
                               bool apply_graph_backend)
{
  if (const char* value = std::getenv("DBSCAN_BATCH_ROWS")) {
    options.batch_rows = parse_int(value, "DBSCAN_BATCH_ROWS");
  }
  if (const char* value = std::getenv("DBSCAN_CONFIG_BATCH_SIZE")) {
    options.configuration_batch_size = parse_int(value, "DBSCAN_CONFIG_BATCH_SIZE");
  }
  if (const char* value = std::getenv("DBSCAN_MAX_GRAPH_MBYTES")) {
    options.max_graph_mib = parse_double(value, "DBSCAN_MAX_GRAPH_MBYTES");
  }
  if (apply_distance_backend) {
    if (const char* value = std::getenv("DBSCAN_DISTANCE_BACKEND")) {
      options.distance_backend =
        parse_distance_backend(value, "DBSCAN_DISTANCE_BACKEND");
    }
  }
  if (apply_graph_backend) {
    if (const char* value = std::getenv("DBSCAN_GRAPH_BACKEND")) {
      options.graph_backend =
        parse_graph_backend(value, "DBSCAN_GRAPH_BACKEND");
    }
  }
}

struct Invocation {
  std::string mode;
  std::string input_path;
  std::string labels_path;
  std::string core_path;
  std::string counts_path;
  int n = 0;
  int d = 0;
  std::vector<float> eps;
  std::vector<int> minpts;
  RunOptions options;
  bool warmup = true;
  std::string requested_backend = "cuml_based_csr";
};

Invocation parse_invocation(int argc, char** argv)
{
  if (argc < 2) { usage_error("mode is required"); }
  Invocation invocation;
  invocation.mode        = argv[1];
  invocation.input_path  = require_argument(2, argc, argv, "input");
  invocation.labels_path = require_argument(3, argc, argv, "labels output");
  invocation.core_path   = require_argument(4, argc, argv, "core output");
  invocation.n           = parse_int(require_argument(5, argc, argv, "N"), "N");
  invocation.d           = parse_int(require_argument(6, argc, argv, "D"), "D");
  if (invocation.n < 1 || invocation.d < 1) { usage_error("N and D must both be >= 1"); }
  invocation.warmup      = environment_warmup_default();
  const bool graph_backend_on_cli = has_graph_backend_option(argc, argv);
  apply_environment_options(
    invocation.options,
    !has_distance_backend_option(argc, argv),
    !graph_backend_on_cli);

  int next = 7;
  if (invocation.mode == "seq") {
    invocation.eps.push_back(
      parse_float(require_argument(next++, argc, argv, "eps"), "eps"));
    invocation.minpts.push_back(
      parse_int(require_argument(next++, argc, argv, "minPts"), "minPts"));
  } else if (invocation.mode == "multi_eps") {
    invocation.minpts.push_back(
      parse_int(require_argument(next++, argc, argv, "minPts"), "minPts"));
    const int n_eps =
      parse_int(require_argument(next++, argc, argv, "n_eps"), "n_eps");
    if (n_eps < 1) { usage_error("n_eps must be >= 1"); }
    invocation.eps.reserve(n_eps);
    for (int index = 0; index < n_eps; ++index) {
      invocation.eps.push_back(
        parse_float(require_argument(next++, argc, argv, "eps value"), "eps"));
    }
  } else if (invocation.mode == "multi_minpts") {
    invocation.eps.push_back(
      parse_float(require_argument(next++, argc, argv, "eps"), "eps"));
    const int n_minpts =
      parse_int(require_argument(next++, argc, argv, "n_minpts"), "n_minpts");
    if (n_minpts < 1) { usage_error("n_minpts must be >= 1"); }
    invocation.minpts.reserve(n_minpts);
    for (int index = 0; index < n_minpts; ++index) {
      invocation.minpts.push_back(
        parse_int(require_argument(next++, argc, argv, "minPts value"), "minPts"));
    }
  } else if (invocation.mode == "multi_both") {
    const int n_eps =
      parse_int(require_argument(next++, argc, argv, "n_eps"), "n_eps");
    const int n_minpts =
      parse_int(require_argument(next++, argc, argv, "n_minpts"), "n_minpts");
    if (n_eps < 1 || n_minpts < 1) {
      usage_error("n_eps and n_minpts must both be >= 1");
    }
    invocation.eps.reserve(n_eps);
    invocation.minpts.reserve(n_minpts);
    for (int index = 0; index < n_eps; ++index) {
      invocation.eps.push_back(
        parse_float(require_argument(next++, argc, argv, "eps value"), "eps"));
    }
    for (int index = 0; index < n_minpts; ++index) {
      invocation.minpts.push_back(
        parse_int(require_argument(next++, argc, argv, "minPts value"), "minPts"));
    }
  } else {
    usage_error("unknown mode: " + invocation.mode);
  }

  while (next < argc) {
    const std::string option = argv[next++];
    auto value = [&](const char* name) {
      return require_argument(next++, argc, argv, name);
    };
    if (option == "--batch-rows" || option == "--batch_rows") {
      invocation.options.batch_rows = parse_int(value("batch rows"), "batch rows");
    } else if (option == "--config-batch-size" || option == "--config_batch_size") {
      invocation.options.configuration_batch_size =
        parse_int(value("configuration batch size"), "configuration batch size");
    } else if (option == "--max-graph-mbytes" || option == "--max_graph_mbytes") {
      invocation.options.max_graph_mib =
        parse_double(value("max graph MiB"), "max graph MiB");
    } else if (option == "--memory-fraction" || option == "--memory_fraction") {
      invocation.options.memory_fraction =
        parse_double(value("memory fraction"), "memory fraction");
    } else if (option == "--threads") {
      invocation.options.threads = parse_int(value("threads"), "threads");
    } else if (option == "--distance-backend" ||
               option == "--distance_backend") {
      invocation.options.distance_backend =
        parse_distance_backend(value("distance backend"), "distance backend");
    } else if (option == "--graph-backend" ||
               option == "--graph_backend") {
      invocation.options.graph_backend =
        parse_graph_backend(value("graph backend"), "graph backend");
    } else if (option == "--final-relabel" || option == "--final_relabel") {
      const int enabled = parse_int(value("final relabel"), "final relabel");
      if (enabled != 0 && enabled != 1) { usage_error("final relabel must be 0 or 1"); }
      invocation.options.compact_labels = enabled == 1;
    } else if (option == "--no-compact") {
      invocation.options.compact_labels = false;
    } else if (option == "--no-warmup") {
      invocation.warmup = false;
    } else if (option == "--warmup") {
      const int enabled = parse_int(value("warmup"), "warmup");
      if (enabled != 0 && enabled != 1) { usage_error("warmup must be 0 or 1"); }
      invocation.warmup = enabled == 1;
    } else if (option == "--backend") {
      invocation.requested_backend = value("backend");
      if (invocation.requested_backend != "csr" &&
          invocation.requested_backend != "cuml_like" &&
          invocation.requested_backend != "cuml_based_csr") {
        usage_error("the independent implementation supports only its CSR backend");
      }
      if (!graph_backend_on_cli) {
        invocation.options.graph_backend = GraphBackend::kCsr;
      }
    } else if (option == "--counts-output" || option == "--counts_output") {
      invocation.counts_path = value("counts output");
    } else {
      usage_error("unknown option: " + option);
    }
  }
  return invocation;
}

RunResult execute(const Invocation& invocation, DeviceInput input)
{
  return dbscan_multi::run_dbscan_grid(input,
                                       invocation.eps.data(),
                                       static_cast<int>(invocation.eps.size()),
                                       invocation.minpts.data(),
                                       static_cast<int>(invocation.minpts.size()),
                                       invocation.options);
}

void start_profiler_if_available()
{
#if DBSCAN_HAS_CUDA_PROFILER_API
  DBSCAN_CUDA_TRY(cudaProfilerStart());
#endif
}

void stop_profiler_if_available()
{
#if DBSCAN_HAS_CUDA_PROFILER_API
  DBSCAN_CUDA_TRY(cudaProfilerStop());
#endif
}

void print_result(const Invocation& invocation, const RunResult& result)
{
  std::int64_t noise_total = 0;
  std::int64_t core_total  = 0;
  std::int64_t clusters_total = 0;
  const int groups = result.n_eps * result.n_minpts;
  for (int group = 0; group < groups; ++group) {
    std::unordered_set<std::int32_t> clusters;
    for (int point = 0; point < result.n_rows; ++point) {
      const std::size_t offset = static_cast<std::size_t>(group) * result.n_rows + point;
      if (result.labels[offset] < 0) {
        ++noise_total;
      } else {
        clusters.insert(result.labels[offset]);
      }
      core_total += result.core_mask[offset] != 0;
    }
    clusters_total += static_cast<std::int64_t>(clusters.size());
  }

  const int configuration_batch_size =
    result.workspace.configuration_batch_size > 0
      ? result.workspace.configuration_batch_size
      : groups;
  const int num_batches =
    1 + (groups - 1) / configuration_batch_size;
  const char* resolved_graph_backend =
    dbscan_multi::graph_backend_name(result.workspace.graph_backend);
  std::cout << std::fixed << std::setprecision(6)
            << "implementation=cuml_based"
            << " mode=" << invocation.mode
            << " groups=" << groups
            << " n=" << result.n_rows
            << " d=" << result.n_cols
            << " n_eps=" << result.n_eps
            << " n_minpts=" << result.n_minpts
            << " backend=cuml_based_" << resolved_graph_backend
            << " requested_backend=" << invocation.requested_backend
            << " graph_backend_requested="
            << dbscan_multi::graph_backend_name(
                 invocation.options.graph_backend)
            << " graph_backend_resolved=" << resolved_graph_backend
            << " graph_selection_reason="
            << dbscan_multi::graph_selection_reason_name(
                 result.workspace.graph_selection_reason)
            << " distance_backend_requested="
            << dbscan_multi::distance_backend_name(
                 invocation.options.distance_backend)
            << " distance_backend_resolved="
            << dbscan_multi::distance_backend_name(
                 result.workspace.distance_backend)
            << " distance_tile_rows=" << result.workspace.distance_tile_rows
            << " distance_tile_columns="
            << result.workspace.distance_tile_columns
            << " distance_feature_tile="
            << result.workspace.distance_feature_tile
            << " distance_workspace_bytes="
            << result.workspace.distance_workspace_bytes
            << " generic_parameter_path=1"
            << " parameter_order=original"
            << " cuda_warmup=" << (invocation.warmup ? 1 : 0)
            << " final_relabel=" << (invocation.options.compact_labels ? 1 : 0)
            << " batch_size=" << result.workspace.batch_rows
            << " batch_rows=" << result.workspace.batch_rows
            << " config_batch_size=" << result.workspace.configuration_batch_size
            << " num_batches=" << num_batches
            << " nnz=" << result.workspace.nnz
            << " avg_degree="
            << static_cast<double>(result.workspace.nnz) / result.n_rows
            << " estimated_graph_density="
            << result.workspace.estimated_graph_density
            << " estimated_nnz=" << result.workspace.estimated_nnz
            << " graph_density_sampled_pairs="
            << result.workspace.graph_density_sampled_pairs
            << " graph_density_sampled_edges="
            << result.workspace.graph_density_sampled_edges
            << " estimated_packed_graph_bytes="
            << result.workspace.estimated_packed_graph_bytes
            << " estimated_csr_graph_bytes="
            << result.workspace.estimated_csr_graph_bytes
            << " estimated_packed_peak_bytes="
            << result.workspace.estimated_packed_peak_bytes
            << " estimated_csr_peak_bytes="
            << result.workspace.estimated_csr_peak_bytes
            << " estimated_packed_distance_evaluations="
            << result.workspace.estimated_packed_distance_evaluations
            << " estimated_csr_distance_evaluations="
            << result.workspace.estimated_csr_distance_evaluations
            << " estimated_packed_fits="
            << (result.workspace.estimated_packed_fits ? 1 : 0)
            << " estimated_csr_fits="
            << (result.workspace.estimated_csr_fits ? 1 : 0)
            << " graph_mbytes="
            << static_cast<double>(result.workspace.graph_bytes) / (1024.0 * 1024.0)
            << " memory_budget_bytes=" << result.workspace.memory_budget_bytes
            << " workspace_bytes=" << result.workspace.peak_bytes
            << " edge_level_type="
            << dbscan_multi::parameter_index_name(result.workspace.edge_level_storage)
            << " edge_level_bytes="
            << dbscan_multi::parameter_index_width(result.workspace.edge_level_storage)
            << " edge_levels_materialized="
            << (result.workspace.edge_levels_materialized ? 1 : 0)
            << " fixed_eps_bitset_bytes="
            << result.workspace.fixed_eps_bitset_bytes
            << " fixed_eps_triangular="
            << (result.workspace.fixed_eps_triangular ? 1 : 0)
            << " fixed_eps_bitset="
            << (result.workspace.fixed_eps_bitset ? 1 : 0)
            << " distance_autotune_direct_ms="
            << result.workspace.distance_autotune_direct_ms
            << " distance_autotune_tiled_ms="
            << result.workspace.distance_autotune_tiled_ms
            << " distance_autotune_cublas_ms="
            << result.workspace.distance_autotune_cublas_ms
            << " distance_autotune_sample_tiles="
            << result.workspace.distance_autotune_sample_tiles
            << " distance_autotune_samples_per_candidate="
            << result.workspace.distance_autotune_samples_per_candidate
            << " distance_autotune_cache_hit="
            << (result.workspace.distance_autotune_cache_hit ? 1 : 0)
            << " core_limit_type="
            << dbscan_multi::parameter_index_name(result.workspace.core_limit_storage)
            << " core_limit_bytes="
            << dbscan_multi::parameter_index_width(result.workspace.core_limit_storage)
            << " neighborhood_ms=" << result.timings.neighborhood_ms
            << " csr_count_and_sum_ms="
            << result.timings.csr_count_and_sum_ms
            << " csr_scan_ms=" << result.timings.csr_scan_ms
            << " csr_adjacency_build_ms="
            << result.timings.csr_adjacency_build_ms
            << " core_marking_ms=" << result.timings.core_marking_ms
            << " graph_or_union_ms=" << result.timings.graph_or_union_ms
            << " border_assignment_ms=" << result.timings.border_assignment_ms
            << " event_degree_ms=" << result.timings.neighborhood_ms
            << " event_mark_ms=" << result.timings.core_marking_ms
            << " event_connect_graph_ms=" << result.timings.graph_or_union_ms
            << " event_assign_graph_ms=" << result.timings.border_assignment_ms
            << " event_total_ms=" << result.timings.total_ms
            << " total_ms=" << result.timings.total_ms
            << " timing_scope=gpu_stages_only"
            << " clusters_total=" << clusters_total
            << " core_points_total=" << core_total
            << " noise_total=" << noise_total << '\n';
}

} // namespace

int main(int argc, char** argv)
{
  try {
    const Invocation invocation = parse_invocation(argc, argv);
    const std::size_t input_items =
      dbscan_multi::checked_elements(static_cast<std::size_t>(invocation.n),
                                     static_cast<std::size_t>(invocation.d));
    std::vector<float> host_input = read_f32_exact(invocation.input_path, input_items);
    for (std::size_t index = 0; index < host_input.size(); ++index) {
      if (!std::isfinite(host_input[index])) {
        throw std::invalid_argument("input contains a non-finite float32 value at index " +
                                    std::to_string(index));
      }
    }
    DeviceBuffer<float> device_input(input_items);
    DBSCAN_CUDA_TRY(cudaMemcpy(device_input.data(),
                               host_input.data(),
                               dbscan_multi::checked_bytes(input_items, sizeof(float)),
                               cudaMemcpyHostToDevice));
    DeviceInput input{device_input.data(), invocation.n, invocation.d};

    if (invocation.warmup) {
      RunResult warmup = execute(invocation, input);
      DBSCAN_CUDA_TRY(cudaDeviceSynchronize());
    }

    start_profiler_if_available();
    RunResult measured = execute(invocation, input);
    stop_profiler_if_available();

    write_exact(invocation.labels_path, measured.labels);
    std::vector<std::int32_t> core_i32(measured.core_mask.size());
    for (std::size_t index = 0; index < measured.core_mask.size(); ++index) {
      core_i32[index] = measured.core_mask[index] == 0 ? 0 : 1;
    }
    write_exact(invocation.core_path, core_i32);
    if (!invocation.counts_path.empty()) {
      write_exact(invocation.counts_path, measured.neighbor_counts);
    }
    print_result(invocation, measured);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "cuml_based_dbscan: " << error.what() << '\n';
    return 2;
  }
}
