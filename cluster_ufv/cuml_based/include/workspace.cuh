/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "dbscan_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dbscan_multi {

inline std::size_t checked_bytes(std::size_t elements, std::size_t element_size)
{
  if (element_size != 0 && elements > std::numeric_limits<std::size_t>::max() / element_size) {
    throw std::overflow_error("device allocation size overflow");
  }
  return elements * element_size;
}

inline std::size_t checked_elements(std::size_t lhs, std::size_t rhs)
{
  if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
    throw std::overflow_error("element count overflow");
  }
  return lhs * rhs;
}

inline std::size_t checked_sum(std::initializer_list<std::size_t> values)
{
  std::size_t total = 0;
  for (std::size_t value : values) {
    if (value > std::numeric_limits<std::size_t>::max() - total) {
      throw std::overflow_error("byte count sum overflow");
    }
    total += value;
  }
  return total;
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { allocate(count); }
  ~DeviceBuffer() { release(); }

  DeviceBuffer(const DeviceBuffer&)            = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
  {
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
  {
    if (this != &other) {
      release();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  void allocate(std::size_t count)
  {
    release();
    if (count == 0) { return; }
    DBSCAN_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&data_), checked_bytes(count, sizeof(T))));
    size_ = count;
  }

  void release() noexcept
  {
    if (data_ != nullptr) { cudaFree(data_); }
    data_ = nullptr;
    size_ = 0;
  }

  T* data() { return data_; }
  const T* data() const { return data_; }
  std::size_t size() const { return size_; }
  std::size_t bytes() const { return size_ * sizeof(T); }
  explicit operator bool() const { return data_ != nullptr; }

 private:
  T* data_          = nullptr;
  std::size_t size_ = 0;
};

class CudaStream {
 public:
  CudaStream() { DBSCAN_CUDA_TRY(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~CudaStream()
  {
    if (stream_ != nullptr) { cudaStreamDestroy(stream_); }
  }
  CudaStream(const CudaStream&)            = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  operator cudaStream_t() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

template <typename Callable>
float measure_gpu(cudaStream_t stream, Callable&& callable)
{
  cudaEvent_t start = nullptr;
  cudaEvent_t stop  = nullptr;
  DBSCAN_CUDA_TRY(cudaEventCreate(&start));
  try {
    DBSCAN_CUDA_TRY(cudaEventCreate(&stop));
    DBSCAN_CUDA_TRY(cudaEventRecord(start, stream));
    callable();
    DBSCAN_CUDA_TRY(cudaEventRecord(stop, stream));
    DBSCAN_CUDA_TRY(cudaEventSynchronize(stop));
    float elapsed = 0.0f;
    DBSCAN_CUDA_TRY(cudaEventElapsedTime(&elapsed, start, stop));
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    return elapsed;
  } catch (...) {
    if (stop != nullptr) { cudaEventDestroy(stop); }
    cudaEventDestroy(start);
    throw;
  }
}

} // namespace dbscan_multi
