/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include <cuda_runtime.h>

namespace dbscan_multi {
namespace detail {

__device__ __forceinline__ int atomic_load_parent(const int* address)
{
  // All accesses that can overlap a Union-Find update are atomic. atomicAdd(0)
  // is supported for int32 on every CUDA architecture in this project's scope.
  return atomicAdd(const_cast<int*>(address), 0);
}

__device__ __forceinline__ int find_root(const int* parent, long long base, int point)
{
  int current = point;
  int next    = atomic_load_parent(parent + base + current);
  while (next != current) {
    current = next;
    next    = atomic_load_parent(parent + base + current);
  }
  return current;
}

__device__ __forceinline__ void union_roots(int* parent, long long base, int lhs, int rhs)
{
  while (true) {
    const int lhs_root = find_root(parent, base, lhs);
    const int rhs_root = find_root(parent, base, rhs);
    if (lhs_root == rhs_root) { return; }

    const int higher = lhs_root > rhs_root ? lhs_root : rhs_root;
    const int lower  = lhs_root > rhs_root ? rhs_root : lhs_root;
    const int old    = atomicCAS(parent + base + higher, higher, lower);
    if (old == higher) { return; }
  }
}

} // namespace detail
} // namespace dbscan_multi
