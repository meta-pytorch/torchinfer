// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <torch/csrc/stable/tensor.h>

#include <cuda.h>
#include <cuda_runtime.h>

namespace triton {
namespace aot {

#ifndef GRID_DIM_DEFINED_MACRO
struct gridDims {
  int x = 1;
  int y = 1;
  int z = 1;
  cudaStream_t stream = 0;
  gridDims(int _x = 1, int _y = 1, int _z = 1, cudaStream_t _stream = 0)
      : x(_x), y(_y), z(_z), stream(_stream) {}
};
#define GRID_DIM_DEFINED_MACRO
#endif

#ifndef FITS_I32_DEFINED_MACRO
constexpr bool fits_i32(int64_t v) {
  return v >= INT32_MIN && v <= INT32_MAX;
}
#define FITS_I32_DEFINED_MACRO
#endif

#ifndef STORAGE_NBYTES_DEFINED_MACRO
inline int64_t storage_nbytes(const torch::stable::Tensor& t) {
  int64_t nbytes = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_size(t.get(), &nbytes));
  return nbytes;
}
#define STORAGE_NBYTES_DEFINED_MACRO
#endif

// Multi-forward emits one .so per forward method with the same selector symbol.
// Hide it so calls bind to the compiled variants in the owning .so.
#pragma GCC visibility push(hidden)
// __TRITON_AOT_GENERATE_BEGIN__ SELECTOR_PROTO
// __TRITON_AOT_GENERATE_END__ SELECTOR_PROTO
#pragma GCC visibility pop

} // namespace aot
} // namespace triton
