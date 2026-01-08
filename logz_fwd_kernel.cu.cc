// logz_fwd_kernels.cu.cc
#if GOOGLE_CUDA
#define EIGEN_USE_GPU
#include "unsupported/Eigen/CXX11/Tensor"
#include "tensorflow/core/util/gpu_launch_config.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"    // <-- for GpuLaunchKernel
#include <cuda_runtime.h>
#include <cmath>

using namespace tensorflow;

// ------------------------------------------------------------------
// Single‐kernel: one block per n, one thread per c.
// Shared memory holds two C‐length buffers (cur & next) for that n.
// Loops t=0..T-1 exactly as in Python, including gather via idx.
// ------------------------------------------------------------------
template <typename Tidx>
__global__ void LogZFwdKernel(const float* __restrict__ ms,   // [T*N*C*NZ]
                              const Tidx* __restrict__ idx,   // [C*NZ]
                              int T, int N, int C, int NZ,
                              float* __restrict__ state,      // [N*C]
                              float* __restrict__ ms_grad)    // [T*N*C*NZ]
{
  extern __shared__ float shared[];      // size = 2 * C
  float* cur  = shared;
  float* next = shared + C;

  const int n = blockIdx.x;
  const int c = threadIdx.x;
  if (c >= C) return;

  // 1) Initialize cur[c]=0.0
  cur[c] = 0.0f;
  __syncthreads();

  // 2) Loop over timesteps, exactly Python style
  for (int t = 0; t < T; ++t) {
    int base = ((t * N + n) * C + c) * NZ;
    int idx_base = c * NZ;

    // 2a) gather + add → s_vals + track max
    float best = -1e30f;
    // small per-thread stack array
    float s_vals[/*NZ max*/16];  // ensure NZ ≤ 16 or adjust
    #pragma unroll
    for (int z = 0; z < NZ; ++z) {
      float prev = cur[ idx[idx_base + z] ];
      float v    = prev + ms[base + z];
      s_vals[z]  = v;
      if (v > best) best = v;
    }

    // 2b) write out ms_grad
    #pragma unroll
    for (int z = 0; z < NZ; ++z) {
      ms_grad[base + z] = s_vals[z];
    }

    // 2c) log-sum-exp → next[c]
    float sum = 0.0f;
    #pragma unroll
    for (int z = 0; z < NZ; ++z) {
      sum += expf(s_vals[z] - best);
    }
    next[c] = best + logf(sum);

    // 2d) swap cur & next for the next iteration
    __syncthreads();
    cur[c]  = next[c];
    __syncthreads();
  }

  // 3) write final state[n,c]
  state[n * C + c] = cur[c];
}

void LaunchLogZFwdKernel(const float* ms,
                         const int32* idx,
                         int T, int N, int C, int NZ,
                         float* state,
                         float* ms_grad,
                         const Eigen::GpuDevice& d) {
  const int threads = C;
  const int blocks  = N;
  // shared mem = 2 * C * sizeof(float)
  size_t shmem = 2 * C * sizeof(float);

  TF_CHECK_OK(
    GpuLaunchKernel(
      LogZFwdKernel<int32>,
      blocks, threads, shmem, d.stream(),
      ms, idx, T, N, C, NZ, state, ms_grad
    )
  );
  //cudaDeviceSynchronize();
}
#endif  // GOOGLE_CUDA
