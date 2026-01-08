// logz_fwd_op.cc
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

using namespace tensorflow;

// 1) REGISTER OP with T, N, C, NZ as attributes
REGISTER_OP("LogZFwd")
    .Attr("T: int")
    .Attr("N: int")
    .Attr("C: int")
    .Attr("NZ: int")
    .Input("ms: float32")        // [T, N, C, NZ]
    .Input("idx: int32")         // [C, NZ]
    .Output("state: float32")    // [N, C]
    .Output("ms_grad: float32");  // [T, N, C, NZ]

// Forward-declare the GPU launcher
void LaunchLogZFwdKernel(const float* ms,
                         const int32* idx,
                         int T, int N, int C, int NZ,
                         float* state,
                         float* ms_grad,
                         const Eigen::GpuDevice& d);

class LogZFwdOp : public OpKernel {
 public:
  explicit LogZFwdOp(OpKernelConstruction* ctx) : OpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("T", &T_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("N", &N_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("C", &C_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("NZ", &NZ_));
  }

  void Compute(OpKernelContext* ctx) override {
    const Tensor& ms_t  = ctx->input(0);
    const Tensor& idx_t = ctx->input(1);
    OP_REQUIRES(
        ctx, ms_t.dims() == 4 && ms_t.dim_size(0) == T_ &&
                    ms_t.dim_size(1) == N_ &&
                    ms_t.dim_size(2) == C_ &&
                    ms_t.dim_size(3) == NZ_,
        errors::InvalidArgument(
            "ms must be [T,N,C,NZ] matching the OpAttrs"));
    OP_REQUIRES(
        ctx, idx_t.dims() == 2 &&
                    idx_t.dim_size(0) == C_ &&
                    idx_t.dim_size(1) == NZ_,
        errors::InvalidArgument(
            "idx must be [C,NZ]"));

    // Allocate outputs
    Tensor* state_t;
    OP_REQUIRES_OK(
        ctx, ctx->allocate_output(0, TensorShape({N_, C_}), &state_t));
    Tensor* ms_grad_t;
    OP_REQUIRES_OK(
        ctx,
        ctx->allocate_output(1, TensorShape({T_, N_, C_, NZ_}), &ms_grad_t));

    auto& d = ctx->eigen_gpu_device();
    const float* ms_ptr = ms_t.flat<float>().data();
    const int32* idx_ptr = idx_t.flat<int32>().data();
    float* state_ptr = state_t->flat<float>().data();
    float* ms_grad_ptr = ms_grad_t->flat<float>().data();

    LaunchLogZFwdKernel(
        ms_ptr, idx_ptr,
        T_, N_, C_, NZ_,
        state_ptr, ms_grad_ptr,
        d);
  }

 private:
  int T_, N_, C_, NZ_;
};

REGISTER_KERNEL_BUILDER(
    Name("LogZFwd").Device(DEVICE_GPU),
    LogZFwdOp);

