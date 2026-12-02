// Adapted from the original expert_h2d_kernels.cu.
// This kernel uses the SiLU branch of fused_gate_up_activation_kernel and apply_hidden.
// Distributed under the repository's Apache-2.0 license.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

namespace {

using bf16 = c10::BFloat16;
constexpr int kThreads = 256;

__global__ void fused_gate_up_kernel(
    const bf16* packed, bf16* output, int64_t total, int64_t width) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += stride) {
    const int64_t row = index / width;
    const int64_t column = index % width;
    const int64_t offset = row * 2 * width + column;
    const float gate = static_cast<float>(packed[offset]);
    const float up = static_cast<float>(packed[offset + width]);
    // Eager BF16 SiLU stores a rounded BF16 result before multiplication.
    const bf16 activated = static_cast<bf16>(gate / (1.0f + expf(-gate)));
    output[index] = static_cast<bf16>(static_cast<float>(activated) * up);
  }
}

at::Tensor fused_gate_up(const at::Tensor& packed) {
  TORCH_CHECK(packed.is_cuda(), "packed gate/up must be a CUDA tensor");
  TORCH_CHECK(packed.scalar_type() == at::kBFloat16, "packed gate/up must use BF16");
  TORCH_CHECK(packed.dim() == 2, "packed gate/up must have shape [tokens, 2*intermediate]");
  TORCH_CHECK(packed.size(1) % 2 == 0, "packed gate/up width must be even");
  TORCH_CHECK(packed.is_contiguous(), "packed gate/up must be contiguous");
  const c10::cuda::CUDAGuard guard(packed.device());
  const int64_t width = packed.size(1) / 2;
  auto output = at::empty({packed.size(0), width}, packed.options());
  const int64_t total = output.numel();
  if (total == 0) {
    return output;
  }
  const int64_t needed = (total + kThreads - 1) / kThreads;
  const int blocks = static_cast<int>(needed < 4096 ? needed : 4096);
  fused_gate_up_kernel<<<blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<bf16>(), output.data_ptr<bf16>(), total, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fused_gate_up", &fused_gate_up,
             "BF16 SiLU(gate) * up with eager intermediate rounding (CUDA)");
}
