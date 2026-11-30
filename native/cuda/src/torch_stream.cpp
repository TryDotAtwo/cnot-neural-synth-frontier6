#include "cnot103/cnot_cuda.h"
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#if defined(__linux__)
#include <torch/csrc/cuda/nccl.h>
#endif

extern "C" std::int32_t cnot103_cuda_exchange_device(
    std::int32_t device_index, std::int32_t* previous) {
    if (device_index < 0 || !previous) return 1;
    int current;
    if (cudaGetDevice(&current) != cudaSuccess) return 2;
    if (current != device_index && cudaSetDevice(device_index) != cudaSuccess) return 2;
    *previous = current;
    return 0;
}

extern "C" std::int32_t cnot103_cuda_current_stream(
    std::int32_t device_index,
    void** stream) {
    if (device_index < 0 || stream == nullptr) {
        return 1;
    }

    try {
        *stream = c10::cuda::getCurrentCUDAStream(device_index).stream();
        return 0;
    } catch (...) {
        return 2;
    }
}

#if defined(__linux__)
// tch uses a pointer to an at::Tensor as its opaque tensor handle. The ordered
// buffers use PyTorch's current per-device streams, like the feature kernels.
extern "C" std::int32_t cnot103_cuda_nccl(
    const void* const* handles, std::size_t count, std::int32_t reduce) {
    if (handles == nullptr || count < 2 || count > 8) return 1;
    try {
        std::vector<at::Tensor> tensors;
        tensors.reserve(count);
        for (std::size_t rank = 0; rank < count; ++rank) {
            if (handles[rank] == nullptr) return 1;
            tensors.push_back(*static_cast<const at::Tensor*>(handles[rank]));
        }
        if (reduce) {
            torch::cuda::nccl::reduce(tensors);
        } else {
            torch::cuda::nccl::broadcast(tensors);
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
#endif
