#include "qmc/detail/cup_stencil.hpp"
#include "qmc/detail/device_moments.cuh"

#include <algorithm>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <new>
#include <vector>

namespace qmc::cup_detail {
namespace {

struct Buffer {
    int device;
    cup_stencil_v1* requests{};
    qmc::detail::Moments* partials{};
};

int32_t check(cudaError_t s, cup_error* e) noexcept {
    return s == cudaSuccess
        ? CUP_OK
        : error(e, CUP_CUDA_FAILURE, cudaGetErrorString(s));
}

__global__ __launch_bounds__(128)
void kernel(
    const cup_stencil_v1* requests,
    cup_mc_config_v1 cfg,
    qmc::detail::Moments* output
) {
    const auto& s = requests[blockIdx.y];
    qmc::detail::Moments stats;
    const uint64_t n = cfg.payoff_paths / (cfg.antithetic ? 2 : 1);

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 128 + threadIdx.x;
         i < n;
         i += static_cast<uint64_t>(gridDim.x) * 128) {
        double z = 0;
        if (stochastic(s)) {
            curandStatePhilox4_32_10_t rng;
            curand_init(cfg.seed, i, 0, &rng);
            z = curand_normal_double(&rng);
        }
        stats.add(stencil_sample(s, z, cfg.antithetic != 0));
    }

    qmc::detail::write_moments<false>(
        stats, output, blockIdx.y * gridDim.x + blockIdx.x
    );
}
} // namespace

int32_t stencil_gpu_create(
    int device,
    void** output,
    cup_error* e
) noexcept {
    *output = nullptr;
    auto status = cudaSetDevice(device);
    if (status != cudaSuccess)
        return check(status, e);

    auto* b = new (std::nothrow) Buffer{device};
    if (!b)
        return error(e, CUP_OUT_OF_MEMORY, "stencil workspace allocation failed");

    status = cudaMalloc(
        reinterpret_cast<void**>(&b->requests),
        CUP_MAX_BATCH * sizeof(cup_stencil_v1)
    );
    if (status == cudaSuccess) {
        status = cudaMalloc(
            reinterpret_cast<void**>(&b->partials),
            CUP_MAX_BATCH * 64 * sizeof(qmc::detail::Moments)
        );
    }

    if (status != cudaSuccess) {
        const auto result = check(status, e);
        stencil_gpu_destroy(b);
        return result;
    }

    *output = b;
    return CUP_OK;
}

int32_t stencil_gpu_destroy(void* ptr) noexcept {
    if (!ptr)
        return CUP_OK;

    auto* b = static_cast<Buffer*>(ptr);
    auto status = cudaSetDevice(b->device);

    if (status == cudaSuccess) {
        const auto a = cudaFree(b->requests);
        const auto c = cudaFree(b->partials);
        status = a != cudaSuccess ? a : c;
    }

    delete b;
    return status == cudaSuccess ? CUP_OK : CUP_CUDA_FAILURE;
}

int32_t stencil_gpu_evaluate(
    void* ptr,
    const cup_stencil_v1* requests,
    uint32_t count,
    const cup_mc_config_v1& cfg,
    qmc::detail::Moments* output,
    cup_error* e
) {
    auto& b = *static_cast<Buffer*>(ptr);
    const uint64_t n = cfg.payoff_paths / (cfg.antithetic ? 2 : 1);
    const unsigned blocks =
        static_cast<unsigned>(std::min<uint64_t>(64, (n + 127) / 128));

    std::vector<qmc::detail::Moments> host(count * blocks);

    auto status = cudaSetDevice(b.device);
    if (status != cudaSuccess)
        return check(status, e);

    status = cudaMemcpy(
        b.requests, requests, count * sizeof(*requests),
        cudaMemcpyHostToDevice
    );
    if (status != cudaSuccess)
        return check(status, e);

    kernel<<<dim3(blocks, count), 128>>>(b.requests, cfg, b.partials);

    status = cudaGetLastError();
    if (status != cudaSuccess)
        return check(status, e);

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess)
        return check(status, e);

    status = cudaMemcpy(
        host.data(), b.partials, host.size() * sizeof(host[0]),
        cudaMemcpyDeviceToHost
    );
    if (status != cudaSuccess)
        return check(status, e);

    for (unsigned k = 0; k < count; ++k) {
        for (unsigned j = 0; j < blocks; ++j)
            output[k].merge(host[k * blocks + j]);
    }

    return CUP_OK;
}
} // namespace qmc::cup_detail
