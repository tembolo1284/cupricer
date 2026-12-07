#include "qmc/detail/host_clock.hpp"
#include "qmc/paths.hpp"
#include "qmc/detail/path_sample.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/cuda_check.hpp"

#include <curand_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qmc {
namespace {

using detail::Moments;

struct DeviceNormal {
    curandStatePhilox4_32_10_t state;

    __device__ double operator()() {
        return curand_normal_double(&state);
    }
};

__device__ Moments path_warp(Moments x) {
    const unsigned lane = threadIdx.x & 31u;

    for (unsigned d = 16; d; d >>= 1) {
        Moments b;

        b.count = __shfl_down_sync(0xffffffffu, x.count, d);
        b.mean = __shfl_down_sync(0xffffffffu, x.mean, d);
        b.m2 = __shfl_down_sync(0xffffffffu, x.m2, d);

        if (lane + d < 32) {
            x.merge(b);
        }
    }

    return x;
}

template<bool Warp>
__global__ __launch_bounds__(1024) void path_kernel(
    Contract contract,
    std::size_t observations,
    unsigned long long seed,
    bool antithetic,
    double control_mean,
    Moments* output
) {
    const unsigned tid = threadIdx.x;

    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;

    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    DeviceNormal normal;
    curand_init(seed, gid, 0, &normal.state);

    Moments x;

    for (std::size_t i = gid; i < observations; i += stride) {
        x.add(detail::sample(
            contract,
            antithetic,
            control_mean,
            normal
        ));
    }

    __shared__ unsigned long long counts[Warp ? 32 : 1024];
    __shared__ double means[Warp ? 32 : 1024];
    __shared__ double m2s[Warp ? 32 : 1024];

    if constexpr (Warp) {
        x = path_warp(x);

        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5;

        if (lane == 0) {
            counts[warp] = x.count;
            means[warp] = x.mean;
            m2s[warp] = x.m2;
        }

        __syncthreads();

        if (warp == 0) {
            Moments y;

            if (lane < blockDim.x / 32) {
                y = {counts[lane], means[lane], m2s[lane]};
            }

            y = path_warp(y);

            if (lane == 0) {
                output[blockIdx.x] = y;
            }
        }
    } else {
        counts[tid] = x.count;
        means[tid] = x.mean;
        m2s[tid] = x.m2;

        __syncthreads();

        for (unsigned d = blockDim.x / 2; d; d >>= 1) {
            if (tid < d) {
                Moments y{counts[tid], means[tid], m2s[tid]};

                y.merge({
                    counts[tid + d],
                    means[tid + d],
                    m2s[tid + d]
                });

                counts[tid] = y.count;
                means[tid] = y.mean;
                m2s[tid] = y.m2;
            }

            __syncthreads();
        }

        if (tid == 0) {
            output[blockIdx.x] = {counts[0], means[0], m2s[0]};
        }
    }
}

} // namespace

struct GpuWorkspace::Impl {
    int device{};
    cudaDeviceProp properties{};

    Moments* device_partials{};
    std::vector<Moments> host;
    std::size_t capacity{};

    cudaEvent_t start{};
    cudaEvent_t stop{};

    explicit Impl(unsigned initial) {
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        reserve(std::max(1u, initial));
    }

    void reserve(std::size_t n) {
        if (n <= capacity) {
            return;
        }

        host.resize(n);

        Moments* fresh{};
        CUDA_CHECK(cudaMalloc(&fresh, n * sizeof(Moments)));

        if (device_partials) {
            CUDA_CHECK(cudaFree(device_partials));
        }

        device_partials = fresh;
        capacity = n;
    }

    ~Impl() {
        // Device pointers and events belong to the construction device.
        int previous{};
        CUDA_CHECK(cudaGetDevice(&previous));

        if (previous != device) {
            CUDA_CHECK(cudaSetDevice(device));
        }

        CUDA_CHECK(cudaFree(device_partials));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        if (previous != device) {
            CUDA_CHECK(cudaSetDevice(previous));
        }
    }

    template<bool Warp>
    PriceResult run(const Contract& c, const MCConfig& cfg) {
        const auto begin = qmc::detail::HostClock::now();

        int current{};
        CUDA_CHECK(cudaGetDevice(&current));

        if (current != device) {
            throw std::logic_error(
                "workspace used on a different CUDA device"
            );
        }

        int active{};

        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active,
            path_kernel<Warp>,
            static_cast<int>(cfg.threads_per_block),
            0
        ));

        if (active == 0) {
            return {false, {}, Error::InvalidBlockSize};
        }

        const auto n =
            cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

        const auto needed =
            1 + (n - 1) / cfg.threads_per_block;

        const auto requested =
            cfg.blocks
                ? cfg.blocks
                : static_cast<unsigned>(
                    active * properties.multiProcessorCount
                  );

        const auto blocks = static_cast<unsigned>(std::min({
            needed,
            static_cast<std::size_t>(requested),
            static_cast<std::size_t>(properties.maxGridSize[0])
        }));

        reserve(blocks);

        const double control_mean =
            c.geometric_control
                ? geometric_asian_price(c.option, c.steps)
                : 0;

        CUDA_CHECK(cudaEventRecord(start));

        path_kernel<Warp><<<blocks, cfg.threads_per_block>>>(
            c,
            n,
            cfg.seed,
            cfg.antithetic,
            control_mean,
            device_partials
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float kernel_ms{};
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

        CUDA_CHECK(cudaMemcpy(
            host.data(),
            device_partials,
            blocks * sizeof(Moments),
            cudaMemcpyDeviceToHost
        ));

        Moments total;

        for (unsigned i = 0; i < blocks; ++i) {
            total.merge(host[i]);
        }

        const double se = total.standard_error();

        if (!std::isfinite(total.mean) ||
            !std::isfinite(total.m2) ||
            !std::isfinite(se)) {
            return {false, {}, Error::NumericalFailure};
        }

        const double ms =
            std::chrono::duration<double, std::milli>(
                qmc::detail::HostClock::now() - begin
            ).count();

        return {
            true,
            {
                total.mean,
                se,
                cfg.n_paths,
                kernel_ms,
                n,
                ms,
                blocks
            },
            {}
        };
    }
};

GpuWorkspace::GpuWorkspace(unsigned capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

GpuWorkspace::~GpuWorkspace() = default;

PriceResult GpuWorkspace::price(
    const Contract& c,
    const MCConfig& cfg
) {
    Error error{};

    if (!validate_contract(c, cfg, error)) {
        return {false, {}, error};
    }

    return cfg.reduction == Reduction::Warp
        ? impl_->run<true>(c, cfg)
        : impl_->run<false>(c, cfg);
}

} // namespace qmc
