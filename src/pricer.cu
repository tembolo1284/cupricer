#include "qmc/detail/host_clock.hpp"
#include "qmc/detail/mc_launch.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/cuda_check.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <type_traits>
#include <vector>

#include <curand_kernel.h>

namespace qmc::detail {

__device__ Moments warp_reduce(Moments x) {
    const unsigned lane = threadIdx.x & 31u;

    for (unsigned offset = 16; offset != 0; offset >>= 1) {
        Moments b;

        b.count = __shfl_down_sync(0xffffffffu, x.count, offset);
        b.mean = __shfl_down_sync(0xffffffffu, x.mean, offset);
        b.m2 = __shfl_down_sync(0xffffffffu, x.m2, offset);

        if (lane + offset < 32) {
            x.merge(b);
        }
    }

    return x;
}

template<class Real, bool Warp>
__global__ __launch_bounds__(1024) void simulate(
    OptionSpec opt,
    std::size_t observations,
    unsigned long long seed,
    bool antithetic,
    Moments* output
) {
    const unsigned tid = threadIdx.x;

    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    curandStatePhilox4_32_10_t rng;
    curand_init(seed, gid, 0, &rng);

    const Real spot = static_cast<Real>(opt.spot);
    const Real strike = static_cast<Real>(opt.strike);

    const Real drift = static_cast<Real>(
        (opt.rate - 0.5 * opt.vol * opt.vol) * opt.maturity
    );

    const Real diffusion =
        static_cast<Real>(opt.vol * sqrt(opt.maturity));

    const Real sign =
        opt.type == OptionType::Call ? Real(1) : Real(-1);

    const double discount = exp(-opt.rate * opt.maturity);

    Moments local;

    for (std::size_t i = gid; i < observations; i += stride) {
        Real z;

        if constexpr (std::is_same_v<Real, float>) {
            z = curand_normal(&rng);
        } else {
            z = curand_normal_double(&rng);
        }

        Real terminal;

        if constexpr (std::is_same_v<Real, float>) {
            terminal = spot * expf(drift + diffusion * z);
        } else {
            terminal = spot * exp(drift + diffusion * z);
        }

        const Real raw = sign * (terminal - strike);

        double payoff =
            static_cast<double>(raw > Real(0) ? raw : Real(0));

        if (antithetic) {
            if constexpr (std::is_same_v<Real, float>) {
                terminal = spot * expf(drift - diffusion * z);
            } else {
                terminal = spot * exp(drift - diffusion * z);
            }

            const Real other = sign * (terminal - strike);

            payoff = 0.5 * (
                payoff +
                static_cast<double>(other > Real(0) ? other : Real(0))
            );
        }

        local.add(discount * payoff);
    }

    // POD shared arrays avoid dynamic initialization of shared objects.
    __shared__ unsigned long long counts[Warp ? 32 : 1024];
    __shared__ double means[Warp ? 32 : 1024];
    __shared__ double m2s[Warp ? 32 : 1024];

    if constexpr (Warp) {
        local = warp_reduce(local);

        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5;

        if (lane == 0) {
            counts[warp] = local.count;
            means[warp] = local.mean;
            m2s[warp] = local.m2;
        }

        __syncthreads();

        if (warp == 0) {
            Moments x;

            if (lane < blockDim.x / 32) {
                x = {counts[lane], means[lane], m2s[lane]};
            }

            x = warp_reduce(x);

            if (lane == 0) {
                output[blockIdx.x] = x;
            }
        }
    } else {
        counts[tid] = local.count;
        means[tid] = local.mean;
        m2s[tid] = local.m2;

        __syncthreads();

        for (unsigned offset = blockDim.x / 2;
             offset != 0;
             offset >>= 1) {
            if (tid < offset) {
                Moments a{counts[tid], means[tid], m2s[tid]};

                a.merge({
                    counts[tid + offset],
                    means[tid + offset],
                    m2s[tid + offset]
                });

                counts[tid] = a.count;
                means[tid] = a.mean;
                m2s[tid] = a.m2;
            }

            __syncthreads();
        }

        if (tid == 0) {
            output[blockIdx.x] = {counts[0], means[0], m2s[0]};
        }
    }
}

template<class Real, bool Warp>
MCResult run(const OptionSpec& opt, const MCConfig& cfg) {
    const auto begin = qmc::detail::HostClock::now();

    int device{};
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    const std::size_t observations =
        cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

    unsigned blocks = cfg.blocks;

    if (blocks == 0) {
        int active{};

        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active,
            simulate<Real, Warp>,
            static_cast<int>(cfg.threads_per_block),
            0
        ));

        blocks = static_cast<unsigned>(
            std::max(active, 1) * properties.multiProcessorCount
        );
    }

    const std::size_t needed =
        1 + (observations - 1) / cfg.threads_per_block;

    blocks = static_cast<unsigned>(std::min({
        static_cast<std::size_t>(blocks),
        needed,
        static_cast<std::size_t>(properties.maxGridSize[0])
    }));

    Moments* partials{};
    CUDA_CHECK(cudaMalloc(&partials, blocks * sizeof(Moments)));

    std::vector<Moments> host(blocks);

    cudaEvent_t start{};
    cudaEvent_t stop{};

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    simulate<Real, Warp><<<blocks, cfg.threads_per_block>>>(
        opt,
        observations,
        cfg.seed,
        cfg.antithetic,
        partials
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds{};
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    CUDA_CHECK(cudaMemcpy(
        host.data(),
        partials,
        blocks * sizeof(Moments),
        cudaMemcpyDeviceToHost
    ));

    Moments total;

    // Fixed merge order for a fixed launch geometry.
    for (const auto& x : host) {
        total.merge(x);
    }

    CUDA_CHECK(cudaFree(partials));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    const double elapsed = std::chrono::duration<double, std::milli>(
        qmc::detail::HostClock::now() - begin
    ).count();

    return {
        total.mean,
        total.standard_error(),
        cfg.n_paths,
        milliseconds,
        observations,
        elapsed,
        blocks
    };
}

MCResult launch_european_mc(const OptionSpec& opt, const MCConfig& cfg) {
    if (cfg.precision == Precision::Float) {
        if (cfg.reduction == Reduction::Warp) {
            return run<float, true>(opt, cfg);
        }

        return run<float, false>(opt, cfg);
    }

    if (cfg.reduction == Reduction::Warp) {
        return run<double, true>(opt, cfg);
    }

    return run<double, false>(opt, cfg);
}

} // namespace qmc::detail
