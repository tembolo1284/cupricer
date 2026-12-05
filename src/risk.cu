#include "qmc/risk.hpp"
#include "qmc/detail/risk_sample.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/cuda_check.hpp"

#include <curand_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace qmc {
namespace {

using detail::Moments;

struct Normal {
    curandStatePhilox4_32_10_t state;

    __device__ double operator()() {
        return curand_normal_double(&state);
    }
};

__device__ Moments warp_sum(Moments x) {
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
__global__ __launch_bounds__(256) void risk_kernel(
    const Position* positions,
    const detail::PreparedRisk* prepared,
    unsigned count,
    std::size_t observations,
    unsigned long long seed,
    bool antithetic,
    Moments* output
) {
    const unsigned tid = threadIdx.x;
    const unsigned item = blockIdx.y;

    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    Normal normal;
    curand_init(seed, gid, 0, &normal.state);

    Moments x;

    for (std::size_t i = gid; i < observations; i += stride) {
        if (item < count) {
            x.add(detail::risk_sample(
                positions[item].contract,
                antithetic,
                prepared[item],
                normal
            ));
        } else {
            const Normal initial = normal;
            double total = 0;

            for (unsigned j = 0; j < count; ++j) {
                Normal replay = initial;

                total += positions[j].quantity *
                    detail::risk_sample(
                        positions[j].contract,
                        antithetic,
                        prepared[j],
                        replay
                    );

                if (j == 0) {
                    normal = replay;
                }
            }

            x.add(total);
        }
    }

    __shared__ unsigned long long counts[Warp ? 32 : 256];
    __shared__ double means[Warp ? 32 : 256];
    __shared__ double m2s[Warp ? 32 : 256];

    const std::size_t out =
        static_cast<std::size_t>(item) * gridDim.x + blockIdx.x;

    if constexpr (Warp) {
        x = warp_sum(x);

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

            y = warp_sum(y);

            if (lane == 0) {
                output[out] = y;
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
            output[out] = {counts[0], means[0], m2s[0]};
        }
    }
}

} // namespace

struct RiskWorkspace::Impl {
    int device{};
    cudaDeviceProp properties{};

    Moments* partials{};
    Position* positions{};
    detail::PreparedRisk* prepared{};

    std::size_t record_capacity{};
    std::size_t item_capacity{};

    std::vector<Moments> host;

    cudaEvent_t start{};
    cudaEvent_t stop{};

    explicit Impl(unsigned capacity) {
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        reserve_records(std::max(1u, capacity));
    }

    void reserve_records(std::size_t n) {
        if (n <= record_capacity) {
            return;
        }

        host.resize(n);

        Moments* fresh{};
        CUDA_CHECK(cudaMalloc(&fresh, n * sizeof(Moments)));

        if (partials) {
            CUDA_CHECK(cudaFree(partials));
        }

        partials = fresh;
        record_capacity = n;
    }

    void reserve_items(std::size_t n) {
        if (n <= item_capacity) {
            return;
        }

        Position* p{};
        detail::PreparedRisk* e{};

        CUDA_CHECK(cudaMalloc(&p, n * sizeof(Position)));
        CUDA_CHECK(cudaMalloc(
            &e,
            n * sizeof(detail::PreparedRisk)
        ));

        if (positions) {
            CUDA_CHECK(cudaFree(positions));
        }

        if (prepared) {
            CUDA_CHECK(cudaFree(prepared));
        }

        positions = p;
        prepared = e;
        item_capacity = n;
    }

    ~Impl() {
        int previous{};
        CUDA_CHECK(cudaGetDevice(&previous));

        if (previous != device) {
            CUDA_CHECK(cudaSetDevice(device));
        }

        CUDA_CHECK(cudaFree(partials));

        if (positions) {
            CUDA_CHECK(cudaFree(positions));
        }

        if (prepared) {
            CUDA_CHECK(cudaFree(prepared));
        }

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        if (previous != device) {
            CUDA_CHECK(cudaSetDevice(previous));
        }
    }

    template<bool Warp>
    BatchResult run(
        std::span<const Position> input,
        const MCConfig& cfg,
        const Evaluation& evaluation,
        bool aggregate
    ) {
        const auto begin = std::chrono::steady_clock::now();

        int current{};
        CUDA_CHECK(cudaGetDevice(&current));

        if (current != device) {
            throw std::logic_error(
                "risk workspace used on another device"
            );
        }

        const unsigned count =
            static_cast<unsigned>(input.size());

        const unsigned items = count + (aggregate ? 1 : 0);

        int active{};

        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active,
            risk_kernel<Warp>,
            static_cast<int>(cfg.threads_per_block),
            0
        ));

        if (active == 0) {
            BatchResult r;
            r.error = Error::InvalidBlockSize;
            return r;
        }

        const auto n =
            cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

        const auto requested =
            cfg.blocks
                ? cfg.blocks
                : static_cast<unsigned>(
                    active * properties.multiProcessorCount
                  );

        const unsigned blocks =
            static_cast<unsigned>(std::min({
                1 + (n - 1) / cfg.threads_per_block,
                static_cast<std::size_t>(requested),
                static_cast<std::size_t>(
                    properties.maxGridSize[0]
                )
            }));

        reserve_records(
            static_cast<std::size_t>(blocks) * items
        );

        reserve_items(count);

        std::vector<detail::PreparedRisk> contexts;

        for (const auto& p : input) {
            contexts.push_back(
                detail::prepare_risk(p.contract, evaluation)
            );
        }

        CUDA_CHECK(cudaMemcpy(
            positions,
            input.data(),
            count * sizeof(Position),
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMemcpy(
            prepared,
            contexts.data(),
            count * sizeof(detail::PreparedRisk),
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaEventRecord(start));

        risk_kernel<Warp><<<
            dim3(blocks, items),
            cfg.threads_per_block
        >>>(
            positions,
            prepared,
            count,
            n,
            cfg.seed,
            cfg.antithetic,
            partials
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms{};
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        CUDA_CHECK(cudaMemcpy(
            host.data(),
            partials,
            static_cast<std::size_t>(blocks) *
                items * sizeof(Moments),
            cudaMemcpyDeviceToHost
        ));

        BatchResult result;
        result.contracts.resize(count);
        result.has_portfolio = aggregate;

        for (unsigned j = 0; j < items; ++j) {
            Moments m;

            for (unsigned b = 0; b < blocks; ++b) {
                m.merge(
                    host[static_cast<std::size_t>(j) * blocks + b]
                );
            }

            const Estimate x{m.mean, m.standard_error()};

            if (!std::isfinite(x.value) ||
                !std::isfinite(x.std_error) ||
                !std::isfinite(m.m2)) {
                result.error = Error::NumericalFailure;
                return result;
            }

            if (j < count) {
                result.contracts[j] = x;
            } else {
                result.portfolio = x;
            }
        }

        result.ok = true;
        result.n_observations = n;
        result.kernel_ms = ms;

        result.total_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin
            ).count();

        return result;
    }
};

RiskWorkspace::RiskWorkspace(unsigned capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

RiskWorkspace::~RiskWorkspace() = default;

BatchResult RiskWorkspace::batch(
    std::span<const Position> p,
    const MCConfig& cfg,
    const Evaluation& e,
    bool aggregate
) {
    Error error{};

    if (!detail::validate_batch(p, cfg, e, aggregate, error)) {
        BatchResult r;
        r.error = error;
        return r;
    }

    return cfg.reduction == Reduction::Warp
        ? impl_->run<true>(p, cfg, e, aggregate)
        : impl_->run<false>(p, cfg, e, aggregate);
}

RiskResult RiskWorkspace::estimate(
    const Contract& c,
    const MCConfig& cfg,
    const Evaluation& e
) {
    const Position p{c, 1};

    return detail::first_result(batch(
        std::span<const Position>(&p, 1),
        cfg,
        e
    ));
}

} // namespace qmc
