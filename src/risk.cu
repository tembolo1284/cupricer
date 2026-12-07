#include "qmc/detail/host_clock.hpp"
#include "qmc/risk.hpp"
#include "qmc/detail/risk_sample.hpp"
#include "qmc/detail/european_risk.hpp"
#include "qmc/detail/device_moments.cuh"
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

// Generic reference kernel, also used for mixed models and products.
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

    const std::size_t out =
        static_cast<std::size_t>(item) * gridDim.x + blockIdx.x;

    detail::write_moments<Warp>(x, output, out);
}

// Metric specialization removes runtime estimator selection.
// The portfolio row shares each observation's scenarios across positions.
template<Metric M, bool Warp>
__global__ __launch_bounds__(256) void european_risk_kernel(
    const Position* positions,
    unsigned count,
    detail::EuropeanModel model,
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

    Moments total;

    for (std::size_t i = gid; i < observations; i += stride) {
        const auto draw =
            detail::european_draw<M>(model, antithetic, normal);

        double value = 0;

        if (item < count) {
            value = detail::european_value<M>(
                positions[item],
                model,
                draw,
                antithetic
            );
        } else {
            for (unsigned j = 0; j < count; ++j) {
                value += positions[j].quantity *
                    detail::european_value<M>(
                        positions[j],
                        model,
                        draw,
                        antithetic
                    );
            }
        }

        total.add(value);
    }

    const std::size_t out =
        static_cast<std::size_t>(item) * gridDim.x + blockIdx.x;

    detail::write_moments<Warp>(total, output, out);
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

    template<
        bool Warp,
        Metric M = Metric::Price,
        bool Fast = false
    >
    BatchResult run(
        std::span<const Position> input,
        const MCConfig& cfg,
        const Evaluation& evaluation,
        bool aggregate
    ) {
        const auto begin = qmc::detail::HostClock::now();

        int current{};
        CUDA_CHECK(cudaGetDevice(&current));

        if (current != device) {
            throw std::logic_error(
                "risk workspace used on another device"
            );
        }

        const unsigned count =
            static_cast<unsigned>(input.size());

        const unsigned items =
            count + (aggregate ? 1 : 0);

        int active{};

        if constexpr (Fast) {
            CUDA_CHECK(
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &active,
                    european_risk_kernel<M, Warp>,
                    static_cast<int>(cfg.threads_per_block),
                    0
                )
            );
        } else {
            CUDA_CHECK(
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &active,
                    risk_kernel<Warp>,
                    static_cast<int>(cfg.threads_per_block),
                    0
                )
            );
        }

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

        [[maybe_unused]] const auto model =
            detail::european_model(
                input.front().contract.option,
                evaluation
            );

        CUDA_CHECK(cudaEventRecord(start));

        if constexpr (Fast) {
            european_risk_kernel<M, Warp><<<
                dim3(blocks, items),
                cfg.threads_per_block
            >>>(
                positions,
                count,
                model,
                n,
                cfg.seed,
                cfg.antithetic,
                partials
            );
        } else {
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
        }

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
                    host[
                        static_cast<std::size_t>(j) * blocks + b
                    ]
                );
            }

            const Estimate x{
                m.mean,
                m.standard_error()
            };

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
                qmc::detail::HostClock::now() - begin
            ).count();

        return result;
    }

    template<Metric M>
    BatchResult fast(
        std::span<const Position> p,
        const MCConfig& cfg,
        const Evaluation& e,
        bool aggregate
    ) {
        return cfg.reduction == Reduction::Warp
            ? run<true, M, true>(p, cfg, e, aggregate)
            : run<false, M, true>(p, cfg, e, aggregate);
    }
};

RiskWorkspace::RiskWorkspace(unsigned capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

RiskWorkspace::~RiskWorkspace() = default;

BatchResult RiskWorkspace::batch(
    std::span<const Position> p,
    const MCConfig& cfg,
    const Evaluation& e,
    bool aggregate,
    bool optimize
) {
    Error error{};

    if (!detail::validate_batch(
            p,
            cfg,
            e,
            aggregate,
            error)) {
        BatchResult r;
        r.error = error;
        return r;
    }

    if (optimize && detail::shared_european_model(p)) {
        switch (e.metric) {
            case Metric::Price:
                return impl_->fast<Metric::Price>(
                    p, cfg, e, aggregate
                );

            case Metric::FDDelta:
                return impl_->fast<Metric::FDDelta>(
                    p, cfg, e, aggregate
                );

            case Metric::FDGamma:
                return impl_->fast<Metric::FDGamma>(
                    p, cfg, e, aggregate
                );

            case Metric::FDVega:
                return impl_->fast<Metric::FDVega>(
                    p, cfg, e, aggregate
                );

            case Metric::PathwiseDelta:
                return impl_->fast<Metric::PathwiseDelta>(
                    p, cfg, e, aggregate
                );

            case Metric::PathwiseVega:
                return impl_->fast<Metric::PathwiseVega>(
                    p, cfg, e, aggregate
                );

            case Metric::LRDelta:
                return impl_->fast<Metric::LRDelta>(
                    p, cfg, e, aggregate
                );
        }
    }

    return cfg.reduction == Reduction::Warp
        ? impl_->run<true>(p, cfg, e, aggregate)
        : impl_->run<false>(p, cfg, e, aggregate);
}

RiskResult RiskWorkspace::estimate(
    const Contract& c,
    const MCConfig& cfg,
    const Evaluation& e,
    bool optimize
) {
    const Position p{c, 1};

    return detail::first_result(batch(
        std::span<const Position>(&p, 1),
        cfg,
        e,
        false,
        optimize
    ));
}

} // namespace qmc
