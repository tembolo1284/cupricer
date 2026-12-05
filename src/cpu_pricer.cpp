#include "qmc/paths.hpp"
#include "qmc/detail/path_sample.hpp"
#include "qmc/detail/moments.hpp"

#include <Random123/philox.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <numbers>
#include <thread>
#include <vector>

namespace qmc {
namespace {

struct CpuNormal {
    std::uint64_t seed;
    std::uint64_t observation;
    std::uint64_t draw = 0;

    bool cached = false;
    double spare = 0;

    double operator()() {
        if (cached) {
            cached = false;
            return spare;
        }

        r123::Philox4x32 rng;

        r123::Philox4x32::ctr_type counter = {{
            static_cast<std::uint32_t>(observation),
            static_cast<std::uint32_t>(observation >> 32),
            static_cast<std::uint32_t>(draw),
            static_cast<std::uint32_t>(draw >> 32)
        }};

        r123::Philox4x32::key_type key = {{
            static_cast<std::uint32_t>(seed),
            static_cast<std::uint32_t>(seed >> 32)
        }};

        ++draw;

        const auto r = rng(counter, key);

        // 52 bits plus a half-unit offset produce open-interval uniforms.
        const auto uniform = [](
            std::uint32_t a,
            std::uint32_t b
        ) {
            const std::uint64_t bits =
                (static_cast<std::uint64_t>(a) << 20) |
                (b >> 12);

            return
                (static_cast<double>(bits) + 0.5) * 0x1p-52;
        };

        const double radius =
            sqrt(-2 * log(uniform(r[0], r[1])));

        const double angle =
            2 * std::numbers::pi * uniform(r[2], r[3]);

        spare = radius * sin(angle);
        cached = true;

        return radius * cos(angle);
    }
};

} // namespace

PriceResult price_cpu(
    const Contract& contract,
    const MCConfig& cfg,
    unsigned workers
) {
    Error error{};

    if (!validate_contract(contract, cfg, error)) {
        return {false, {}, error};
    }

    if (workers > 1024) {
        return {false, {}, Error::InvalidWorkerCount};
    }

    const auto start = std::chrono::steady_clock::now();

    const std::size_t observations =
        cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

    constexpr std::size_t chunk_size = 2048;

    const std::size_t chunks =
        1 + (observations - 1) / chunk_size;

    if (workers == 0) {
        workers = std::min(
            1024u,
            std::max(1u, std::thread::hardware_concurrency())
        );
    }

    workers = static_cast<unsigned>(
        std::min<std::size_t>(workers, chunks)
    );

    std::vector<detail::Moments> partials(chunks);
    std::atomic<std::size_t> next{0};

    const double control_mean =
        contract.geometric_control
            ? geometric_asian_price(
                contract.option,
                contract.steps
              )
            : 0;

    auto work = [&] {
        while (true) {
            const auto chunk =
                next.fetch_add(1, std::memory_order_relaxed);

            if (chunk >= chunks) {
                break;
            }

            const auto begin = chunk * chunk_size;

            const auto end =
                begin +
                std::min(chunk_size, observations - begin);

            detail::Moments local;

            for (std::size_t i = begin; i < end; ++i) {
                CpuNormal normal{cfg.seed, i};

                local.add(detail::sample(
                    contract,
                    cfg.antithetic,
                    control_mean,
                    normal
                ));
            }

            partials[chunk] = local;
        }
    };

    if (workers == 1) {
        work();
    } else {
        std::vector<std::jthread> threads;
        threads.reserve(workers);

        for (unsigned i = 0; i < workers; ++i) {
            threads.emplace_back(work);
        }

        // jthread destructors join before partials are merged.
    }

    detail::Moments total;

    for (const auto& p : partials) {
        total.merge(p);
    }

    const double se = total.standard_error();

    if (!std::isfinite(total.mean) ||
        !std::isfinite(total.m2) ||
        !std::isfinite(se)) {
        return {false, {}, Error::NumericalFailure};
    }

    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();

    return {
        true,
        {
            total.mean,
            se,
            cfg.n_paths,
            0,
            observations,
            ms,
            0
        },
        {}
    };
}

} // namespace qmc
