#include "qmc/detail/cpu_normal.hpp"
#include "qmc/detail/cup_context.hpp"
#include "qmc/detail/cup_stencil.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <new>
#include <thread>
#include <vector>

namespace {
using namespace qmc::cup_detail;

template<class T>
bool header(const T& x) {
    return x.struct_size == sizeof(T) &&
           x.abi_version == CUP_ABI_VERSION;
}

void cpu(
    cup_context& ctx,
    const cup_stencil_v1* requests,
    uint32_t count,
    const cup_mc_config_v1& cfg,
    qmc::detail::Moments* output
) {
    const uint64_t n = cfg.payoff_paths / (cfg.antithetic ? 2 : 1);
    constexpr uint64_t chunk = 256;
    const auto chunks = static_cast<std::size_t>((n + chunk - 1) / chunk);

    for (unsigned k = 0; k < count; ++k) {
        std::vector<qmc::detail::Moments> partials(chunks);
        std::atomic<std::size_t> next{};

        auto work = [&] {
            for (;;) {
                const auto c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= chunks)
                    break;

                for (uint64_t i = c * chunk;
                     i < std::min(n, (c + 1) * chunk);
                     ++i) {
                    qmc::detail::CpuNormal normal{cfg.seed, i};
                    partials[c].add(stencil_sample(
                        requests[k],
                        stochastic(requests[k]) ? normal() : 0,
                        cfg.antithetic != 0
                    ));
                }
            }
        };

        const auto workers = std::min<std::size_t>(ctx.workers, chunks);
        if (workers == 1) {
            work();
        } else {
            std::vector<std::jthread> pool;
            for (std::size_t w = 0; w < workers; ++w)
                pool.emplace_back(work);
        }

        for (const auto& part : partials)
            output[k].merge(part);
    }
}
} // namespace

extern "C" uint32_t cup_stencil_api_version(void) noexcept {
    return CUP_STENCIL_API_VERSION;
}

extern "C" int32_t cup_evaluate_stencils_v1(
    cup_context* ctx,
    const cup_stencil_v1* requests,
    uint64_t count,
    const cup_mc_config_v1* cfg,
    cup_result_v1* output,
    uint64_t capacity,
    uint32_t result_size,
    cup_error* e
) noexcept {
    try {
        if (!ctx || !requests || !cfg || !output || !count ||
            count > CUP_MAX_BATCH || capacity < count) {
            return error(
                e, CUP_INVALID_ARGUMENT,
                "invalid stencil pointers, count or capacity"
            );
        }

        if (!header(*cfg) || result_size != sizeof(cup_result_v1))
            return error(e, CUP_ABI_MISMATCH, "stencil config/result layout");

        if (cfg->reserved || cfg->antithetic > 1 ||
            cfg->payoff_paths > (1ull << 26) ||
            cfg->payoff_paths < (cfg->antithetic ? 4u : 2u) ||
            (cfg->antithetic && cfg->payoff_paths % 2)) {
            return error(e, CUP_INVALID_ARGUMENT, "invalid observation budget");
        }

        for (uint64_t k = 0; k < count; ++k) {
            const auto& s = requests[k];

            if (!header(s))
                return error(e, CUP_ABI_MISMATCH, "stencil layout/version");

            if (!s.leg_count || s.leg_count > 3 || s.reserved)
                return error(e, CUP_INVALID_ARGUMENT, "invalid stencil leg count");

            for (unsigned j = 0; j < s.leg_count; ++j) {
                const auto& o = s.legs[j];

                if (!header(o))
                    return error(e, CUP_ABI_MISMATCH, "stencil leg layout/version");

                if (!std::isfinite(s.coefficients[j]) ||
                    !std::isfinite(o.forward) ||
                    !std::isfinite(o.strike) ||
                    !std::isfinite(o.discount) ||
                    !std::isfinite(o.volatility) ||
                    !std::isfinite(o.expiry) ||
                    o.forward <= 0 || o.strike <= 0 || o.discount <= 0 ||
                    o.volatility < 0 || o.expiry < 0 ||
                    o.option_type > CUP_PUT || o.reserved) {
                    return error(
                        e, CUP_INVALID_ARGUMENT,
                        "invalid stencil leg or coefficient"
                    );
                }
            }
        }

        std::unique_lock lock(ctx->mutex, std::try_to_lock);
        if (!lock.owns_lock())
            return error(e, CUP_BUSY, "context already in use");

        std::vector<qmc::detail::Moments> stats(count);

        if (ctx->actual == CUP_CPU) {
            cpu(*ctx, requests, static_cast<uint32_t>(count), *cfg, stats.data());
        }
#ifdef CUP_WITH_CUDA
        else {
            if (!ctx->stencil_gpu) {
                const auto status =
                    stencil_gpu_create(ctx->device, &ctx->stencil_gpu, e);
                if (status != CUP_OK)
                    return status;
            }

            const auto status = stencil_gpu_evaluate(
                ctx->stencil_gpu,
                requests,
                static_cast<uint32_t>(count),
                *cfg,
                stats.data(),
                e
            );
            if (status != CUP_OK)
                return status;
        }
#endif

        const uint64_t n = cfg->payoff_paths / (cfg->antithetic ? 2 : 1);
        std::vector<cup_result_v1> results(count);

        for (std::size_t k = 0; k < count; ++k) {
            const auto& m = stats[k];
            const auto se = m.standard_error();

            if (m.count != n || !std::isfinite(m.mean) ||
                !std::isfinite(m.m2) || !std::isfinite(se)) {
                return error(
                    e, CUP_NUMERICAL_FAILURE,
                    "non-finite stencil or statistics"
                );
            }

            results[k] = {
                sizeof(cup_result_v1), CUP_ABI_VERSION,
                m.mean, se, n, cfg->payoff_paths,
                ctx->requested, ctx->actual, ctx->fallback, 0
            };
        }

        std::copy(results.begin(), results.end(), output);
        return error(e, CUP_OK, "ok");
    } catch (const std::bad_alloc&) {
        return error(e, CUP_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& x) {
        return error(e, CUP_INTERNAL_ERROR, x.what());
    } catch (...) {
        return error(e, CUP_INTERNAL_ERROR, "unexpected stencil exception");
    }
}
