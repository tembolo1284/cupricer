#include "cupricer/cup.h"
#include "qmc/detail/cup_context.hpp"
#include "qmc/detail/cup_stencil.hpp"
#include "qmc/detail/cup_engine.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>



namespace {
using namespace qmc::cup_detail;

template<class T>
bool header(const T& x) {
    return x.struct_size==sizeof(T)&&x.abi_version==CUP_ABI_VERSION;
}

void cpu_price(
    const cup_context& ctx,
    const cup_european_v1* options,
    uint32_t count,
    const cup_mc_config_v1& cfg,
    qmc::detail::Moments* results
) {
    const uint64_t n=cfg.payoff_paths/(cfg.antithetic?2:1),chunk_size=256;
    const auto chunks=static_cast<std::size_t>((n+chunk_size-1)/chunk_size);

    for (uint32_t k=0;k<count;++k) {
        std::vector<qmc::detail::Moments> partials(chunks);
        std::atomic<std::size_t> next{};

        auto work=[&] {
            for (;;) {
                const auto c=next.fetch_add(1,std::memory_order_relaxed);
                if (c>=chunks) break;
                const auto stop=std::min(n,(c+1)*chunk_size);
                for (uint64_t i=c*chunk_size;i<stop;++i) {
                    qmc::detail::CpuNormal normal{cfg.seed,i};
                    const auto& o=options[k];
                    const double z=o.volatility>0&&o.expiry>0?normal():0;
                    partials[c].add(sample(o,z,cfg.antithetic!=0));
                }
            }
        };

        const auto workers=std::min<std::size_t>(ctx.workers,chunks);
        if (workers==1) work();
        else {
            std::vector<std::jthread> pool;
            for (std::size_t i=0;i<workers;++i) pool.emplace_back(work);
        }

        for (const auto& p:partials) results[k].merge(p);
    }
}
}

extern "C" uint32_t cup_abi_version(void) noexcept {
    return CUP_ABI_VERSION;
}

extern "C" int32_t cup_context_create_v1(
    const cup_context_config_v1* cfg,
    cup_context** output,
    cup_error* e
) noexcept {
    if (!output) return error(e,CUP_INVALID_ARGUMENT,"null context output");
    *output=nullptr;

    try {
        if (!cfg) return error(e,CUP_INVALID_ARGUMENT,"null context config");
        if (!header(*cfg))
            return error(e,CUP_ABI_MISMATCH,"context config size/version mismatch");
        if (cfg->backend>CUP_AUTO||cfg->workers>1024||
            cfg->device_index<0||cfg->reserved)
            return error(e,CUP_INVALID_ARGUMENT,"invalid context settings");

        auto ctx=std::make_unique<cup_context>();
        ctx->requested=cfg->backend;
        ctx->device=cfg->device_index;
        ctx->workers=cfg->workers
            ?cfg->workers:std::max(1u,std::thread::hardware_concurrency());

        if (cfg->backend!=CUP_CPU) {
#ifdef CUP_WITH_CUDA
            const auto status=gpu_create(cfg->device_index,&ctx->gpu,e);
#else
            const auto status=error(e,CUP_NOT_BUILT,"CUDA support is not built");
#endif
            if (status!=CUP_OK) {
                if (cfg->backend!=CUP_AUTO||status==CUP_INVALID_ARGUMENT)
                    return status;
                ctx->fallback=status;
            } else {
                ctx->actual=CUP_CUDA;
            }
        }

        *output=ctx.release();
        return error(e,CUP_OK,"ok");
    } catch (const std::bad_alloc&) {
        return error(e,CUP_OUT_OF_MEMORY,"host allocation failed");
    } catch (const std::exception& x) {
        return error(e,CUP_INTERNAL_ERROR,x.what());
    } catch (...) {
        return error(e,CUP_INTERNAL_ERROR,"unexpected exception");
    }
}

extern "C" int32_t cup_context_destroy(cup_context* ctx) noexcept {
    if (!ctx) return CUP_OK;
    int32_t status=CUP_OK;
#ifdef CUP_WITH_CUDA
    if (ctx->stencil_gpu) status=stencil_gpu_destroy(ctx->stencil_gpu);
    if (ctx->gpu) {
        const auto cleanup=gpu_destroy(ctx->gpu);
        if (status==CUP_OK) status=cleanup;
    }
#endif
    delete ctx;
    return status;
}

extern "C" int32_t cup_price_european_v1(
    cup_context* ctx,
    const cup_european_v1* options,
    uint64_t count,
    const cup_mc_config_v1* cfg,
    cup_result_v1* output,
    uint64_t capacity,
    uint32_t result_size,
    cup_error* e
) noexcept {
    try {
        if (!ctx||!options||!cfg||!output||
            count==0||count>CUP_MAX_BATCH||capacity<count)
            return error(e,CUP_INVALID_ARGUMENT,"invalid pointers, count or capacity");

        if (!header(*cfg)||result_size!=sizeof(cup_result_v1))
            return error(e,CUP_ABI_MISMATCH,"MC config or result size/version mismatch");

        if (cfg->reserved||cfg->antithetic>1||
            cfg->payoff_paths>(1ull<<26)||
            cfg->payoff_paths<(cfg->antithetic?4u:2u)||
            (cfg->antithetic&&cfg->payoff_paths%2))
            return error(e,CUP_INVALID_ARGUMENT,"invalid paths or antithetic flag");

        for (uint64_t i=0;i<count;++i) {
            const auto& o=options[i];
            if (!header(o))
                return error(e,CUP_ABI_MISMATCH,"option size/version mismatch");
            if (!std::isfinite(o.forward)||!std::isfinite(o.strike)||
                !std::isfinite(o.discount)||!std::isfinite(o.volatility)||
                !std::isfinite(o.expiry)||o.forward<=0||o.strike<=0||
                o.discount<=0||o.volatility<0||o.expiry<0||
                o.option_type>CUP_PUT||o.reserved)
                return error(e,CUP_INVALID_ARGUMENT,"invalid lognormal European inputs");
        }

        std::unique_lock lock(ctx->mutex,std::try_to_lock);
        if (!lock.owns_lock())
            return error(e,CUP_BUSY,"context already in use");

        std::vector<qmc::detail::Moments> stats(count);

        if (ctx->actual==CUP_CPU) {
            cpu_price(*ctx,options,static_cast<uint32_t>(count),*cfg,stats.data());
        }
#ifdef CUP_WITH_CUDA
        else {
            const auto status=gpu_price(
                ctx->gpu,options,static_cast<uint32_t>(count),*cfg,stats.data(),e
            );
            if (status!=CUP_OK) return status;
        }
#endif

        std::vector<cup_result_v1> results(count);
        const uint64_t observations=cfg->payoff_paths/(cfg->antithetic?2:1);

        for (std::size_t i=0;i<count;++i) {
            const auto& m=stats[i];
            const auto se=m.standard_error();
            if (m.count!=observations||!std::isfinite(m.mean)||
                !std::isfinite(m.m2)||!std::isfinite(se))
                return error(e,CUP_NUMERICAL_FAILURE,"non-finite sample or statistics");

            results[i]={
                sizeof(cup_result_v1),CUP_ABI_VERSION,m.mean,se,observations,
                cfg->payoff_paths,ctx->requested,ctx->actual,ctx->fallback,0
            };
        }

        std::copy(results.begin(),results.end(),output);
        return error(e,CUP_OK,"ok");
    } catch (const std::bad_alloc&) {
        return error(e,CUP_OUT_OF_MEMORY,"host allocation failed");
    } catch (const std::exception& x) {
        return error(e,CUP_INTERNAL_ERROR,x.what());
    } catch (...) {
        return error(e,CUP_INTERNAL_ERROR,"unexpected exception");
    }
}
