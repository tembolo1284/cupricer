#include "qmc/dual.hpp"
#include "qmc/detail/dual_sample.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include "qmc/detail/host_clock.hpp"
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace qmc {
namespace {
struct CpuInner {
    std::uint64_t seed,observation,dates;
    detail::CpuNormal operator()(std::size_t date) const {
        return {seed,observation*dates+date};
    }
};
}
DualResult bermudan_bounds_cpu(const BermudanPolicy& p,const DualConfig& cfg) {
    const auto begin=detail::HostClock::now();
    DualResult out;
    if (auto e=detail::validate_dual(p,cfg);e!=DualError::None) out.error=e;
    else {
        constexpr std::size_t chunk_size=64;
        const std::size_t chunks=1+(cfg.outer_paths-1)/chunk_size;
        std::vector<detail::DualMoments> partials(chunks);
        std::atomic<std::size_t> next{};
        const detail::BermudanView view{p.contract.option,p.contract.steps,p.rules.data(),p.rules.size()};
        auto work=[&] {
            for (;;) {
                const auto chunk=next.fetch_add(1,std::memory_order_relaxed);
                if (chunk>=chunks) break;
                const auto first=chunk*chunk_size,last=std::min(cfg.outer_paths,first+chunk_size);
                for (std::size_t i=first;i<last;++i) {
                    detail::CpuNormal outer{cfg.outer_seed,i};
                    CpuInner inner{cfg.inner_seed,i,p.rules.size()+1};
                    partials[chunk].add(detail::dual_sample(view,cfg.inner_paths,outer,inner));
                }
            }
        };
        unsigned workers=cfg.workers?cfg.workers:std::max(1u,std::thread::hardware_concurrency());
        workers=static_cast<unsigned>(std::min<std::size_t>(workers,chunks));
        if (workers==1) work();
        else {
            std::vector<std::jthread> threads;
            for (unsigned i=0;i<workers;++i) threads.emplace_back(work);
        }
        detail::DualMoments total;
        for (const auto& part:partials) total.merge(part);
        out=detail::summarize_dual(total,cfg.outer_paths);
    }
    out.total_ms=detail::host_elapsed_ms(begin,detail::HostClock::now());
    return out;
}
} // namespace qmc
