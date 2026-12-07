#include "qmc/detail/host_clock.hpp"
#include "qmc/bermudan.hpp"
#include "qmc/detail/bermudan_sample.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/detail/least_squares.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>

namespace qmc {
namespace {
using Clock=qmc::detail::HostClock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

} // namespace

namespace detail {
BermudanError validate_bermudan_contract(const BermudanContract& c) {
    const auto& o=c.option;
    if (!std::isfinite(o.spot) || o.spot<=0 || !std::isfinite(o.strike) || o.strike<=0 ||
        !std::isfinite(o.rate) || !std::isfinite(o.vol) || o.vol<0 ||
        !std::isfinite(o.maturity) || o.maturity<=0 ||
        (o.type!=OptionType::Call && o.type!=OptionType::Put)) return BermudanError::InvalidContract;
    if (!c.steps) return BermudanError::InvalidSchedule;
    for (std::size_t i=0; i<c.exercise_steps.size(); ++i)
        if (c.exercise_steps[i]>=c.steps || (i && c.exercise_steps[i]<=c.exercise_steps[i-1]))
            return BermudanError::InvalidSchedule;
    return BermudanError::None;
}

BermudanError validate_bermudan_policy(const BermudanPolicy& p, const BermudanValuationConfig& c) {
    if (auto e=validate_bermudan_contract(p.contract); e!=BermudanError::None) return e;
    if (p.training_paths<2 || p.rules.size()!=p.contract.exercise_steps.size())
        return BermudanError::InvalidPolicy;
    for (std::size_t i=0; i<p.rules.size(); ++i) {
        const auto& r=p.rules[i];
        if (r.step!=p.contract.exercise_steps[i] || r.degree>3 || !std::isfinite(r.center) ||
            !std::isfinite(r.scale) || r.scale<=0 || r.regression_paths>p.training_paths ||
            (r.enabled && !r.regression_paths)) return BermudanError::InvalidPolicy;
        for (double x:r.coefficients) if (!std::isfinite(x)) return BermudanError::InvalidPolicy;
    }
    if (c.n_paths<2 || (c.antithetic && (c.n_paths<4 || c.n_paths%2)) || c.workers>1024 ||
        (c.threads_per_block!=32 && c.threads_per_block!=64 &&
         c.threads_per_block!=128 && c.threads_per_block!=256))
        return BermudanError::InvalidValuationConfig;
    if (c.seed==p.training_seed) return BermudanError::ReusedTrainingSeed;
    return BermudanError::None;
}
} // namespace detail

BermudanTrainingResult train_bermudan(const BermudanContract& c, const BermudanTrainingConfig& cfg) {
    const auto start=Clock::now();
    BermudanTrainingResult out;
    auto fail=[&](BermudanError e) { out.error=e; out.total_ms=elapsed(start); return out; };
    if (auto e=detail::validate_bermudan_contract(c); e!=BermudanError::None) return fail(e);
    if (cfg.n_paths<2 || cfg.degree>3) return fail(BermudanError::InvalidTrainingConfig);
    const std::size_t n=cfg.n_paths, dates=c.exercise_steps.size()+1;
    if (n>std::numeric_limits<std::size_t>::max()/sizeof(double)/dates ||
        n*sizeof(double)*dates>cfg.max_matrix_bytes) return fail(BermudanError::MatrixBudgetExceeded);
    std::vector<double> spots(n*dates), cash(n);
    const auto& o=c.option;
    for (std::size_t path=0; path<n; ++path) {
        detail::CpuNormal normal{cfg.seed,path};
        double spot=o.spot;
        std::uint32_t previous=0;
        for (std::size_t d=0; d<dates; ++d) {
            const auto step=d+1==dates ? c.steps : c.exercise_steps[d];
            if (step!=previous) {
                const double dt=o.maturity*(static_cast<double>(step-previous)/c.steps);
                spot*=std::exp((o.rate-.5*o.vol*o.vol)*dt+o.vol*std::sqrt(dt)*normal());
            }
            if (!std::isfinite(spot) || spot<=0) return fail(BermudanError::NumericalFailure);
            spots[d*n+path]=spot;
            previous=step;
        }
        cash[path]=detail::bermudan_payoff(o,spot);
    }
    out.policy.contract=c;
    out.policy.training_seed=cfg.seed;
    out.policy.training_paths=n;
    out.policy.rules.resize(dates-1);
    std::uint32_t next=c.steps;
    for (std::size_t d=dates-1; d-- > 0;) {
        auto& rule=out.policy.rules[d];
        rule.step=c.exercise_steps[d];
        const double discount=std::exp(-o.rate*o.maturity*(static_cast<double>(next-rule.step)/c.steps));
        std::vector<double> x, y;
        x.reserve(n); y.reserve(n);
        detail::Moments ratios;
        for (std::size_t path=0; path<n; ++path) {
            cash[path]*=discount;
            if (!std::isfinite(cash[path])) return fail(BermudanError::NumericalFailure);
            if (detail::bermudan_payoff(o,spots[d*n+path])>0) {
                const double ratio=spots[d*n+path]/o.strike;
                if (!std::isfinite(ratio)) return fail(BermudanError::NumericalFailure);
                x.push_back(ratio); y.push_back(cash[path]); ratios.add(ratio);
            }
        }
        rule.regression_paths=x.size();
        if (!x.empty()) {
            rule.center=ratios.mean;
            const double scale=std::sqrt(std::max(ratios.m2,0.0)/x.size());
            if (!std::isfinite(scale)) return fail(BermudanError::NumericalFailure);
            unsigned degree=cfg.degree;
            if (scale<=1e-12*std::max(1.0,std::abs(rule.center))) degree=0;
            rule.scale=degree ? scale : 1;
            for (double& value:x) value=(value-rule.center)/rule.scale;
            while (!detail::qr_fit(x,y,degree,rule.coefficients)) {
                if (!degree) return fail(BermudanError::NumericalFailure);
                --degree;
            }
            rule.degree=degree;
            rule.enabled=true;
            if (degree<cfg.degree) ++out.degree_reductions;
            for (std::size_t path=0; path<n; ++path) {
                const int decision=detail::exercise_decision(rule,o,spots[d*n+path]);
                if (decision<0) return fail(BermudanError::NumericalFailure);
                if (decision) cash[path]=detail::bermudan_payoff(o,spots[d*n+path]);
            }
        }
        next=rule.step;
    }
    detail::Moments stats;
    const double discount=std::exp(-o.rate*o.maturity*(static_cast<double>(next)/c.steps));
    for (double value:cash) stats.add(discount*value);
    if (!std::isfinite(stats.mean) || !std::isfinite(stats.m2)) return fail(BermudanError::NumericalFailure);
    out.training_value=stats.mean;
    out.total_ms=elapsed(start);
    out.ok=true;
    return out;
}

BermudanResult price_bermudan_cpu(const BermudanPolicy& p, const BermudanValuationConfig& cfg) {
    const auto start=Clock::now();
    BermudanResult out;
    if (auto e=detail::validate_bermudan_policy(p,cfg); e!=BermudanError::None) {
        out.error=e; out.total_ms=elapsed(start); return out;
    }
    const std::size_t observations=cfg.antithetic ? cfg.n_paths/2 : cfg.n_paths;
    constexpr std::size_t chunk_size=2048;
    const std::size_t chunks=1+(observations-1)/chunk_size;
    std::vector<detail::Moments> partials(chunks);
    std::atomic<std::size_t> next{0};
    const detail::BermudanView view{p.contract.option,p.contract.steps,p.rules.data(),p.rules.size()};
    auto work=[&] {
        for (;;) {
            const std::size_t chunk=next.fetch_add(1,std::memory_order_relaxed);
            if (chunk>=chunks) break;
            const std::size_t first=chunk*chunk_size;
            const std::size_t count=std::min(chunk_size,observations-first);
            for (std::size_t i=first; i<first+count; ++i) {
                detail::CpuNormal normal{cfg.seed,i};
                partials[chunk].add(detail::bermudan_sample(view,cfg.antithetic,normal));
            }
        }
    };
    unsigned workers=cfg.workers ? cfg.workers : std::max(1u,std::thread::hardware_concurrency());
    workers=static_cast<unsigned>(std::min<std::size_t>(workers,chunks));
    if (workers==1) work();
    else {
        std::vector<std::jthread> threads;
        threads.reserve(workers);
        for (unsigned i=0; i<workers; ++i) threads.emplace_back(work);
    }
    detail::Moments stats;
    for (const auto& part:partials) stats.merge(part);
    out.price=stats.mean;
    out.std_error=stats.standard_error();
    out.n_observations=observations;
    out.total_ms=elapsed(start);
    out.ok=stats.count==observations && std::isfinite(out.price) && std::isfinite(stats.m2) &&
        std::isfinite(out.std_error);
    if (!out.ok) out.error=BermudanError::NumericalFailure;
    return out;
}
} // namespace qmc
