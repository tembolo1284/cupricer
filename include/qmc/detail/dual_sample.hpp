#ifndef QMC_DETAIL_DUAL_SAMPLE_HPP
#define QMC_DETAIL_DUAL_SAMPLE_HPP
#include "qmc/dual.hpp"
#include "qmc/detail/bermudan_sample.hpp"
#include "qmc/detail/moments.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

#ifdef __CUDACC__
#define QMC_DUAL_HD __host__ __device__
#else
#define QMC_DUAL_HD
#endif
namespace qmc::detail {
QMC_DUAL_HD inline double dual_max(double a,double b) { return a>b?a:b; }
QMC_DUAL_HD inline double dual_min(double a,double b) { return a<b?a:b; }
QMC_DUAL_HD inline double euro_value(const OptionSpec& o,double spot,double remaining) {
    if (remaining<=0) return bermudan_payoff(o,spot);
    const double discounted=o.strike*exp(-o.rate*remaining);
    const double v=o.vol*sqrt(remaining);
    if (!bermudan_finite(discounted)||!bermudan_finite(v))
        return std::numeric_limits<double>::quiet_NaN();
    if (v==0) return dual_max(o.type==OptionType::Call?spot-discounted:discounted-spot,0.0);
    const double d1=(log(spot)-log(o.strike)+(o.rate+.5*o.vol*o.vol)*remaining)/v;
    const double d2=d1-v;
    if (!bermudan_finite(d1)||!bermudan_finite(d2))
        return std::numeric_limits<double>::quiet_NaN();
    const double sign=o.type==OptionType::Call?1.0:-1.0;
    const double price=sign*(spot*.5*erfc(-sign*d1*.7071067811865475244)
        -discounted*.5*erfc(-sign*d2*.7071067811865475244));
    return bermudan_finite(price)?dual_max(price,0.0):std::numeric_limits<double>::quiet_NaN();
}
// A bounded/integrable, policy-inspired value surrogate, not an upper bound.
// Polynomial fits are used only in their in-the-money training region.
QMC_DUAL_HD inline double dual_surrogate(BermudanView v,std::size_t date,double spot) {
    const auto& o=v.option;
    const double remaining=o.maturity*(1.0-static_cast<double>(v.rules[date].step)/v.steps);
    const double cap=o.type==OptionType::Call?spot:o.strike*dual_max(1.0,exp(-o.rate*remaining));
    const double g=bermudan_payoff(o,spot),e=euro_value(o,spot,remaining);
    if (!bermudan_finite(cap)||!bermudan_finite(e)) return std::numeric_limits<double>::quiet_NaN();
    double value=dual_max(g,e);
    if (v.rules[date].enabled && g>0) {
        const double c=continuation(v.rules[date],spot/o.strike);
        if (!bermudan_finite(c)) return std::numeric_limits<double>::quiet_NaN();
        value=dual_max(value,c);
    }
    return dual_min(cap,value);
}
struct DualObservation { double lower{},upper{},martingale{},raw_policy{}; };
QMC_DUAL_HD inline DualObservation invalid_dual_observation() {
    const double bad=std::numeric_limits<double>::quiet_NaN();return {bad,bad,bad,bad};
}
// Outer and inner draws must be independent. InnerFactory(date) supplies a
// distinct per-date stream, so changing the inner budget retains date prefixes.
// Terminal conditional payoff is analytic; no inner approximation is needed.
template<class Outer,class InnerFactory>
QMC_DUAL_HD DualObservation dual_sample(BermudanView v,unsigned inner_paths,
                                      Outer& outer,InnerFactory& inner_factory) {
    const auto& o=v.option;
    double spot=o.spot,martingale=0,lower=0,raw_policy=0;
    double upper=-std::numeric_limits<double>::infinity();
    std::uint32_t previous=0;
    bool alive=true;
    for (std::size_t date=0;date<=v.rule_count;++date) {
        const bool terminal=date==v.rule_count;
        const auto step=terminal?v.steps:v.rules[date].step;
        const double dt=o.maturity*(static_cast<double>(step-previous)/v.steps);
        const double time=o.maturity*(static_cast<double>(step)/v.steps);
        const double discount=exp(-o.rate*time);
        const double old_spot=spot;
        const double drift=(o.rate-.5*o.vol*o.vol)*dt,vol=o.vol*sqrt(dt);
        if (dt>0) spot*=exp(drift+(o.vol>0?vol*outer():0.0));
        if (!bermudan_finite(spot)||spot<=0||!bermudan_finite(discount))
            return invalid_dual_observation();
        const double payoff=discount*bermudan_payoff(o,spot);
        if (dt>0) {
            if (terminal) {
                const double before=exp(-o.rate*o.maturity*(static_cast<double>(previous)/v.steps));
                martingale+=payoff-before*euro_value(o,old_spot,dt);
            } else {
                const double target=dual_surrogate(v,date,spot);
                double conditional=0;
                if (o.vol==0) conditional=dual_surrogate(v,date,old_spot*exp(drift));
                else {
                    auto inner=inner_factory(date);
                    for (unsigned k=0;k<inner_paths/2;++k) {
                        const double z=inner();
                        const double a=old_spot*exp(drift+vol*z),b=old_spot*exp(drift-vol*z);
                        if (!bermudan_finite(a)||a<=0||!bermudan_finite(b)||b<=0)
                            return invalid_dual_observation();
                        const double fa=dual_surrogate(v,date,a),fb=dual_surrogate(v,date,b);
                        if (!bermudan_finite(fa)||!bermudan_finite(fb)) return invalid_dual_observation();
                        // Average pair means online; inner samples are not SE observations.
                        const double pair=.5*fa+.5*fb;
                        conditional+=(pair-conditional)/static_cast<double>(k+1);
                    }
                }
                if (!bermudan_finite(target)||!bermudan_finite(conditional))
                    return invalid_dual_observation();
                martingale+=discount*(target-conditional);
            }
        }
        const double candidate=payoff-martingale;
        if (!bermudan_finite(payoff)||!bermudan_finite(martingale)||!bermudan_finite(candidate))
            return invalid_dual_observation();
        upper=dual_max(upper,candidate);
        if (alive) {
            const int exercise=terminal?1:exercise_decision(v.rules[date],o,spot);
            if (exercise<0) return invalid_dual_observation();
            if (exercise) { raw_policy=payoff;lower=candidate;alive=false; }
        }
        previous=step;
    }
    return {lower,upper,martingale,raw_policy};
}
struct DualMoments {
    Moments lower,upper,gap,martingale,raw_policy;
    QMC_DUAL_HD void add(DualObservation x) {
        lower.add(x.lower);upper.add(x.upper);gap.add(x.upper-x.lower);martingale.add(x.martingale);raw_policy.add(x.raw_policy);
    }
    QMC_DUAL_HD void merge(const DualMoments& x) {
        lower.merge(x.lower);upper.merge(x.upper);gap.merge(x.gap);martingale.merge(x.martingale);raw_policy.merge(x.raw_policy);
    }
};
inline DualError validate_dual(const BermudanPolicy& p,const DualConfig& c) {
    if (c.outer_paths<2||c.outer_paths>(1u<<24)||c.inner_paths<2||c.inner_paths>65536||
        c.inner_paths%2||c.workers>1024||c.blocks>(1u<<20)) return DualError::InvalidConfig;
    if (p.training_seed==c.outer_seed||p.training_seed==c.inner_seed||c.outer_seed==c.inner_seed)
        return DualError::ReusedSeed;
    BermudanValuationConfig value;value.n_paths=c.outer_paths;value.antithetic=false;
    value.seed=c.outer_seed;value.workers=c.workers;
    if (validate_bermudan_policy(p,value)!=BermudanError::None) return DualError::InvalidPolicy;
    const auto dates=p.rules.size()+1;
    if (c.outer_paths>std::numeric_limits<std::uint64_t>::max()/dates)
        return DualError::InvalidConfig;
    return DualError::None;
}
inline DualResult summarize_dual(const DualMoments& stats,std::size_t count) {
    DualResult out;
    for (const auto* m:{&stats.lower,&stats.upper,&stats.gap,&stats.martingale,&stats.raw_policy})
        if (m->count!=count||!std::isfinite(m->mean)||!std::isfinite(m->m2)||
            !std::isfinite(m->standard_error())) { out.error=DualError::NumericalFailure;return out; }
    out.lower={stats.lower.mean,stats.lower.standard_error()};
    out.upper={stats.upper.mean,stats.upper.standard_error()};
    out.gap={stats.gap.mean,stats.gap.standard_error()};
    out.terminal_martingale={stats.martingale.mean,stats.martingale.standard_error()};
    out.raw_policy={stats.raw_policy.mean,stats.raw_policy.standard_error()};
    out.confidence_lower=out.lower.value-1.959963984540054*out.lower.std_error;
    out.confidence_upper=out.upper.value+1.959963984540054*out.upper.std_error;
    out.ok=std::isfinite(out.confidence_lower)&&std::isfinite(out.confidence_upper);
    out.error=out.ok?DualError::None:DualError::NumericalFailure;
    out.observations=count;return out;
}
} // namespace qmc::detail
#undef QMC_DUAL_HD
#endif
