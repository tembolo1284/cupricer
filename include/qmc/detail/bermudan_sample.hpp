#ifndef QMC_DETAIL_BERMUDAN_SAMPLE_HPP
#define QMC_DETAIL_BERMUDAN_SAMPLE_HPP

#include "qmc/bermudan.hpp"
#include <cmath>
#include <limits>
#include <type_traits>

#ifdef __CUDACC__
#define QMC_BERM_HD __host__ __device__
#else
#define QMC_BERM_HD
#endif

namespace qmc::detail {

// Only trivially copyable state crosses the CUDA boundary.
static_assert(std::is_trivially_copyable_v<ExerciseRule>);
static_assert(std::is_trivially_copyable_v<OptionSpec>);

struct BermudanView {
    OptionSpec option;
    std::uint32_t steps;
    const ExerciseRule* rules;
    std::size_t rule_count;
};

QMC_BERM_HD inline bool bermudan_finite(double x) {
    return x<=std::numeric_limits<double>::max() && x>=-std::numeric_limits<double>::max();
}

QMC_BERM_HD inline double bermudan_payoff(const OptionSpec& o, double spot) {
    const double x=o.type == OptionType::Call ? spot-o.strike : o.strike-spot;
    return x>0 ? x : 0;
}

QMC_BERM_HD inline double continuation(const ExerciseRule& r, double ratio) {
    const double x=(ratio-r.center)/r.scale;
    double value=r.coefficients[r.degree];
    for (unsigned k=r.degree; k>0; --k) value=value*x+r.coefficients[k-1];
    return value;
}

// Non-finite continuation makes the whole observation fail, rather than
// silently choosing an exercise decision. Negative estimates are floored.
QMC_BERM_HD inline int exercise_decision(
    const ExerciseRule& r, const OptionSpec& o, double spot) {
    if (!r.enabled) return 0;
    const double immediate=bermudan_payoff(o, spot);
    if (immediate<=0) return 0;
    const double c=continuation(r, spot/o.strike);
    if (!bermudan_finite(c)) return -1;
    return immediate>(c>0 ? c : 0) ? 1 : 0;
}

// Each leg stops once. Shocks stay paired while either leg is alive.
// Simulate exact GBM transitions between exercise dates, omitting dates
// that cannot affect a vanilla exercise decision.
template<class Normal>
QMC_BERM_HD double bermudan_sample(BermudanView v, bool antithetic, Normal& normal) {
    const auto& o=v.option;
    double a=o.spot, b=o.spot, pa=0, pb=0;
    bool alive_a=true, alive_b=antithetic;
    std::uint32_t previous=0;
    for (std::size_t date=0; date<=v.rule_count; ++date) {
        const bool terminal=date==v.rule_count;
        const auto step=terminal ? v.steps : v.rules[date].step;
        const double dt=o.maturity*(static_cast<double>(step-previous)/v.steps);
        if (step!=previous) {
            const double z=normal();
            const double drift=(o.rate-.5*o.vol*o.vol)*dt;
            const double diffusion=o.vol*sqrt(dt)*z;
            if (alive_a) a*=exp(drift+diffusion);
            if (alive_b) b*=exp(drift-diffusion);
        }
        if ((alive_a && (!bermudan_finite(a) || a<=0)) || (alive_b && (!bermudan_finite(b) || b<=0)))
            return std::numeric_limits<double>::quiet_NaN();
        const double discount=exp(-o.rate*o.maturity*(static_cast<double>(step)/v.steps));
        const int da=alive_a ? (terminal ? 1 : exercise_decision(v.rules[date],o,a)) : 0;
        const int db=alive_b ? (terminal ? 1 : exercise_decision(v.rules[date],o,b)) : 0;
        if (da<0 || db<0) return std::numeric_limits<double>::quiet_NaN();
        if (da) { pa=discount*bermudan_payoff(o,a); alive_a=false; }
        if (db) { pb=discount*bermudan_payoff(o,b); alive_b=false; }
        if (!alive_a && !alive_b) break;
        previous=step;
    }
    return antithetic ? .5*pa+.5*pb : pa;
}

// Shared host validation for CPU and GPU entry points.
BermudanError validate_bermudan_contract(const BermudanContract&);
BermudanError validate_bermudan_policy(const BermudanPolicy&, const BermudanValuationConfig&);

} // namespace qmc::detail
#undef QMC_BERM_HD
#endif
