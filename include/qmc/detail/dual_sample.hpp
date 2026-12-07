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
