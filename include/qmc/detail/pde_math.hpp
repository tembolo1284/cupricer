#ifndef QMC_DETAIL_PDE_MATH_HPP
#define QMC_DETAIL_PDE_MATH_HPP

#include "qmc/pde.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

#ifdef __CUDACC__
#define QMC_PDE_HD __host__ __device__
#else
#define QMC_PDE_HD
#endif

namespace qmc::detail {

QMC_PDE_HD inline double pmax(double a,double b) {
    return a>b?a:b;
}

QMC_PDE_HD inline double intrinsic(const OptionSpec& o,double s) {
    return pmax(
        o.type==OptionType::Call?s-o.strike:o.strike-s,
        0.0);
}

QMC_PDE_HD inline double domain(
    const PdeRequest& p,
    const PdeConfig& c)
{
    return c.s_max>0
        ?c.s_max
        :4*pmax(p.option.spot,p.option.strike);
}

QMC_PDE_HD inline double deterministic(
    const PdeRequest& p,
    double spot)
{
    const auto& o=p.option;
    const double discounted=o.strike*::exp(-o.rate*o.maturity);
    const double european=pmax(
        o.type==OptionType::Call
            ?spot-discounted
            :discounted-spot,
        0.0);

    return p.exercise==PdeExercise::American
        ?pmax(european,intrinsic(o,spot))
        :european;
}

QMC_PDE_HD inline double boundary(
    const PdeRequest& p,
    double s,
    double tau)
{
    const auto& o=p.option;
    const double discounted=o.strike*::exp(-o.rate*tau);
    const double european=o.type==OptionType::Put
        ?(s==0?discounted:0.0)
        :pmax(s-discounted,0.0);

    return p.exercise==PdeExercise::American
        ?pmax(european,intrinsic(o,s))
        :european;
}

struct PdeCoefficients {
    double a,b,c;
};

QMC_PDE_HD inline PdeCoefficients coefficients(
    const OptionSpec& o,
    unsigned i)
{
    const double x=static_cast<double>(i);
    const double diffusion=.5*o.vol*o.vol*x*x;
    const double drift=o.rate*x;

    double a=diffusion-.5*drift;
    double c=diffusion+.5*drift;

    // Local upwind drift keeps off-diagonal generator entries nonnegative.
    if (a<0 || c<0) {
        a=diffusion+pmax(-drift,0.0);
        c=diffusion+pmax(drift,0.0);
    }

    return {a,-a-c-o.rate,c};
}

struct PdeStep {
    double dt,theta,tau;
};

QMC_PDE_HD inline PdeStep step(
    const OptionSpec& o,
    const PdeConfig& c,
    unsigned k)
{
    const double h=o.maturity/c.time_steps;

    if (c.rannacher && k<4)
        return {.5*h,1.0,.5*h*(k+1)};

    const unsigned index=c.rannacher?k-2:k;
    return {h,.5,h*(index+1)};
}

inline unsigned step_count(const PdeConfig& c) {
    return c.time_steps+(c.rannacher?2:0);
}

inline PdeError validate(
    const PdeRequest& p,
    const PdeConfig& c)
{
    const auto& o=p.option;

    if (!std::isfinite(o.spot)||o.spot<=0 ||
        !std::isfinite(o.strike)||o.strike<=0 ||
        !std::isfinite(o.rate)||
        !std::isfinite(o.vol)||o.vol<0 ||
        !std::isfinite(o.maturity)||o.maturity<0 ||
        (o.type!=OptionType::Call && o.type!=OptionType::Put))
        return PdeError::InvalidContract;

    const double top=domain(p,c);

    if ((p.exercise!=PdeExercise::European &&
         p.exercise!=PdeExercise::American) ||
        (c.solver!=PdeSolver::Splitting &&
         c.solver!=PdeSolver::Psor) ||
        c.space_steps<4 || c.space_steps>8192 ||
        c.time_steps<2 || c.time_steps>100000 ||
        !std::isfinite(c.s_max)||c.s_max<0 ||
        !std::isfinite(top)||top<=std::max(o.spot,o.strike) ||
        !std::isfinite(c.tolerance)||c.tolerance<=0 ||
        !std::isfinite(c.omega)||c.omega<=0||c.omega>=2 ||
        !c.max_iterations || c.max_iterations>1000000)
        return PdeError::InvalidConfig;

    const double dt=o.maturity/c.time_steps;
    const double rate_scale=std::abs(o.rate)*c.space_steps;
    const double spatial=
        o.vol*o.vol*c.space_steps*c.space_steps+
        2*rate_scale+std::abs(o.rate);

    if ((o.maturity>0 && (!(dt>0)||!(.5*dt>0))) ||
        !std::isfinite(spatial)||!std::isfinite(dt*spatial))
        return PdeError::NumericalFailure;

    // Strict row dominance for the implicit matrix, including negative rates.
    if (o.rate*(o.maturity/c.time_steps)<=-.5 ||
        !std::isfinite(
            o.strike*std::exp(std::abs(o.rate*o.maturity))) ||
        !std::isfinite(o.vol*o.vol*c.space_steps*c.space_steps))
        return PdeError::NumericalFailure;

    return PdeError::None;
}

inline PdeError validate_batch(
    std::span<const PdeRequest> p,
    const PdeConfig& c)
{
    if (p.empty() || p.size()>4096)
        return PdeError::InvalidBatch;

    for (const auto& r:p)
        if (auto e=validate(r,c);e!=PdeError::None)
            return e;

    if (p.size()*(static_cast<std::size_t>(c.space_steps)+1)>(1u<<22))
        return PdeError::InvalidBatch;

    return PdeError::None;
}

inline double interpolate(
    const std::vector<double>& v,
    double spot,
    double top)
{
    const double x=spot/top*(v.size()-1);
    const auto i=std::min(
        static_cast<std::size_t>(x),
        v.size()-2);

    return std::lerp(v[i],v[i+1],x-i);
}

inline double lcp_residual(
    const std::vector<double>& u,
    const std::vector<double>& a,
    const std::vector<double>& b,
    const std::vector<double>& c,
    const std::vector<double>& rhs,
    const PdeRequest& p,
    double top)
{
    double result=0;

    for (std::size_t i=1;i+1<u.size();++i) {
        const double r=
            a[i]*u[i-1]+b[i]*u[i]+c[i]*u[i+1]-rhs[i];
        const double gap=
            u[i]-intrinsic(p.option,top*i/(u.size()-1));

        if (!std::isfinite(r)||!std::isfinite(gap))
            return std::numeric_limits<double>::infinity();

        result=std::max(
            result,
            p.exercise==PdeExercise::American
                ?std::abs(std::min(gap,r))
                :std::abs(r));
    }

    return result/std::max({1.0,top,p.option.strike});
}

} // namespace qmc::detail

#undef QMC_PDE_HD
#endif
