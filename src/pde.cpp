#include "qmc/pde.hpp"
#include "qmc/detail/pde_math.hpp"
#include "qmc/detail/host_clock.hpp"

#include <algorithm>
#include <utility>
#include <cmath>

namespace qmc {
namespace {

bool thomas(
    const std::vector<double>& a,
    const std::vector<double>& b,
    const std::vector<double>& c,
    std::vector<double>& x)
{
    auto d=b;

    for (std::size_t i=1;i<d.size();++i) {
        if (!(d[i-1]>0) || !std::isfinite(d[i-1]))
            return false;

        const double f=a[i]/d[i-1];
        d[i]-=f*c[i-1];
        x[i]-=f*x[i-1];
    }

    if (!(d.back()>0)||!std::isfinite(d.back()))
        return false;

    x.back()/=d.back();

    for (std::size_t i=x.size()-1;i-->0;)
        x[i]=(x[i]-c[i]*x[i+1])/d[i];

    return std::all_of(
        x.begin(),x.end(),
        [](double v){return std::isfinite(v);});
}

} // namespace

PdeResult price_pde_cpu(
    const PdeRequest& p,
    const PdeConfig& cfg)
{
    const auto begin=detail::HostClock::now();
    PdeResult out;

    auto finish=[&](PdeError e) {
        out.error=e;
        out.ok=e==PdeError::None;
        out.total_ms=detail::host_elapsed_ms(
            begin,detail::HostClock::now());
        return std::move(out);
    };

    if (auto e=detail::validate(p,cfg);e!=PdeError::None)
        return finish(e);

    const std::size_t n=
        static_cast<std::size_t>(cfg.space_steps)+1;

    out.s_max=detail::domain(p,cfg);
    const double ds=out.s_max/cfg.space_steps;
    auto& u=out.grid;
    u.resize(n);

    if (p.option.maturity==0 || p.option.vol==0) {
        for (std::size_t i=0;i<n;++i)
            u[i]=detail::deterministic(p,i*ds);

        out.price=detail::deterministic(p,p.option.spot);

        return finish(
            std::isfinite(out.price) &&
            std::all_of(
                u.begin(),u.end(),
                [](double v){return std::isfinite(v);})
                ?PdeError::None
                :PdeError::NumericalFailure);
    }

    std::vector<double> a(n),b(n),c(n),rhs(n),x(n),lambda(n);

    for (std::size_t i=0;i<n;++i)
        u[i]=detail::intrinsic(p.option,i*ds);

    for (unsigned k=0;k<detail::step_count(cfg);++k) {
        const auto t=detail::step(p.option,cfg,k);

        a.front()=c.front()=a.back()=c.back()=0;
        b.front()=b.back()=1;
        rhs.front()=detail::boundary(p,0,t.tau);
        rhs.back()=detail::boundary(p,out.s_max,t.tau);

        for (unsigned i=1;i<cfg.space_steps;++i) {
            const auto l=detail::coefficients(p.option,i);
            a[i]=-t.theta*t.dt*l.a;
            b[i]=1-t.theta*t.dt*l.b;
            c[i]=-t.theta*t.dt*l.c;
            rhs[i]=u[i]+(1-t.theta)*t.dt*(
                l.a*u[i-1]+l.b*u[i]+l.c*u[i+1]);
        }

        for (const auto* v:{&a,&b,&c,&rhs})
            if (!std::all_of(
                v->begin(),v->end(),
                [](double value){return std::isfinite(value);}))
                return finish(PdeError::NumericalFailure);

        if (p.exercise==PdeExercise::American &&
            cfg.solver==PdeSolver::Psor)
        {
            x=u;
            x.front()=rhs.front();
            x.back()=rhs.back();
            bool converged=false;

            for (unsigned iteration=1;
                 iteration<=cfg.max_iterations;
                 ++iteration)
            {
                for (std::size_t i=1;i+1<n;++i) {
                    const double gs=
                        (rhs[i]-a[i]*x[i-1]-c[i]*x[i+1])/b[i];
                    const double candidate=
                        x[i]+cfg.omega*(gs-x[i]);

                    if (!std::isfinite(candidate))
                        return finish(PdeError::NumericalFailure);

                    x[i]=std::max(
                        detail::intrinsic(p.option,i*ds),
                        candidate);
                }

                out.residual=detail::lcp_residual(
                    x,a,b,c,rhs,p,out.s_max);

                if (!std::isfinite(out.residual))
                    return finish(PdeError::NumericalFailure);

                if (out.residual<=cfg.tolerance) {
                    out.max_iterations_used=std::max(
                        out.max_iterations_used,iteration);
                    converged=true;
                    break;
                }
            }

            if (!converged)
                return finish(PdeError::NoConvergence);

            u=x;
        } else {
            x=rhs;

            if (p.exercise==PdeExercise::American)
                for (std::size_t i=1;i+1<n;++i)
                    x[i]+=t.dt*lambda[i];

            if (!thomas(a,b,c,x))
                return finish(PdeError::NumericalFailure);

            u=x;

            if (p.exercise==PdeExercise::American) {
                for (std::size_t i=1;i+1<n;++i) {
                    const double g=
                        detail::intrinsic(p.option,i*ds);
                    const double candidate=x[i]-t.dt*lambda[i];

                    if (!std::isfinite(candidate))
                        return finish(PdeError::NumericalFailure);

                    u[i]=std::max(candidate,g);
                    lambda[i]=std::max(
                        0.0,lambda[i]+(g-x[i])/t.dt);
                }
            }

            out.residual=detail::lcp_residual(
                u,a,b,c,rhs,p,out.s_max);
        }

        if (!std::isfinite(out.residual) ||
            !std::all_of(
                lambda.begin(),lambda.end(),
                [](double v){return std::isfinite(v);}) ||
            !std::all_of(
                u.begin(),u.end(),
                [](double v){return std::isfinite(v);}))
            return finish(PdeError::NumericalFailure);
    }

    out.price=detail::interpolate(
        u,p.option.spot,out.s_max);

    return finish(
        std::isfinite(out.price)
            ?PdeError::None
            :PdeError::NumericalFailure);
}

PdeBatchResult price_pde_cpu_batch(
    std::span<const PdeRequest> requests,
    const PdeConfig& cfg)
{
    const auto begin=detail::HostClock::now();
    PdeBatchResult out;
    out.error=detail::validate_batch(requests,cfg);

    if (out.error==PdeError::None) {
        for (const auto& p:requests) {
            out.values.push_back(price_pde_cpu(p,cfg));

            if (!out.values.back().ok) {
                out.error=out.values.back().error;
                break;
            }
        }
    }

    out.ok=out.error==PdeError::None;
    out.total_ms=detail::host_elapsed_ms(
        begin,detail::HostClock::now());

    return out;
}

} // namespace qmc
