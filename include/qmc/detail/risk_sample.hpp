#ifndef QMC_DETAIL_RISK_SAMPLE_HPP
#define QMC_DETAIL_RISK_SAMPLE_HPP

#include "qmc/risk.hpp"
#include "qmc/detail/path_sample.hpp"

#ifdef __CUDACC__
#define QMC_RISK_HD __host__ __device__
#else
#define QMC_RISK_HD
#endif

namespace qmc::detail {

struct PreparedRisk {
    Evaluation evaluation;
    double control[3]{}; // Base, upper bump, lower bump.
    double control_derivative{};
};

bool validate_batch(
    std::span<const Position>,
    const MCConfig&,
    const Evaluation&,
    bool aggregate,
    Error&
);

PreparedRisk prepare_risk(const Contract&, const Evaluation&);
RiskResult first_result(BatchResult);

template<class Normal>
QMC_RISK_HD double pathwise_leg(
    const Contract& c,
    Metric metric,
    double control_derivative,
    Normal& normal,
    double shock_sign
) {
    const unsigned steps =
        c.product == Product::European ? 1 : c.steps;

    const double dt = c.option.maturity / steps;
    const double root_dt = sqrt(dt);
    const double sigma = c.option.vol;

    const double drift =
        (c.option.rate - .5 * sigma * sigma) * dt;

    double log_s = log(c.option.spot);
    double brownian = 0;
    double sum = 0;
    double sum_vega = 0;
    double log_sum = 0;
    double brownian_sum = 0;

    for (unsigned i = 0; i < steps; ++i) {
        const double increment =
            shock_sign * root_dt * normal();

        brownian += increment;
        log_s += drift + sigma * increment;

        const double s = exp(log_s);

        sum += s;
        sum_vega += s * (brownian - sigma * dt * (i + 1));
        log_sum += log_s;
        brownian_sum += brownian;
    }

    const double terminal = exp(log_s);
    const double geometric = exp(log_sum / steps);

    double underlying = terminal;
    double vega =
        terminal * (brownian - sigma * c.option.maturity);

    if (c.product == Product::ArithmeticAsian) {
        underlying = sum / steps;
        vega = sum_vega / steps;
    }

    if (c.product == Product::GeometricAsian) {
        underlying = geometric;
        vega = geometric * (
            brownian_sum / steps -
            sigma * dt * (steps + 1) / 2
        );
    }

    const double sign =
        c.option.type == OptionType::Call ? 1.0 : -1.0;

    const double discount =
        exp(-c.option.rate * c.option.maturity);

    const bool delta = metric == Metric::PathwiseDelta;

    double result =
        sign * (underlying - c.option.strike) > 0
            ? discount * sign *
                (delta ? underlying / c.option.spot : vega)
            : 0;

    if (c.geometric_control) {
        const double geo_tangent =
            delta
                ? geometric / c.option.spot
                : geometric * (
                    brownian_sum / steps -
                    sigma * dt * (steps + 1) / 2
                  );

        const double derivative =
            sign * (geometric - c.option.strike) > 0
                ? discount * sign * geo_tangent
                : 0;

        result -=
            c.control_beta * (derivative - control_derivative);
    }

    return result;
}

template<class Normal>
QMC_RISK_HD double risk_sample(
    const Contract& c,
    bool antithetic,
    const PreparedRisk& p,
    Normal& normal
) {
    const Metric metric = p.evaluation.metric;

    if (metric == Metric::Price) {
        return sample(c, antithetic, p.control[0], normal);
    }

    if (metric == Metric::PathwiseDelta ||
        metric == Metric::PathwiseVega) {
        Normal other = normal;

        const double a = pathwise_leg(
            c, metric, p.control_derivative, normal, 1
        );

        return antithetic
            ? .5 * (
                a + pathwise_leg(
                    c, metric, p.control_derivative, other, -1
                )
              )
            : a;
    }

    if (metric == Metric::LRDelta) {
        const double z = normal();
        const double root_t = sqrt(c.option.maturity);

        const double drift =
            (c.option.rate - .5 * c.option.vol * c.option.vol) *
            c.option.maturity;

        const double sign =
            c.option.type == OptionType::Call ? 1.0 : -1.0;

        const double scale =
            exp(-c.option.rate * c.option.maturity) /
            (c.option.spot * c.option.vol * root_t);

        const double a = positive(
            sign * (
                c.option.spot *
                exp(drift + c.option.vol * root_t * z) -
                c.option.strike
            )
        ) * z * scale;

        if (!antithetic) {
            return a;
        }

        const double b = positive(
            sign * (
                c.option.spot *
                exp(drift - c.option.vol * root_t * z) -
                c.option.strike
            )
        ) * (-z) * scale;

        return .5 * (a + b);
    }

    // Replay complete RNG states for common-random-number scenarios.
    Normal up_rng = normal;
    Normal down_rng = normal;

    const double base =
        sample(c, antithetic, p.control[0], normal);

    Contract up = c;
    Contract down = c;

    const double h =
        metric == Metric::FDVega
            ? p.evaluation.vol_bump
            : p.evaluation.spot_bump;

    if (metric == Metric::FDVega) {
        up.option.vol += h;
        down.option.vol -= h;
    } else {
        up.option.spot += h;
        down.option.spot -= h;
    }

    const double upper =
        sample(up, antithetic, p.control[1], up_rng);

    const double lower =
        sample(down, antithetic, p.control[2], down_rng);

    return metric == Metric::FDGamma
        ? ((upper - base) + (lower - base)) / (h * h)
        : (upper - lower) / (2 * h);
}

} // namespace qmc::detail

#undef QMC_RISK_HD

#endif
