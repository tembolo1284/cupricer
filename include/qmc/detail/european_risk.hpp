#ifndef QMC_DETAIL_EUROPEAN_RISK_HPP
#define QMC_DETAIL_EUROPEAN_RISK_HPP

#include "qmc/risk.hpp"

#include <cmath>

#ifdef __CUDACC__
#define QMC_EURO_HD __host__ __device__
#else
#define QMC_EURO_HD
#endif

namespace qmc::detail {

struct EuropeanModel {
    double spot{};
    double sigma{};
    double maturity{};
    double root_t{};
    double discount{};
    double drift{};
    double diffusion{};
    double spot_bump{};
    double vol_bump{};
};

inline EuropeanModel european_model(
    const OptionSpec& o,
    const Evaluation& e
) {
    return {
        o.spot,
        o.vol,
        o.maturity,
        std::sqrt(o.maturity),
        std::exp(-o.rate * o.maturity),
        (o.rate - .5 * o.vol * o.vol) * o.maturity,
        o.vol * std::sqrt(o.maturity),
        e.spot_bump,
        e.vol_bump
    };
}

inline bool shared_european_model(
    std::span<const Position> positions
) {
    if (positions.empty()) {
        return false;
    }

    const auto& first = positions.front().contract.option;

    for (const auto& position : positions) {
        const auto& o = position.contract.option;

        if (position.contract.product != Product::European ||
            o.spot != first.spot ||
            o.rate != first.rate ||
            o.vol != first.vol ||
            o.maturity != first.maturity) {
            return false;
        }
    }

    return true;
}

struct EuropeanLeg {
    double terminal{};
    double upper{};
    double lower{};
    double tangent{};
    double score{};
};

struct EuropeanDraw {
    EuropeanLeg legs[2];
};

template<Metric M, class Normal>
QMC_EURO_HD EuropeanDraw european_draw(
    const EuropeanModel& m,
    bool antithetic,
    Normal& normal
) {
    EuropeanDraw result{};

    const double z = normal();
    const unsigned count = antithetic ? 2 : 1;

    for (unsigned i = 0; i < count; ++i) {
        const double shock = i == 0 ? z : -z;

        const double factor =
            exp(m.drift + m.diffusion * shock);

        auto& leg = result.legs[i];

        leg.terminal = m.spot * factor;

        if constexpr (
            M == Metric::FDDelta ||
            M == Metric::FDGamma
        ) {
            leg.upper = (m.spot + m.spot_bump) * factor;
            leg.lower = (m.spot - m.spot_bump) * factor;
        }

        if constexpr (M == Metric::FDVega) {
            const double h = m.vol_bump;

            // Reuse the base drift without recovering the interest rate.
            leg.upper = m.spot * exp(
                m.drift -
                (m.sigma * h + .5 * h * h) * m.maturity +
                (m.sigma + h) * m.root_t * shock
            );

            leg.lower = m.spot * exp(
                m.drift +
                (m.sigma * h - .5 * h * h) * m.maturity +
                (m.sigma - h) * m.root_t * shock
            );
        }

        if constexpr (M == Metric::PathwiseDelta) {
            leg.tangent = factor;
        }

        if constexpr (M == Metric::PathwiseVega) {
            leg.tangent = leg.terminal * (
                m.root_t * shock -
                m.sigma * m.maturity
            );
        }

        if constexpr (M == Metric::LRDelta) {
            leg.score =
                shock / (m.spot * m.sigma * m.root_t);
        }
    }

    return result;
}

QMC_EURO_HD inline double euro_positive(double x) {
    return x > 0 ? x : 0;
}

template<Metric M>
QMC_EURO_HD double european_value(
    const Position& position,
    const EuropeanModel& m,
    const EuropeanDraw& draw,
    bool antithetic
) {
    const double sign =
        position.contract.option.type == OptionType::Call
            ? 1.0
            : -1.0;

    const double strike = position.contract.option.strike;

    double total = 0;

    for (unsigned i = 0; i < (antithetic ? 2u : 1u); ++i) {
        const auto& leg = draw.legs[i];

        const double payoff =
            euro_positive(sign * (leg.terminal - strike));

        double value = payoff;

        if constexpr (M == Metric::FDDelta) {
            value = (
                euro_positive(sign * (leg.upper - strike)) -
                euro_positive(sign * (leg.lower - strike))
            ) / (2 * m.spot_bump);
        }

        if constexpr (M == Metric::FDGamma) {
            value = (
                (euro_positive(sign * (leg.upper - strike)) - payoff) +
                (euro_positive(sign * (leg.lower - strike)) - payoff)
            ) / (m.spot_bump * m.spot_bump);
        }

        if constexpr (M == Metric::FDVega) {
            value = (
                euro_positive(sign * (leg.upper - strike)) -
                euro_positive(sign * (leg.lower - strike))
            ) / (2 * m.vol_bump);
        }

        if constexpr (
            M == Metric::PathwiseDelta ||
            M == Metric::PathwiseVega
        ) {
            value =
                sign * (leg.terminal - strike) > 0
                    ? sign * leg.tangent
                    : 0;
        }

        if constexpr (M == Metric::LRDelta) {
            value = payoff * leg.score;
        }

        total += value;
    }

    return m.discount * total * (antithetic ? .5 : 1.0);
}

} // namespace qmc::detail

#undef QMC_EURO_HD

#endif
