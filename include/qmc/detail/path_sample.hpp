#ifndef QMC_DETAIL_PATH_SAMPLE_HPP
#define QMC_DETAIL_PATH_SAMPLE_HPP

#include "qmc/paths.hpp"

#include <cmath>

#ifdef __CUDACC__
#define QMC_PATH_HD __host__ __device__
#else
#define QMC_PATH_HD
#endif

namespace qmc::detail {

QMC_PATH_HD inline double positive(double x) {
    return x > 0 ? x : 0;
}

struct PathState {
    double log_spot;
    double sum = 0;
    double log_sum = 0;
    double minimum;
    double maximum;
    double survival = 1;

    QMC_PATH_HD explicit PathState(double spot)
        : log_spot(log(spot)),
          minimum(spot),
          maximum(spot) {}

    QMC_PATH_HD void check_initial(const Contract& c) {
        if (c.product == Product::BarrierOut &&
            ((c.direction == BarrierDirection::Up &&
              maximum >= c.barrier) ||
             (c.direction == BarrierDirection::Down &&
              minimum <= c.barrier))) {
            survival = 0;
        }
    }

    QMC_PATH_HD void advance(
        const Contract& c,
        double increment,
        double variance
    ) {
        const double previous = log_spot;
        log_spot += increment;

        const double spot = exp(log_spot);

        sum += spot;
        log_sum += log_spot;

        minimum = spot < minimum ? spot : minimum;
        maximum = spot > maximum ? spot : maximum;

        if (c.product != Product::BarrierOut || survival == 0) {
            return;
        }

        const double h = log(c.barrier);

        const double a =
            c.direction == BarrierDirection::Up
                ? h - previous
                : previous - h;

        const double b =
            c.direction == BarrierDirection::Up
                ? h - log_spot
                : log_spot - h;

        if (a <= 0 || b <= 0) {
            survival = 0;
        } else if (c.monitoring == Monitoring::Continuous) {
            survival *= -expm1(-2 * a * b / variance);
        }
    }

    QMC_PATH_HD double payoff(
        const Contract& c,
        unsigned steps,
        double control_mean
    ) const {
        const double terminal = exp(log_spot);

        const double sign =
            c.option.type == OptionType::Call ? 1.0 : -1.0;

        const double strike = c.option.strike;
        const double discount =
            exp(-c.option.rate * c.option.maturity);

        double value = 0;

        switch (c.product) {
            case Product::European:
                value = positive(sign * (terminal - strike));
                break;

            case Product::ArithmeticAsian:
                value = positive(sign * (sum / steps - strike));
                break;

            case Product::GeometricAsian:
                value = positive(
                    sign * (exp(log_sum / steps) - strike)
                );
                break;

            case Product::BarrierOut:
                value =
                    survival * positive(sign * (terminal - strike));
                break;

            case Product::FixedLookback:
                value =
                    c.option.type == OptionType::Call
                        ? positive(maximum - strike)
                        : positive(strike - minimum);
                break;

            case Product::FloatingLookback:
                value =
                    c.option.type == OptionType::Call
                        ? positive(terminal - minimum)
                        : positive(maximum - terminal);
                break;
        }

        value *= discount;

        if (c.geometric_control) {
            const double geometric = discount * positive(
                sign * (exp(log_sum / steps) - strike)
            );

            value -= c.control_beta * (geometric - control_mean);
        }

        return value;
    }
};

// Both antithetic legs consume the same normal with opposite signs.
template<class Normal>
QMC_PATH_HD double sample(
    const Contract& c,
    bool antithetic,
    double control_mean,
    Normal& normal
) {
    const unsigned steps =
        c.product == Product::European ? 1 : c.steps;

    const double dt = c.option.maturity / steps;
    const double variance = c.option.vol * c.option.vol * dt;

    const double drift =
        (c.option.rate - 0.5 * c.option.vol * c.option.vol) * dt;

    const double diffusion = sqrt(variance);

    PathState a(c.option.spot);
    PathState b(c.option.spot);

    a.check_initial(c);
    b.check_initial(c);

    for (unsigned step = 0; step < steps; ++step) {
        const double z = normal();

        a.advance(c, drift + diffusion * z, variance);

        if (antithetic) {
            b.advance(c, drift - diffusion * z, variance);
        }
    }

    const double value = a.payoff(c, steps, control_mean);

    return antithetic
        ? 0.5 * (value + b.payoff(c, steps, control_mean))
        : value;
}

} // namespace qmc::detail

#undef QMC_PATH_HD

#endif
