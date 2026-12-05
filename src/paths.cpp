#include "qmc/paths.hpp"
#include "qmc/black_scholes.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qmc {

bool validate_contract(
    const Contract& c,
    const MCConfig& cfg,
    Error& error
) {
    if (!validate(c.option, cfg, error)) {
        return false;
    }

    if (cfg.precision != Precision::Double) {
        error = Error::UnsupportedPrecision;
        return false;
    }

    const bool product_ok =
        c.product >= Product::European &&
        c.product <= Product::FloatingLookback;

    const bool barrier_ok =
        c.product != Product::BarrierOut ||
        (std::isfinite(c.barrier) &&
         c.barrier > 0 &&
         (c.direction == BarrierDirection::Up ||
          c.direction == BarrierDirection::Down));

    const bool monitoring_ok =
        c.monitoring == Monitoring::Discrete ||
        (c.monitoring == Monitoring::Continuous &&
         c.product == Product::BarrierOut);

    if (!product_ok ||
        c.steps == 0 ||
        c.steps > 65536 ||
        !barrier_ok ||
        !monitoring_ok ||
        !std::isfinite(c.control_beta) ||
        (c.geometric_control &&
         c.product != Product::ArithmeticAsian)) {
        error = Error::InvalidPathSpec;
        return false;
    }

    return true;
}

double geometric_asian_price(
    const OptionSpec& opt,
    unsigned steps
) {
    Error error{};

    if (!validate(opt, MCConfig{}, error) ||
        steps == 0 ||
        steps > 65536) {
        throw std::invalid_argument(
            "invalid geometric Asian oracle input"
        );
    }

    const double n = steps;

    const double mean_time =
        opt.maturity * (n + 1) / (2 * n);

    const double variance =
        opt.vol * opt.vol * opt.maturity *
        (n + 1) * (2 * n + 1) / (6 * n * n);

    const double mean =
        log(opt.spot) +
        (opt.rate - 0.5 * opt.vol * opt.vol) * mean_time;

    const double forward = exp(mean + 0.5 * variance);

    const double sign =
        opt.type == OptionType::Call ? 1.0 : -1.0;

    if (variance == 0) {
        return exp(-opt.rate * opt.maturity) *
            std::max(sign * (exp(mean) - opt.strike), 0.0);
    }

    const double root = sqrt(variance);
    const double d2 = (mean - log(opt.strike)) / root;

    return exp(-opt.rate * opt.maturity) * sign *
        (forward * norm_cdf(sign * (d2 + root)) -
         opt.strike * norm_cdf(sign * d2));
}

double down_out_call_price(
    const OptionSpec& opt,
    double barrier
) {
    Error error{};

    if (!validate(opt, MCConfig{}, error) ||
        opt.type != OptionType::Call ||
        !std::isfinite(barrier) ||
        barrier <= 0 ||
        barrier > opt.strike) {
        throw std::invalid_argument(
            "oracle needs a down-out call with 0 < B <= K"
        );
    }

    if (barrier >= opt.spot) {
        return 0;
    }

    auto reflected = opt;
    reflected.spot = barrier * (barrier / opt.spot);

    const double exponent =
        2 * (opt.rate - 0.5 * opt.vol * opt.vol) /
        (opt.vol * opt.vol);

    return std::max(
        0.0,
        black_scholes_price(opt) -
        pow(barrier / opt.spot, exponent) *
        black_scholes_price(reflected)
    );
}

} // namespace qmc
