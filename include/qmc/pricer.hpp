#ifndef QMC_PRICER_HPP
#define QMC_PRICER_HPP

#include <bit>
#include <cmath>
#include <string_view>

#include "qmc/detail/mc_launch.hpp"

namespace qmc {

enum class Error {
    InvalidSpot,
    InvalidStrike,
    InvalidVolatility,
    InvalidMaturity,
    NoPaths,
    InvalidBlockSize,
    InvalidRate,
    InvalidOptionType,
    InvalidAntitheticCount,
    InvalidMode,
    InvalidPathSpec,
    UnsupportedPrecision,
    InvalidWorkerCount,
    NumericalFailure,
    InvalidRiskRequest,
    InvalidPortfolio,
};

[[nodiscard]] constexpr std::string_view error_message(Error e) noexcept {
    switch (e) {
        case Error::InvalidSpot:
            return "spot must be finite and positive";
        case Error::InvalidStrike:
            return "strike must be finite and positive";
        case Error::InvalidVolatility:
            return "volatility must be finite and positive";
        case Error::InvalidMaturity:
            return "maturity must be finite and positive";
        case Error::NoPaths:
            return "at least two paths are required";
        case Error::InvalidBlockSize:
            return "block size must be a supported power of two";
        case Error::InvalidRate:
            return "rate must be finite";
        case Error::InvalidOptionType:
            return "invalid option type";
        case Error::InvalidAntitheticCount:
            return "antithetic mode needs an even path count >= 4";
        case Error::InvalidMode:
            return "invalid precision or reduction mode";
        case Error::InvalidPathSpec:
            return "invalid product, monitoring convention, steps, barrier, or control";
        case Error::UnsupportedPrecision:
            return "the path and CPU engines currently require double precision";
        case Error::InvalidWorkerCount:
            return "CPU workers must be in [0, 1024]";
        case Error::NumericalFailure:
            return "non-finite pricing statistics";
        case Error::InvalidRiskRequest:
            return "invalid or unsupported Greek estimator or bump";
        case Error::InvalidPortfolio:
            return "invalid batch or incompatible portfolio models";
    }

    return "unknown error";
}

struct PriceResult {
    bool ok{};
    MCResult value{};
    Error error{};
};

inline bool validate(
    const OptionSpec& opt,
    const MCConfig& cfg,
    Error& error
) {
    auto reject = [&](Error e) {
        error = e;
        return false;
    };

    if (!std::isfinite(opt.spot) || opt.spot <= 0) {
        return reject(Error::InvalidSpot);
    }

    if (!std::isfinite(opt.strike) || opt.strike <= 0) {
        return reject(Error::InvalidStrike);
    }

    if (!std::isfinite(opt.vol) || opt.vol <= 0) {
        return reject(Error::InvalidVolatility);
    }

    if (!std::isfinite(opt.maturity) || opt.maturity <= 0) {
        return reject(Error::InvalidMaturity);
    }

    if (!std::isfinite(opt.rate)) {
        return reject(Error::InvalidRate);
    }

    if (opt.type != OptionType::Call && opt.type != OptionType::Put) {
        return reject(Error::InvalidOptionType);
    }

    if (cfg.n_paths < 2) {
        return reject(Error::NoPaths);
    }

    if (cfg.antithetic && (cfg.n_paths < 4 || cfg.n_paths % 2 != 0)) {
        return reject(Error::InvalidAntitheticCount);
    }

    if (!std::has_single_bit(cfg.threads_per_block) ||
        cfg.threads_per_block < 32 ||
        cfg.threads_per_block > 1024) {
        return reject(Error::InvalidBlockSize);
    }

    if ((cfg.precision != Precision::Float &&
         cfg.precision != Precision::Double) ||
        (cfg.reduction != Reduction::Shared &&
         cfg.reduction != Reduction::Warp)) {
        return reject(Error::InvalidMode);
    }

    return true;
}

[[nodiscard]] inline PriceResult
price_european(const OptionSpec& opt, const MCConfig& cfg) {
    Error error{};

    if (!validate(opt, cfg, error)) {
        return {false, {}, error};
    }

    return {true, detail::launch_european_mc(opt, cfg), {}};
}

} // namespace qmc

#endif
