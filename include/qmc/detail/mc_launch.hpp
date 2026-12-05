#ifndef QMC_DETAIL_MC_LAUNCH_HPP
#define QMC_DETAIL_MC_LAUNCH_HPP

#include <cstddef>

#include "qmc/option.hpp"
#include "qmc/mc_config.hpp"

namespace qmc {

struct MCResult {
    double price{};
    double std_error{};

    // Payoff evaluations, including both legs of an antithetic pair.
    std::size_t n_paths{};

    // Simulation and block reduction only, measured with CUDA events.
    double kernel_ms{};

    // Independent observations: paths in plain mode, pairs in antithetic mode.
    std::size_t n_observations{};

    // Allocation through cleanup, excluding input validation.
    double total_ms{};

    unsigned blocks{};
};

namespace detail {

MCResult launch_european_mc(const OptionSpec& opt, const MCConfig& cfg);

} // namespace detail
} // namespace qmc

#endif
