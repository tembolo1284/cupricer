#ifndef QMC_MC_CONFIG_HPP
#define QMC_MC_CONFIG_HPP

#include <cstddef>
#include <cstdint>

namespace qmc {

enum class Reduction { Shared, Warp };

// Float payoff arithmetic uses double statistical accumulation.
enum class Precision { Float, Double };

struct MCConfig {
    std::size_t n_paths = 1'000'000;
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;

    unsigned threads_per_block = 256;
    unsigned blocks = 0; // Zero selects an occupancy-based grid.

    Reduction reduction = Reduction::Warp;
    Precision precision = Precision::Double;

    // Counts payoff evaluations. Pair averages are independent observations.
    // Antithetic mode requires an even path count >= 4.
    bool antithetic = false;
};

} // namespace qmc

#endif
