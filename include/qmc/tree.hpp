#ifndef QMC_TREE_HPP
#define QMC_TREE_HPP

#include <cstdint>
#include <string_view>
#include <vector>

#include "qmc/option.hpp"

namespace qmc {

enum class ExerciseStyle : std::uint8_t {
    European,
    Bermudan,
    American,
};

// Cox-Ross-Rubinstein tree under constant-rate GBM, without dividends.
struct TreeConfig {
    std::uint32_t steps{1024};
    ExerciseStyle exercise{ExerciseStyle::European};

    // Bermudan exercise indices on the tree grid, strictly increasing.
    // Index 0 explicitly permits immediate exercise. Maturity is implicit,
    // so listed indices must be smaller than steps. An empty Bermudan
    // schedule permits exercise only at maturity.
    // European and American requests must leave this vector empty.
    std::vector<std::uint32_t> exercise_steps{};
};

enum class TreeError : std::uint8_t {
    None,
    InvalidContract,
    InvalidSteps,
    InvalidExerciseStyle,
    InvalidExerciseSchedule,
    InvalidProbability,
    NumericalFailure,
};

[[nodiscard]] constexpr std::string_view
tree_error_message(TreeError error) noexcept {
    switch (error) {
        case TreeError::None:
            return "no error";
        case TreeError::InvalidContract:
            return "invalid contract or market parameters";
        case TreeError::InvalidSteps:
            return "tree steps must be positive";
        case TreeError::InvalidExerciseStyle:
            return "invalid exercise style";
        case TreeError::InvalidExerciseSchedule:
            return "exercise schedule must match the style and tree grid";
        case TreeError::InvalidProbability:
            return "CRR probability is outside [0, 1]; increase tree steps";
        case TreeError::NumericalFailure:
            return "non-finite tree intermediate or price";
    }
    return "unknown tree error";
}

struct TreeResult {
    bool ok{};
    double price{};
    TreeError error{TreeError::None};
};

// Uses O(steps) memory and O(steps squared) work for positive volatility.
// Spot and strike must be finite and positive. Rate must be finite.
// Volatility and maturity may be zero, but must be finite and nonnegative.
// Zero maturity returns intrinsic value after validating the request.
// Zero volatility follows the deterministic risk-neutral price path.
// American exercise includes time zero and every tree date.
//
// The result is a grid approximation, not an unbiased analytic oracle.
// There is no Monte Carlo standard error. Assess discretization error
// through grid refinement, keeping Bermudan exercise dates aligned.
// Allocation failures propagate as standard allocation exceptions.
[[nodiscard]] TreeResult
price_binomial(const OptionSpec& option, const TreeConfig& config = {});

} // namespace qmc

#endif
