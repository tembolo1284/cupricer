#ifndef QMC_BERMUDAN_HPP
#define QMC_BERMUDAN_HPP

#include "qmc/option.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace qmc {

// Vanilla exercise under constant-rate GBM without dividends.
struct BermudanContract {
    OptionSpec option{100, 100, .05, .2, 1, OptionType::Put};
    std::uint32_t steps{50};
    // Strictly increasing indices below steps. Maturity is implicit.
    // Include 0 to permit immediate exercise. Empty means European exercise.
    std::vector<std::uint32_t> exercise_steps{5,10,15,20,25,30,35,40,45};
};

struct BermudanTrainingConfig {
    std::size_t n_paths{65536};
    std::uint64_t seed{42};
    unsigned degree{2}; // Polynomial degree in [0, 3].
    // Limits the stored exercise-date spot matrix, not total process memory.
    std::size_t max_matrix_bytes{512ULL*1024*1024};
};

struct BermudanValuationConfig {
    std::size_t n_paths{262144}; // Payoff evaluations, not pair count.
    std::uint64_t seed{43};     // Must differ from the training seed.
    bool antithetic{true};
    unsigned workers{1};       // CPU: 0 chooses hardware concurrency.
    unsigned threads_per_block{128}; // CUDA: 32, 64, 128, or 256.
    unsigned blocks{0};        // CUDA: 0 chooses an occupancy-based grid.
};

struct ExerciseRule {
    std::uint32_t step{};
    unsigned degree{};
    double center{}; // Mean training S/K for in-the-money paths.
    double scale{1}; // Standard deviation, or 1 for constant fits.
    std::array<double,4> coefficients{}; // Ascending powers of scaled S/K.
    std::size_t regression_paths{};
    bool enabled{}; // No training ITM paths means continue at this date.
};

// Public for inspection. Valuation validates manually constructed policies.
struct BermudanPolicy {
    BermudanContract contract{};
    std::uint64_t training_seed{};
    std::size_t training_paths{};
    std::vector<ExerciseRule> rules{};
};

enum class BermudanError : std::uint8_t {
    None,
    InvalidContract,
    InvalidSchedule,
    InvalidTrainingConfig,
    MatrixBudgetExceeded,
    InvalidPolicy,
    InvalidValuationConfig,
    ReusedTrainingSeed,
    NumericalFailure,
};

[[nodiscard]] constexpr std::string_view
bermudan_error_message(BermudanError e) noexcept {
    switch (e) {
        case BermudanError::None: return "no error";
        case BermudanError::InvalidContract: return "invalid Bermudan contract";
        case BermudanError::InvalidSchedule: return "invalid exercise grid or schedule";
        case BermudanError::InvalidTrainingConfig: return "invalid training count or polynomial degree";
        case BermudanError::MatrixBudgetExceeded: return "exercise-date matrix exceeds training budget";
        case BermudanError::InvalidPolicy: return "invalid exercise policy";
        case BermudanError::InvalidValuationConfig: return "invalid valuation count, workers, or launch geometry";
        case BermudanError::ReusedTrainingSeed: return "valuation seed must differ from training seed";
        case BermudanError::NumericalFailure: return "non-finite simulation, regression, or statistics";
    }
    return "unknown Bermudan error";
}

struct BermudanTrainingResult {
    bool ok{};
    BermudanPolicy policy{};
    double training_value{}; // In-sample diagnostic, not a valuation estimate.
    std::size_t degree_reductions{};
    double total_ms{};
    BermudanError error{BermudanError::None};
};

struct BermudanResult {
    bool ok{};
    double price{};
    double std_error{}; // Conditional on this frozen policy.
    std::size_t n_observations{};
    double kernel_ms{};
    double total_ms{};
    BermudanError error{BermudanError::None};
};

// Serial CPU backward induction using scaled polynomial Householder QR.
// Training paths are unpaired. Allocation failures can throw.
[[nodiscard]] BermudanTrainingResult train_bermudan(
    const BermudanContract&, const BermudanTrainingConfig& = {});

// Independent forward valuation. CPU work uses deterministic chunk merging.
[[nodiscard]] BermudanResult price_bermudan_cpu(
    const BermudanPolicy&, const BermudanValuationConfig& = {});

// Synchronous default-stream valuation of a CPU-trained policy.
// Retains buffers; use on its construction device, from one caller at a time.
class BermudanWorkspace {
public:
    BermudanWorkspace();
    ~BermudanWorkspace();
    BermudanWorkspace(const BermudanWorkspace&) = delete;
    BermudanWorkspace& operator=(const BermudanWorkspace&) = delete;
    [[nodiscard]] BermudanResult price(
        const BermudanPolicy&, const BermudanValuationConfig& = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qmc
#endif
