#ifndef QMC_PDE_HPP
#define QMC_PDE_HPP

#include "qmc/option.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace qmc {

enum class PdeExercise { European, American };
enum class PdeSolver { Splitting, Psor };

enum class PdeError {
    None,
    InvalidContract,
    InvalidConfig,
    InvalidBatch,
    UnsupportedSolver,
    NumericalFailure,
    NoConvergence
};

inline constexpr std::string_view pde_error_message(PdeError e) {
    switch (e) {
    case PdeError::None:
        return "no error";
    case PdeError::InvalidContract:
        return "invalid contract";
    case PdeError::InvalidConfig:
        return "invalid PDE grid or solver configuration";
    case PdeError::InvalidBatch:
        return "empty or oversized PDE batch";
    case PdeError::UnsupportedSolver:
        return "GPU supports splitting only";
    case PdeError::NumericalFailure:
        return "non-finite PDE intermediate or invalid pivot";
    case PdeError::NoConvergence:
        return "PSOR residual did not converge";
    }
    return "unknown PDE error";
}

struct PdeRequest {
    OptionSpec option;
    PdeExercise exercise{PdeExercise::American};
};

struct PdeConfig {
    unsigned space_steps{400}; // Intervals; there are space_steps+1 nodes.
    unsigned time_steps{400};
    double s_max{}; // Zero selects 4*max(spot,strike) separately per request.
    bool rannacher{true}; // First two full steps become four implicit half steps.
    PdeSolver solver{PdeSolver::Splitting};
    double tolerance{1e-10}; // PSOR residual divided by max(1,strike,s_max).
    double omega{1.2};
    unsigned max_iterations{10000};
};

struct PdeResult {
    bool ok{};
    double price{},total_ms{},s_max{},residual{}; // GPU scalar total_ms is unassigned (zero).
    unsigned max_iterations_used{};
    PdeError error{PdeError::None};
    std::vector<double> grid; // Node values at valuation time, including endpoints.
};

struct PdeBatchResult {
    bool ok{};
    PdeError error{PdeError::None};
    double total_ms{},device_ms{}; // Device interval includes assembly/solve/update.
    std::vector<PdeResult> values;
};

// GBM without dividends. No MC standard error and no certified price bound.
// CPU supports IT splitting and an independent PSOR obstacle solve.
PdeResult price_pde_cpu(
    const PdeRequest&,
    const PdeConfig& = {});

PdeBatchResult price_pde_cpu_batch(
    std::span<const PdeRequest>,
    const PdeConfig& = {});

// Synchronous default-stream workspace. One device and caller at a time.
// Runtime device failures retain CUDA_CHECK handling; cuSPARSE errors throw.
class PdeWorkspace {
public:
    PdeWorkspace();
    ~PdeWorkspace();

    PdeWorkspace(const PdeWorkspace&)=delete;
    PdeWorkspace& operator=(const PdeWorkspace&)=delete;

    PdeBatchResult price(
        std::span<const PdeRequest>,
        const PdeConfig& = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qmc

#endif
