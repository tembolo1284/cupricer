#ifndef QMC_RISK_HPP
#define QMC_RISK_HPP

#include "qmc/paths.hpp"

#include <span>
#include <vector>

namespace qmc {

enum class Metric {
    Price,
    FDDelta,
    FDGamma,
    FDVega,
    PathwiseDelta,
    PathwiseVega,
    LRDelta
};

struct Evaluation {
    Metric metric = Metric::Price;

    double spot_bump = .1;   // Absolute spot units.
    double vol_bump = .001;  // Volatility in decimal units.
};

struct AnalyticGreeks {
    double price{};
    double delta{};
    double gamma{};
    double vega{};
};

AnalyticGreeks european_greeks(const OptionSpec&);

AnalyticGreeks geometric_asian_greeks(
    const OptionSpec&,
    unsigned steps
);

struct Estimate {
    double value{};
    double std_error{};
};

struct RiskResult {
    bool ok{};
    Estimate estimate{};
    std::size_t n_observations{};
    double kernel_ms{};
    double total_ms{};
    Error error{};
};

struct Position {
    Contract contract;
    double quantity = 1;
};

struct BatchResult {
    bool ok{};

    // Per-unit estimates in input order.
    std::vector<Estimate> contracts;

    // Quantity-weighted estimate with covariance included.
    Estimate portfolio{};
    bool has_portfolio{};

    std::size_t n_observations{};
    double kernel_ms{};
    double total_ms{};
    Error error{};
};

// Aggregation requires Europeans on one common GBM model.
// Batch items use common shocks. Maximum 256 positions per call.
BatchResult risk_batch_cpu(
    std::span<const Position>,
    const MCConfig&,
    const Evaluation&,
    unsigned workers = 1,
    bool aggregate = false
);

RiskResult risk_cpu(
    const Contract&,
    const MCConfig&,
    const Evaluation&,
    unsigned workers = 1
);

// Separate from the Phase 3 workspace.
// Supports block sizes of 32, 64, 128, and 256.
class RiskWorkspace {
public:
    explicit RiskWorkspace(unsigned capacity = 4096);
    ~RiskWorkspace();

    RiskWorkspace(const RiskWorkspace&) = delete;
    RiskWorkspace& operator=(const RiskWorkspace&) = delete;

    BatchResult batch(
        std::span<const Position>,
        const MCConfig&,
        const Evaluation&,
        bool aggregate = false,
        bool optimize = true
    );

    RiskResult estimate(
        const Contract&,
        const MCConfig&,
        const Evaluation&,
        bool optimize = true
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qmc

#endif
