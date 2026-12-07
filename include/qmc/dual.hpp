#ifndef QMC_DUAL_HPP
#define QMC_DUAL_HPP
#include "qmc/bermudan.hpp"
#include <cstdint>
#include <memory>
#include <string_view>

namespace qmc {
struct DualConfig {
    std::size_t outer_paths{8192}; // Independent, unpaired outer observations.
    unsigned inner_paths{64}; // Even; conditional samples use antithetic pairs.
    std::uint64_t outer_seed{43},inner_seed{44};
    unsigned workers{1}; // CPU: zero selects hardware concurrency.
    unsigned blocks{}; // GPU: zero selects occupancy sizing; 128 threads/block.
};
enum class DualError { None,InvalidPolicy,InvalidConfig,ReusedSeed,NumericalFailure,WrongDevice };
inline constexpr std::string_view dual_error_message(DualError e) {
    switch(e) {
    case DualError::None:return "no error";
    case DualError::InvalidPolicy:return "invalid frozen policy";
    case DualError::InvalidConfig:return "invalid bounds budget or geometry";
    case DualError::ReusedSeed:return "training, outer and inner seeds must differ";
    case DualError::NumericalFailure:return "non-finite dual sample or statistics";
    case DualError::WrongDevice:return "workspace used on another device";
    }
    return "unknown dual error";
}
struct BoundEstimate { double value{},std_error{}; };
struct DualResult {
    bool ok{};
    DualError error{DualError::None};
    BoundEstimate lower,upper,gap,terminal_martingale,raw_policy;
    // Approximate joint 95% CLT envelope, conditional on the frozen policy.
    // lower uses the stopped martingale as a control; raw_policy does not.
    // The controlled lower observation is included in the dual maximum.
    double confidence_lower{},confidence_upper{};
    std::size_t observations{};
    unsigned blocks{};
    double kernel_ms{},total_ms{};
};
DualResult bermudan_bounds_cpu(const BermudanPolicy&,const DualConfig& = {});
// Default stream, synchronous, one caller/device. Retains device resources.
class DualWorkspace {
public:
    DualWorkspace();
    ~DualWorkspace();
    DualWorkspace(const DualWorkspace&)=delete;
    DualWorkspace& operator=(const DualWorkspace&)=delete;
    DualResult price(const BermudanPolicy&,const DualConfig& = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace qmc
#endif
