#ifndef QMC_PATHS_HPP
#define QMC_PATHS_HPP

#include "qmc/pricer.hpp"

#include <memory>

namespace qmc {

enum class Product {
    European,
    ArithmeticAsian,
    GeometricAsian,
    BarrierOut,
    FixedLookback,
    FloatingLookback
};

enum class BarrierDirection { Up, Down };
enum class Monitoring { Discrete, Continuous };

struct Contract {
    OptionSpec option{};
    Product product = Product::European;

    unsigned steps = 64;

    double barrier = 120.0;
    BarrierDirection direction = BarrierDirection::Up;
    Monitoring monitoring = Monitoring::Discrete;

    bool geometric_control = false;

    // Fixed in advance, never fitted on pricing paths.
    double control_beta = 1.0;
};

// Asians observe dt, 2*dt, ..., T.
// Lookbacks and barriers also observe S0.
// Continuous monitoring supports a single knock-out barrier only.
bool validate_contract(const Contract&, const MCConfig&, Error&);

double geometric_asian_price(const OptionSpec&, unsigned steps);

// Restricted oracle: continuous down-and-out call, B < S0 and B <= K.
double down_out_call_price(const OptionSpec&, double barrier);

// workers=0 selects hardware_concurrency(), with a fallback of one.
PriceResult price_cpu(
    const Contract&,
    const MCConfig&,
    unsigned workers = 1
);

// Owns GPU partial buffers and timing events.
// Not safe for concurrent calls.
// Use on the CUDA device that was current at construction.
class GpuWorkspace {
public:
    explicit GpuWorkspace(unsigned capacity = 4096);
    ~GpuWorkspace();

    GpuWorkspace(const GpuWorkspace&) = delete;
    GpuWorkspace& operator=(const GpuWorkspace&) = delete;

    PriceResult price(const Contract&, const MCConfig&);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qmc

#endif
