# Next steps

## Completed milestones

The CUDA 12.6 target passed the full test suite and all four Compute Sanitizer
tools on the PDE and dual GPU suites. Production timings use steady_clock.
Two independently trained ATM-put policies were checked with three valuation
replicas each, at inner budgets 8, 32 and 128. The paired gaps narrowed and
CPU/GPU estimates agreed statistically. See [Primal-dual bounds](14-primal_dual.md)
for the results and limitations.

This closes the demonstrated Phase 8 validation milestone. It does not establish
coverage for every contract, training configuration or market regime. A Bermudan
upper bound applies to its exercise schedule, not continuous American exercise.
Numerical convergence, memory/race safety and timing consistency remain separate
claims. A future extension can study more exercise dates, moneyness, rates and
training replicas without changing the meaning of the existing bounds.

## Phase 9: C ABI and ferrumquant

Start with European batch pricing and a checked CPU fallback. Use opaque handles,
versioned C structures, caller-owned outputs and explicit errors. Specify units,
vega conventions, seed semantics, device ownership and partial-batch failures.
Catch C++ exceptions at the boundary. A Rust adapter can own handles through
RAII behind an optional GPU feature.

Proposed roles: cuPricer owns numerical execution; ferrumquant owns instruments,
curves, conventions and calibration; riskrt batches scenarios and aggregates
risk; ferrumdesk displays results; Faraday packages and deploys. Keep Planck and
Maxwell focused on execution and market data. These integrations are planned.

## Phase 10: forwards, discounting and SABR

Add explicit forward/discount-factor inputs, Black-76 and Bachelier references,
then CPU SABR smile evaluation, calibration and parameter sensitivities.
Specify normal/lognormal/shifted conventions, quote units and instrument scaling.
Validate ATM/limiting cases and fit stability. A smile approximation is not an
exact arbitrage-free oracle; swaption pricing also needs curves and an annuity.
Measure GPU value only on sufficiently large calibration/scenario batches.

## Later

Heston or SABR simulation, randomized Sobol, correlated multi-asset products,
richer exotics and early-exercise Greeks each need independent reference cases.
A vanilla SABR smile cannot simply replace constant volatility inside existing
Asian or barrier path simulation.

## Phase 9A implementation status

The C ABI, plain C example and CPU/CUDA paths are implemented for European
lognormal forward payoffs. This interface does not expose rates Bermudans,
Clewlow-Strickland paths or SABR simulation. Target CUDA execution and sanitizer
validation of the new API remain pending. See [C ABI](16-c_abi.md).

The supplied ferrumquant source already includes SABR smile formulas and
calibration in fq-core, plus FX smile integration. Reuse those foundations;
do not implement a duplicate calibration layer in cuPricer. Next add the isolated
FFI crate and safe optional Rust adapter. Remote gRPC serving is a later service
boundary, separate from the in-process C ABI.
