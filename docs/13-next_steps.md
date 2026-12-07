# Next steps

## Close Phase 7

The CUDA 12.6 target passed the full suite and all four PDE device checks.
Rebuild with the steady-clock policy and repeat one benchmark and the timing
probe before publishing performance comparisons. Keep numerical convergence,
memory/race safety and clock accuracy as separate claims.

## Phase 8: Bermudan primal-dual bounds

CPU and CUDA implementations now use a frozen policy and a sampled
martingale dual on the same exercise schedule, with paired endpoint/gap
statistics and a stopped-martingale lower control. Tests and local numerical
studies accompany the implementation. Target CUDA 12.6 execution and device
sanitizers remain pending. See [Primal-dual bounds](14-primal_dual.md).

Keep training/outer/inner streams separated. Finite endpoints need uncertainty;
a Bermudan upper bound does not bound continuous American exercise.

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
