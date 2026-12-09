# Architecture

## APIs and compatibility

Phase 2 `price_european` and Phase 3 `price_cpu`/`GpuWorkspace` remain available.

Phase 4 adds `risk_cpu`, `risk_batch_cpu`, and a separate `RiskWorkspace`.

Phase 5 adds `price_binomial`, `train_bermudan`, `price_bermudan_cpu`, and
`BermudanWorkspace`. These use separate contract, configuration, and result types.
Risk results use `estimate.value`, rather than overloading a price field.

An `Evaluation` selects one metric per call.
`Position` adds a quantity to a contract.

Batch contract estimates are per unit.
The optional portfolio output uses quantities.

Path/risk engines require double precision.
Risk calls accept block sizes of 32, 64, 128, or 256.
Phase 2/3 retain their previous limits up to 1024.

## File responsibilities

| File | Responsibility |
| --- | --- |
| `build.sh` | Profiles, build, test, launch, cleanup |
| `paths.hpp`, `paths.cpp` | Contracts, validation, path-price references |
| `detail/path_sample.hpp` | CPU/device path pricing and payoff rules |
| `detail/moments.hpp` | Mergeable Welford statistics |
| `detail/cpu_normal.hpp` | Shared CPU Random123/Box-Muller implementation |
| `cpu_pricer.cpp`, `path_pricer.cu` | Phase 3 scheduling and workspaces |
| `risk.hpp` | Metrics, estimates, batches, analytical Greek APIs |
| `detail/risk_sample.hpp` | CPU/device Greek observations and RNG replay |
| `risk.cpp` | Greek references, risk validation, CPU risk scheduling |
| `risk.cu` | Batched GPU risk kernel and workspace |
| `tree.hpp`, `tree.cpp` | Independent CRR reference and deterministic limits |
| `bermudan.hpp`, `bermudan.cpp` | Exercise policies, CPU training and valuation |
| `detail/least_squares.hpp` | Small polynomial Householder QR |
| `detail/bermudan_sample.hpp` | Shared forward policy decisions and cash flows |
| `bermudan.cu` | Observation-indexed CUDA policy valuation |
| `bermudan_demo.cpp` | Independent valuation and aligned tree refinement |
| `benchmarks/exercise_study.cpp` | Repeated-policy experiments and CSV output |
| `detail/exercise_study.hpp` | Study profiles, aligned schedules and summary statistics |
| `risk_benchmark.cpp` | Estimators, bump sweeps, batch/individual timing |

`qmc_cpu` contains analytics and CPU implementations.
`qmc` adds CUDA code.

Exact dependency pins and release labels are listed in README and CMake.

## CPU execution

Observations use fixed chunks of 2048.
Workers claim chunks with a relaxed atomic counter and own local accumulators.

Joining publishes results before an index-ordered final merge.
Worker count changes scheduling, not RNG mapping or merge order.
Thread startup and joining are included in timings.

Random123 Philox uses the seed as key and observation/draw-block IDs
as counter. Open-interval uniforms are transformed with Box-Muller.

Phase 3 and Phase 4 share this implementation, preserving the existing
CPU stream mapping.

## GPU execution

Phase 2 through Phase 4 cuRAND kernels assign subsequences by global thread ID.
A thread processes observations in a grid-stride loop.
Geometry changes can change samples.

CPU/GPU transforms and mappings differ; compare statistically.

The generic risk grid has one dimension for observation blocks and one for
batch items. Its optional portfolio row replays identical RNG states across
positions. It remains the reference implementation and fallback for mixed
models/products.

When all positions are Europeans on one spot/rate/volatility/maturity model,
the default GPU path specializes the metric at compile time. For each observation
it generates a terminal scenario and any bumps once, then applies the portfolio's
strikes, call/put types, and quantities to those shared values. No per-contract
RNG state copies or repeated exponentials are needed inside that portfolio loop.
Marginal rows still simulate independently. All rows use matching random streams.

`RiskWorkspace::batch(..., aggregate, optimize)` and
`estimate(..., optimize)` accept a final `optimize` flag, default true. False
forces the generic reference. Mixed batches fall back automatically. Fix a nonzero
block count when comparing outputs: automatic occupancy differs between kernels
and can change the RNG assignment. Algebraic simplification changes floating-point
rounding, so differential tests use numerical tolerances rather than bit equality.

The specialized path and reference share the Welford block-reduction helper in
`detail/device_moments.cuh`. `detail/european_risk.hpp` holds the CPU/device scenario
and payoff functions, tested independently of GPU execution.

## Estimator state

Generic finite differences copy the complete RNG state before evaluating
base/up/down. Each copy replays the same shocks, including antithetic
pairing. Optimized Europeans construct bumped terminal scenarios from the same
normal draw directly. Neither implementation stores a full path matrix.

Pathwise estimators maintain Brownian and tangent sums.
Likelihood-ratio delta uses the European terminal normal and density score.

Arithmetic-Asian controls differentiate their analytical geometric
expectation as well as their sampled geometric payoff. Beta remains fixed.

Every estimator emits one scalar observation accumulated with Welford
statistics. Its SE includes bump covariance and pair correlation.

## Portfolio semantics

A batch may contain different supported products when aggregation
is disabled.

Optional aggregation requires Europeans with identical spot, rate,
volatility, and maturity. Strikes, call/put type, and quantities can differ.

A portfolio observation is the weighted sum under common shocks.
Its variance includes covariance. Do not sum marginal standard errors
or their squares.

Portfolio Greeks describe a common spot or volatility shift to that model.
This is not a multi-underlying correlation model.

## Workspace ownership and timing

All GPU workspace types own device buffers, host partials, and events.
They grow when needed, retain capacity, run synchronously on the default
stream, and are not safe for concurrent use.

Use each on its construction device.

Risk total time includes request preparation, input upload, execution,
partial transfer, and host merging. It excludes workspace construction
and destruction.

Kernel time excludes transfers and host work.
Kernel and total medians need not come from the same repetition.

Invalid inputs and non-finite statistics return errors.
CUDA failures abort through `CUDA_CHECK`.
Allocation, thread creation, or oracle calls can throw.

Finite inputs do not guarantee stability at extreme magnitudes.

## Validation

Phase 3 passed on the CUDA 12.6 setup.

Phase 4 CPU checks include analytical Greeks, finite-difference analytical
targets, Asian controls, reproducibility, and portfolios that cancel or
scale both value and uncertainty.

Phase 4 GPU tests and all four sanitizer tools passed on the target CUDA 12.6
setup. Phase 5 tests and all four tools also passed on the Bermudan GPU suite.

Optimized/reference checks cover every metric, paired/unpaired sampling, reductions,
partial blocks, maximum batch capacity, mixed-model fallback, and several seeds.
CPU observation checks also verify RNG consumption and portfolio standard errors.
See [Validation](11-validation.md) for execution and profiling instructions.

Shared payoff code means CPU/GPU agreement is insufficient by itself.
Statistical gates retain a nonzero false-alarm probability.

## Build orchestration

The script pins CUDA 12.6 without changing system-wide links.
CPU/system profiles and debug builds use separate directories.

Build includes configuration.
Run, test, benchmark, risk, bermudan, and study use existing outputs.
Clean preserves the CMake cache.

## Early-exercise data flow

`BermudanContract` specifies a uniform integer time grid and strictly increasing
pre-maturity exercise indices. Maturity is implicit. Time zero is exercisable
only when index zero is listed. An empty schedule has European exercise.

Training is serial CPU work. Exact GBM transitions generate an exercise-date
matrix with one column per path and one row per exercise date, including
maturity. Non-exercise grid points need not be simulated for vanilla contracts.
The matrix budget limits this matrix, not every allocation in the training call.

Backward induction discounts each path's selected future cash flow to the current
date. Only in-the-money paths enter the regression. S/K is centered and scaled;
a degree-zero through degree-three polynomial is fitted using Householder QR.
Numerically deficient fits retry lower degrees. No ITM observations means that
rule is disabled and valuation continues through that date.

The policy records coefficients, scaling, date indices, training count and seed.
Its training value is explicitly an in-sample diagnostic. The final price and SE
come from fresh forward paths. Reusing the training seed is rejected; the seed
check cannot establish the provenance of a manually edited policy.

CPU forward evaluation uses Random123, fixed chunks and deterministic merging.
CUDA uploads the small policy, generates paths and evaluates decisions within
each thread, and reduces Welford statistics. It stores no valuation path matrix.
The CPU and CUDA engines share policy evaluation logic, so tree and known-path
checks remain essential independent evidence.

Unlike the earlier CUDA engines, this kernel initializes cuRAND by observation
index. Geometry changes preserve its shocks, with small reduction-rounding
differences. CPU and GPU still use different normal mappings and are compared
statistically. Per-observation RNG initialization adds overhead worth profiling.

A pair of opposite-shock paths is one observation even if the two legs exercise
at different dates. Each leg has its own alive flag and discounted cash flow.
The kernel stops a pair only after both legs have stopped.

`BermudanWorkspace` retains rule and partial buffers. Total call timing includes
validation, allocation growth, upload, simulation, transfer and host merging.
It excludes training and workspace construction/destruction. Kernel timing
includes RNG initialization and forward valuation. There is no CUDA regression
or CUDA training matrix in this phase.

The tree uses O(N) storage and O(N squared) backward work. It is a separate CPU
algorithm with its own validation and zero-volatility/expiry handling. Keep
exercise dates aligned when refining N for the same Bermudan contract.

## Phase 6 experiment runner

`exercise_study` orchestrates existing tree, training and valuation APIs. It adds
no CUDA kernel and does not change pricing defaults. CPU/GPU comparisons train
once per replica and share the frozen policy. Fixed replica seed pairs are reused
across configurations, so comparisons are correlated and repeated baseline rows
must not be pooled as independent evidence.

The runner separates aligned tree refinement from exercise-date refinement and
writes policy rows, across-replica summaries, tree references and run metadata to
a fresh directory. It marks completion only after CSV files close successfully.
See [Convergence](09-convergence.md) for schedules, variance diagnostics and timing
limits. The American obstacle-PDE reference is documented in [PDE pricing](10-pde.md).

The Phase 6 target CUDA 12.6 CTest suite and quick CPU/GPU studies across all
preset cases passed. Full convergence experiments remain distinct from these
execution checks and from the separate obstacle-PDE validation.

## Shared host elapsed-time source

Production host intervals use std::chrono::steady_clock on every platform.
CLOCK_MONOTONIC_RAW remains diagnostic only. Availability and agreement with
CUDA events do not establish physical-time accuracy. A requested sleep is not
an independent time standard, so no automatic sleep-based clock selection or
rescaling is performed. Historical RAW totals must retain their clock labels.

## Phase 7 PDE engine

`qmc/pde.hpp` exposes CPU scalar/batch pricing and a retained `PdeWorkspace`.
`detail/pde_math.hpp` shares grid coefficients and boundary formulas, while
`src/pde.cpp` uses Thomas and PSOR and `src/pde.cu` uses cuSPARSE batched solves.
`cmake/Phase7.cmake` attaches these sources, tests and the demo to existing targets.
The CPU batch is serial. CUDA batches complete independent PDE systems sharing
space/time counts, with separate model parameters, exercise styles and domains.
See [PDE pricing](10-pde.md) for obstacle updates, ownership, residuals and limitations.

## Phase 8 bounds engine

qmc/dual.hpp exposes CPU valuation and a retained CUDA DualWorkspace.
detail/dual_sample.hpp shares the policy surrogate and centered increments.
CPU uses fixed 64-observation chunks; CUDA uses 128-thread blocks, independent
per-observation/date streams and ordered host merging. Five statistics records
track raw payoff, controlled lower, upper, paired gap and terminal martingale.
See [Primal-dual bounds](14-primal_dual.md) for filtration and uncertainty details.

## Phase 9D: coupled European risk

The additive C ABI supports covariance-aware finite-difference Greeks and
scenario P&L. The capi sanitizer suite includes test_cup_risk. Local CPU checks
pass; the new CUDA kernel still needs target-device validation. See
[coupled risk](17-coupled_risk.md) for conventions, scope and commands.
