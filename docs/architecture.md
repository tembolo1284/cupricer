# Architecture

## APIs and compatibility

Phase 2 `price_european` and Phase 3 `price_cpu`/`GpuWorkspace` remain available.

Phase 4 adds `risk_cpu`, `risk_batch_cpu`, and a separate `RiskWorkspace`.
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
| `detail/risk_sample.hpp` | Generic Greek observations and RNG replay |
| `detail/european_risk.hpp` | Shared European scenarios and specialized payoffs |
| `detail/device_moments.cuh` | Common GPU block reduction for risk kernels |
| `risk.cpp` | Greek references, risk validation, CPU risk scheduling |
| `risk.cu` | Generic and specialized GPU risk kernels and workspace |
| `risk_benchmark.cpp` | Estimators, bump sweeps, reference/optimized timing |
| `scripts/validate.sh` | Tests, CUDA sanitizer runs, benchmark checks |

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

Phase 3 and Phase 4 share this implementation, preserving the CPU stream mapping.

## GPU execution

cuRAND Philox assigns subsequences by global thread ID.
A thread processes observations in a grid-stride loop.
Geometry changes can change samples.

CPU/GPU transforms and mappings differ; compare statistically.

The generic risk grid has one dimension for observation blocks and one
for batch items. Its optional portfolio row replays identical RNG states
across positions.

This remains the reference implementation and fallback for mixed models
or products.

For Europeans on one spot/rate/volatility/maturity model, the default GPU
path specializes the metric at compile time.

For each observation it generates terminal and bumped scenarios once,
then applies the portfolio's strikes, call/put types, and quantities to
those shared values.

No per-contract RNG state copies or repeated exponentials are needed
inside that portfolio loop.

Marginal rows still simulate independently.
All rows use matching random streams.

`RiskWorkspace::batch(..., aggregate, optimize)` and
`estimate(..., optimize)` accept a final `optimize` flag, default true.

False forces the generic reference.
Mixed batches fall back automatically.

Fix a nonzero block count when comparing outputs.
Automatic occupancy differs between kernels and can change RNG assignment.

Algebraic simplification changes floating-point rounding.
Differential tests therefore use numerical tolerances rather than
bit equality.

Both implementations share the block-reduction helper in
`detail/device_moments.cuh`.

`detail/european_risk.hpp` holds the CPU/device scenario and payoff
functions, tested independently of GPU execution.

## Estimator state

Generic finite differences copy the complete RNG state before evaluating
base/up/down. Each copy replays the same shocks, including antithetic pairing.

Optimized Europeans construct bumped terminal scenarios directly from
the same normal draw.

Neither implementation stores a full path matrix.

Pathwise estimators maintain Brownian and tangent sums.
Likelihood-ratio delta uses the European terminal normal and density score.

Arithmetic-Asian controls differentiate their analytical geometric
expectation as well as their sampled geometric payoff.
Beta remains fixed.

Every estimator emits one scalar observation accumulated with Welford
statistics. Its SE includes bump covariance and pair correlation.

## Portfolio semantics

A batch may contain different supported products when aggregation
is disabled.

Aggregation requires Europeans with identical spot, rate, volatility,
and maturity. Strikes, call/put type, and quantities can differ.

A portfolio observation is the weighted sum under common shocks.
Its variance includes covariance.

Do not sum marginal standard errors or their squares.

Portfolio Greeks describe a common spot or volatility shift to that model.
This is not a multi-underlying correlation model.

## Workspace ownership and timing

GPU workspaces own device buffers, host partials, and timing events.
They grow when needed, retain capacity, run synchronously on the default
stream, and are not safe for concurrent use.

Use each workspace on its construction device.

Risk total time includes request preparation, input upload, execution,
partial transfer, and host merging.

It excludes workspace construction and destruction.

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

Optimized/reference checks cover every metric, paired/unpaired sampling,
reductions, partial blocks, maximum batch capacity, mixed-model fallback,
and several seeds.

CPU observation checks also verify RNG consumption and portfolio SEs.
GPU checks are supplied for execution on the target machine.

Shared mathematical code means CPU/GPU agreement is insufficient by itself.
Analytical references remain necessary.

Statistical gates retain a nonzero false-alarm probability.

See [Validation](validation.md) for execution and profiling instructions.

## Build orchestration

The script pins CUDA 12.6 without changing system-wide links.
CPU/system profiles and debug builds use separate directories.

Build includes configuration.
Run, test, benchmark, and risk use existing outputs.
Clean preserves the CMake cache.
