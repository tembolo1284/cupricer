# cuPricer

C++20/CUDA Monte Carlo pricing and risk under constant-parameter GBM.

## Implemented

- European calls and puts, with Black-Scholes price and Greek references.
- Arithmetic and geometric Asians, with a geometric control variate.
- Up-and-out and down-and-out barriers with discrete or continuous monitoring.
- Discrete fixed-strike and floating-strike lookbacks, calls and puts.
- Antithetic sampling, stable moments, and observation-level standard errors.
- Serial and multicore CPU pricing with Random123 Philox.
- Reusable CUDA workspaces, shared-memory and warp reductions.
- Common-random-number finite-difference delta, gamma, and vega.
- Pathwise delta/vega for Europeans and Asians.
- European likelihood-ratio delta.
- Batched estimates and covariance-aware risk for a single-model European book.
- Metric-specialized European GPU kernels that share scenarios within a portfolio.
- Retained reference kernels, differential tests, and a validation runner.
- A frozen-policy timing probe comparing CUDA events and multiple host clocks.
- CRR reference trees for European, Bermudan, and American vanilla options.
- Longstaff-Schwartz Bermudan policies fitted with scaled Householder QR.
- Independent CPU and CUDA valuation of frozen exercise policies.
- Exercise-policy studies across training sizes, degrees, seeds and nested dates,
  with aligned tree refinement and separate conditional/across-run diagnostics.

The path/risk engines use double precision. Phase 2 retains float payoff
arithmetic with double statistics, its serial `std::mt19937_64` baseline,
and CUB/Thrust benchmarks.

There are no dividends, rebates, knock-ins, or continuous lookbacks.
Early exercise supports vanilla calls and puts through a separate API.
CUDA accelerates forward policy valuation; policy training runs on the CPU.

## Build and run

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
./build.sh risk 100000 4 5
./build.sh bermudan 65536 262144 4
./build.sh study quick both atm-put 4
./build.sh timing 262144 20 3 128
```

The default is the validated CUDA 12.6/GCC 11/Ada profile.
Use `--cpu` before the command for CPU-only builds.

Run, test, benchmark, risk, bermudan, study, and timing do not rebuild automatically.

Phases 4 and 5 passed the target CUDA 12.6 test suite and all four Compute
Sanitizer tools on the optimized risk and Bermudan GPU suites. The risk benchmark
checks and independent Bermudan demo also completed. See [Validation](docs/validation.md).

CTest lists the current tests without a count embedded in documentation.

## Documentation

- [CUDA basics](docs/cuda_basics.md): first NVIDIA Runtime API program.
- [Compute model](docs/compute_model.md): CPU/GPU scheduling, RNG and precision.
- [Quick start](docs/quick_start.md): profiles, tests, benchmarks, profiling.
- [Architecture](docs/architecture.md): APIs, ownership, randomness, timing.
- [CUDA tutorial](docs/tutorial.md): simulation, threads, reductions, performance.
- [Financial mathematics](docs/financial_math.md): products and estimators.
- [Greeks](docs/greeks.md): derivatives, bump bias, covariance, and examples.
- [Early exercise](docs/early_exercise.md): trees, regression, independent valuation, limitations.
- [Convergence](docs/convergence.md): exercise studies, outputs, uncertainty and seed allocation.
- [Timing diagnostics](docs/timing.md): warmup, frozen policies, clock checks and telemetry.
- [Validation](docs/validation.md): reference checks, sanitizers, and performance acceptance.

## Dependencies

CMake pins exact commits. Release names identify those commits:

| Dependency | Release | Commit |
| --- | --- | --- |
| Random123 | v1.14.0 | `726a093cd9a73f3ec3c8d7a70ff10ed8efec8d13` |
| GoogleTest | v1.17.0 | `52eb8108c5bdec04579160ae17225d66034bd723` |

Random123 is header-only.
GoogleTest is fetched when testing is enabled.
cuRAND, CUB, and Thrust come from the selected CUDA Toolkit.

## Roadmap

1. European vanilla and analytical validation. Implemented.
2. Reductions, precision comparisons, CPU baseline, antithetics. Implemented.
3. Asians, barriers, discrete lookbacks, control variates, multicore CPU,
   reusable GPU workspaces. Implemented.
4. Greeks and portfolio batching. Implemented and validated on the target GPU,
   with estimator restrictions described in the docs. Deeper profiling remains.
   The optimized European portfolio row shares terminal and bumped values.
   Marginal rows remain separate simulations; broader path-state sharing is future work.
5. Vanilla Bermudan calls/puts via Longstaff-Schwartz. Implemented: scaled
   polynomial QR, independent valuation, multicore CPU and CUDA policy evaluation,
   and independent CRR references. Target CUDA 12.6 tests and sanitizer checks pass.
6. Exercise-policy convergence studies. Implemented: CPU/GPU valuation of matched
   policies, training-size and basis sweeps, independent replicas, nested exercise
   schedules, and aligned tree refinement. Target tests and quick CPU/GPU studies
   passed. Full ATM-put runs support the numerical comparisons; their timing
   anomalies motivate the separate diagnostic probe, pending target execution.
7. American obstacle-PDE reference. Planned: Crank-Nicolson with cuSPARSE
   tridiagonal solves or cyclic reduction, obstacle treatment and convergence
   checks against trees and independent policy valuation.
8. Optional primal-dual bounds using a validated martingale construction and
   independent policy valuation. Not implemented; tree differences are not dual
   gaps and finite MC endpoints require statistical uncertainty.
9. Later: randomized Sobol, Heston, continuous lookbacks, richer exotics,
   early-exercise Greeks and a validated custom Philox implementation replacing
   the reference generators.

Input errors return result errors; CUDA runtime failures currently abort.

Reported standard errors describe sampling uncertainty, not bias
or model error. Bermudan SEs additionally condition on the frozen fitted policy.
