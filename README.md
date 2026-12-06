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
- Metric-specialized European GPU kernels sharing portfolio scenarios.
- Retained reference kernels, differential tests, and a validation runner.

The path/risk engines use double precision. Phase 2 retains float payoff
arithmetic with double statistics, its serial `std::mt19937_64` baseline,
and CUB/Thrust benchmarks.

There are no dividends, rebates, knock-ins, continuous lookbacks,
or early exercise.

## Build and run

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
./build.sh risk 100000 4 5
```

The default is the validated CUDA 12.6/GCC 11/Ada profile.
Use `--cpu` before the command for CPU-only builds.

Run, test, benchmark, and risk do not rebuild automatically.

Phase 3's suite passed on the CUDA 12.6 setup.

The optimized Phase 4 CPU checks pass locally, including observation-level
comparison with the reference and address/undefined-behavior checks.

GPU execution and CUDA sanitizer validation of the optimized kernel remain
for the target setup. See the validation document for the precise scope
of completed checks and remaining checks.

CTest lists current tests without a count embedded in documentation.

## Documentation

- [Quick start](docs/quick_start.md): profiles, tests, benchmarks, profiling.
- [Architecture](docs/architecture.md): APIs, ownership, randomness, timing.
- [CUDA tutorial](docs/tutorial.md): simulation, threads, reductions, performance.
- [Financial mathematics](docs/financial_math.md): products and estimators.
- [Greeks](docs/greeks.md): derivatives, bump bias, covariance, and examples.
- [Validation](docs/validation.md): reference checks, sanitizers, acceptance.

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
4. Greeks and portfolio batching. Implemented with the estimator restrictions
   described in the docs. GPU validation and measured profiling remain.
   The optimized European portfolio row shares terminal and bumped values.
   Marginal rows remain separate simulations; broader path-state sharing
   is future work.
5. Bermudan puts via Longstaff-Schwartz: scaled bases, stable regression,
   independent policy training/evaluation, and a CPU reference.
6. American exercise-grid convergence and tree/PDE validation.
   Preserve the planned Crank-Nicolson fork with cuSPARSE tridiagonal
   solves or cyclic reduction and the obstacle treatment needed
   for American exercise.
7. Later: randomized Sobol, Heston, continuous lookbacks, richer exotics,
   and a validated custom Philox implementation replacing the
   reference generators.

Input errors return result errors; CUDA runtime failures currently abort.

Reported standard errors describe sampling uncertainty, not bias
or model error.
