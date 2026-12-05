# cuPricer

C++20/CUDA Monte Carlo option pricing under constant-parameter geometric
Brownian motion.

## Implemented

- European calls and puts, validated against Black-Scholes.
- Arithmetic and geometric Asian options.
- Geometric-Asian control variate for arithmetic Asian pricing.
- Up-and-out and down-and-out barriers.
- Discrete and continuous barrier monitoring.
- Discrete fixed-strike and floating-strike lookbacks, calls and puts.
- Antithetic sampling with pair-level standard errors.
- Serial and multithreaded CPU pricing using Random123 Philox.
- Reusable GPU buffers and timing events.
- Fresh versus reused GPU workspace benchmarks.
- Shared-memory and warp-shuffle reductions.
- Phase 2 float/double and CUB/Thrust reduction benchmarks.

All 28 tests passed on the CUDA 12.6 setup.

The path engine uses double precision. The Phase 2 European API also
supports float payoff arithmetic with double statistical accumulation.

Dividends, rebates, knock-ins, continuous lookbacks, stochastic volatility,
and early exercise are not implemented yet.

## Build and run

The build script defaults to the validated CUDA 12.6, GCC 11, and Ada setup:

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
```

Other common commands:

```bash
./build.sh run pricer
./build.sh benchmark 100000 32 4 5

./build.sh --cpu build
./build.sh --cpu test
./build.sh --cpu benchmark 100000 32 4 5

./build.sh clean
./build.sh help
```

Build configures and compiles. Run, test, and benchmark use existing
executables without rebuilding automatically.

The first configure fetches pinned Random123 headers and GoogleTest
sources. The default CUDA build needs the toolkit at
`/usr/local/cuda-12.6` and GCC 11 at `/usr/bin/g++-11`.

See the quick start for alternate profiles, debugging, configuration,
and profiling.

## Documentation

- [Quick start](docs/quick_start.md): builds, tests, benchmarks, and diagnostics.
- [Architecture](docs/architecture.md): APIs, ownership, RNG mapping, and timing.
- [CUDA tutorial](docs/tutorial.md): threads, paths, reductions, and profiling.
- [Financial mathematics](docs/financial_math.md): models, payoffs, and estimators.

## Roadmap

1. European vanilla pricing and analytical validation. Implemented.
2. Reduction algorithms, precision comparisons, CPU baseline, and antithetic
   variates. Implemented.
3. Asian, barrier, and discrete lookback pricing with explicit monitoring
   conventions and control variates. Implemented, together with multicore
   CPU pricing and reusable GPU workspaces.
4. Pathwise and likelihood-ratio Greeks, finite differences with common
   random numbers, portfolio batching, and measured roofline analysis.
   Continue tuning coalescing, register use, and occupancy from profiler
   evidence.
5. Bermudan puts using Longstaff-Schwartz, scaled regression bases, stable
   solves, separate policy training/evaluation paths, and an independent
   CPU reference.
6. American exercise-grid convergence and tree/PDE validation. Preserve the
   planned Crank-Nicolson fork using cuSPARSE tridiagonal solves or
   handwritten cyclic reduction, with the obstacle treatment required
   for American exercise.
7. Later: randomized Sobol with replicate-level error estimates, Heston,
   richer exotics, continuous lookbacks, and a validated custom Philox
   implementation. CPU Random123 and GPU cuRAND remain the RNG references
   in the meantime.

Input errors return `PriceResult`. CUDA runtime failures currently abort.
Sampling intervals do not account for numerical, monitoring, or model error.
