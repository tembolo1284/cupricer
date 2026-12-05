# cuPricer

C++20/CUDA Monte Carlo option pricing under constant-parameter GBM.

## Implemented

- European calls and puts, with Black-Scholes validation.
- Arithmetic and geometric Asians on equally spaced fixing dates.
- Fixed geometric-Asian control variate for arithmetic Asians.
- Up-and-out and down-and-out barriers, discrete or continuous monitoring.
- Discrete fixed-strike and floating-strike lookbacks, calls and puts.
- Antithetic sampling with pair-level standard errors.
- Serial and multithreaded CPU pricing using Random123 Philox.
- Reusable GPU buffers and events.
- Fresh versus reused workspace benchmarks.
- Shared-memory and warp reductions.
- Phase 2 float/double and CUB/Thrust benchmarks.

The new path engine uses double precision.
The Phase 2 European API still supports float payoff arithmetic with
double statistics.

There are no dividends, rebates, knock-ins, stochastic volatility,
or early exercise yet.

## Build

For the current WSL setup, select CUDA 12.6 explicitly:

```bash
cmake -S . -B build-cuda126 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_ARCHITECTURES=89-real

cmake --build build-cuda126 -j
ctest --test-dir build-cuda126 --output-on-failure
./build-cuda126/path_demo
```

First configure fetches pinned Random123 headers and GoogleTest sources.

## Documentation

- [Quick start](docs/quick_start.md): builds, tests, benchmarks, diagnostics.
- [Architecture](docs/architecture.md): APIs, ownership, RNG mapping, timing.
- [CUDA tutorial](docs/tutorial.md): paths, threads, reductions, profiling.
- [Financial mathematics](docs/financial_math.md): contracts and estimators.

## Roadmap

1. European vanilla and analytical validation. Implemented.
2. Reductions, precision comparisons, CPU baseline, and antithetics.
   Implemented. Multicore CPU pricing and reusable GPU workspaces are
   included in Phase 3.
3. Asian, barrier, and discrete lookback paths, with control variates and
   explicit monitoring conventions. Implemented; new GPU code still
   needs local validation.
4. Pathwise and likelihood-ratio Greeks, finite differences with common
   random numbers, portfolio batching, and measured roofline analysis.
   Further tune coalescing, registers, and occupancy from profiler evidence.
5. Bermudan puts with Longstaff-Schwartz, scaled regression bases, stable
   solves, separate policy training/evaluation paths, and a CPU reference.
6. American exercise-grid convergence and tree/PDE validation.
   Preserve the planned Crank-Nicolson fork using cuSPARSE tridiagonal
   solves or handwritten cyclic reduction, with the obstacle treatment
   needed for American exercise.
7. Later: randomized Sobol with replicate-level error estimates, Heston,
   richer exotics, continuous lookbacks, and a validated custom Philox
   implementation. CPU Random123 and GPU cuRAND remain the RNG references.

Input errors return `PriceResult`.
CUDA runtime failures currently abort.
Sampling intervals do not account for numerical, monitoring, or model error.
