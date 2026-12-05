# cuPricer

CUDA Monte Carlo European option pricing, validated against Black-Scholes.
The current implementation uses C++20 for both host and device code.

## Phase 2 features

- Calls and puts under GBM with plain or antithetic Monte Carlo.
- Shared-memory and warp-shuffle block reductions.
- Float payoff arithmetic with double statistics, or double throughout.
- Mergeable Welford statistics for stable variance estimation.
- Occupancy-based automatic grids, plus explicit block and thread controls.
- CUDA-event kernel time and host end-to-end pricing time.
- Serial CPU baseline.
- Standalone shared/warp/CUB/Thrust reduction comparisons.
- Existing European tests plus reduction agreement, antithetic, and
  seed-dispersion checks.

The fused pricing kernels retain intermediates in registers and write one
statistics record per block. Only the standalone reduction benchmark
materializes an input array.

cuRAND supplies Philox normal draws. CUB and Thrust are benchmark dependencies
from CUDA Toolkit headers, not dependencies of the core pricing algorithm.

## Build and run

Use CUDA Toolkit 12.x or newer with a supported C++20 host compiler,
CMake 3.24+, and an NVIDIA GPU supported by that toolkit.
No C++23 standard library is required.

The first test build fetches GoogleTest.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/mc_pricer
./build/mc_benchmark 1000000 5 > benchmark.csv
```

See [QuickStart.md](QuickStart.md) for profiling and validation commands.
The benchmark output contains metadata and two separate CSV tables.

## API

```cpp
qmc::MCConfig cfg;
cfg.n_paths = 1'000'000;
cfg.antithetic = true;
cfg.precision = qmc::Precision::Double;
cfg.reduction = qmc::Reduction::Warp;

auto result = qmc::price_european(option, cfg);
```

`PriceResult` is a C++20 result struct with `ok`, `value`, and `error` members.
Invalid inputs return an error.
CUDA runtime failures currently abort via `CUDA_CHECK`.

Valid inputs still need reasonable numerical magnitudes: overflow, underflow,
and float rounding are possible for extreme contracts.
Float mode is experimental; use double as the pricing reference.
The model currently has no dividend yield.

`n_paths` counts payoff evaluations.
In antithetic mode it must be even and at least four.
Each pair uses Z and -Z; its discounted average is one observation.
Standard errors use the variance of pair averages and N/2 observations,
not N independent legs. Plain mode requires at least two paths.

Reproducibility applies to price and standard error for a fixed seed,
launch geometry, mode, executable, and environment. Timings vary.
Different geometries, reductions, compiler options, and GPUs can change
results. Welford merging changes Phase 1 rounding.

## Statistical validation

A correct estimator can miss a 95% interval about 5% of the time under
the normal approximation. A five-sigma test is a regression gate,
not proof of correctness.

Reported standard errors alone cannot establish independent RNG streams.
The seed-dispersion test compares across-run variance with reported
variance using broad bounds. It is a diagnostic.

Confidence intervals quantify sampling error; they do not cover numerical
bias, monitoring bias, or model error.

## Benchmark interpretation

Pricing rows sweep 128, 256, and 512 threads, both reductions,
both precisions, and both sampling methods.

CPU rows use serial mt19937_64 and double arithmetic.
GPU rows use cuRAND Philox.
These implement the same estimator with different random samples.
This is not a comparison against an optimized multicore CPU engine.

One warm-up precedes each case.
Reported times are medians of repeated calls with the same seed.

GPU kernel time includes RNG initialization, simulation, and block reduction.
Total time includes allocation, events, transfers, host merging, and cleanup.
Each measured call allocates anew.
Kernel throughput is not whole-application speedup.

`total_ms_times_se_squared` is a lower-is-better local efficiency proxy.
Under variance proportional to 1/N, it approximates the cost of reaching
equal sampling error. It excludes bias and is not a substitute for an
accuracy convergence study.

Standalone reduction rows compare identical resident arrays with exact
binary-fraction reference sums. All return a host scalar.

Allocation and initial upload are excluded.
Launches, synchronization, result retrieval, and any internal Thrust
allocation are included. CUB scratch space is preallocated.

`effective_input_GB_per_s` counts input bytes once, so it is not measured
DRAM bandwidth. Custom reductions use two kernels with 256 threads.
The benchmark validates results before reporting them.

## Roadmap

- Phase 1: European vanilla and analytical validation. Complete.
- Phase 2: Shared versus warp reductions, CUB/Thrust comparisons,
  precision and block sweeps, serial CPU baseline, stable statistics,
  and antithetic variates. Implemented; validate and measure on the GPU
  before making performance claims.
- Phase 2 follow-up: Multicore CPU Monte Carlo using C++20 threads,
  documented random-stream partitioning, local statistics, and a
  deterministic final merge. Retain the serial CPU baseline.
- Phase 3: Arithmetic Asian and barrier paths. Start with geometric Asian
  analytical validation and control variates. Define discrete versus
  continuous barrier monitoring; add crossing corrections and time-step
  convergence where appropriate.
- Phase 4: Pathwise and likelihood-ratio Greeks, common random numbers
  for finite differences, portfolio batching, and deeper benchmarks.
  Use Nsight measurements for coalescing, register pressure, occupancy,
  and a light roofline analysis.
- Phase 5: Bermudan puts via Longstaff-Schwartz. Scaled bases,
  stable regression, independent policy training and evaluation paths,
  and a CPU reference.
- Phase 6: American exercise-grid convergence, plus an independent
  tree/PDE reference. Preserve the planned finite-difference fork:
  Crank-Nicolson using cuSPARSE tridiagonal solvers or handwritten
  cyclic reduction. American exercise also needs an obstacle treatment,
  such as projection or an appropriate complementarity solver.
- Later: Sobol quasi-Monte Carlo with randomized replicates for error
  estimation, custom counter-based Philox validated before replacing
  cuRAND, Heston, and richer exotics.

Antithetic variates are now in Phase 2.
Control variates move to Phase 3.

Keep profiling in the workflow throughout.
Occupancy is a constraint and a diagnostic, not an objective to maximize
blindly. Kernel timing alone does not establish a roofline.
