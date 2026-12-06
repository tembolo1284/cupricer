# Validation and the Phase 4 performance pass

## Scope

The optimized path targets European contracts sharing spot, rate,
volatility, and maturity.

It specializes the metric and reuses terminal/bumped scenarios across
positions within a portfolio observation.

The generic implementation remains available as an algorithmic reference
and fallback.

It shares some mathematical primitives with the optimized path, so
analytical checks remain necessary too.

No speed improvement is claimed until measured on the target GPU.

The original CSV established a finite-difference slowdown.
It did not identify its hardware cause.

Compiler resource reports and Nsight help distinguish spills, occupancy,
instruction cost, and scheduling effects.

## Run on the CUDA 12.6 machine

```bash
chmod +x build.sh scripts/validate.sh

bash scripts/validate.sh --sanitizers --benchmark
```

The runner performs these steps, stopping on failure:

1. Configure and build Release with tests enabled.
2. Run the full CTest suite, including legacy pricing and Greek tests.
3. Run memcheck, initcheck, racecheck, and synccheck on optimized GPU tests.
4. Run a fixed-block risk benchmark and validate finite fields and z-scores.

Build, test, sanitizer, and CSV logs are saved under
`validation-<timestamp>/`.

This directory is ignored by Git.

Timing repetitions do not create independent statistical observations.

## Compute Sanitizer

Compute Sanitizer comes from CUDA.

The runner prefers the pinned toolkit's `bin/compute-sanitizer`.

Override the location when necessary:

```bash
QMC_COMPUTE_SANITIZER=/path/to/compute-sanitizer \
  bash scripts/validate.sh --sanitizers --benchmark
```

A missing sanitizer causes failure rather than a silent skip.

A tool finding errors returns a nonzero exit code even if the test
process itself succeeds.

This prevents false green validation results.

## Differential tests

CPU tests compare individual observations with RNG replay across:

- Different spot scales.
- Negative and positive rates.
- Different volatilities and maturities.
- Calls and puts.
- Paired and unpaired draws.
- Every supported metric.

They verify unchanged RNG consumption, matching portfolio means and SEs,
and a known strike-crossing stencil.

GPU tests compare optimized and generic kernels at a fixed block count.

They cover both reductions, all metrics, multiple seeds, partial blocks,
small observation counts, buffer growth, maximum batch size, offset
quantities, and mixed-model/product fallback.

Bit equality is not required.

Direct terminal formulas and factored bumps change rounding.
Tests use numerical tolerances rather than broad sampling-error bands,
because fixed geometry aligns the shocks.

## Host memory and undefined-behavior checks

Build a separate CPU sanitizer configuration on a normal host:

```bash
cmake -S . -B build-cpu-asan \
  -DQMC_ENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'

cmake --build build-cpu-asan -j

UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-cpu-asan --output-on-failure
```

The local development environment passed AddressSanitizer and
UndefinedBehaviorSanitizer checks with leak detection disabled.

LeakSanitizer could not operate under that environment's tracing setup.
Those results therefore do not validate leaks.

Run the command above on an ordinary host for the normal sanitizer
configuration.

CUDA device checks still require the target GPU.

## Compile-only checks

The optimized CUDA translation unit was compile-checked with
NVCC 13.0 and GCC 14.

That does not establish runtime correctness or compatibility with the
target's complete CUDA 12.6/GCC 11 configuration.

Build and execute the supplied tests on the target setup.

## Performance comparison

```bash
./build.sh risk 1000000 8 7 304 > risk-optimized.csv

./build.sh risk 1000000 8 7 304 fd-gamma \
  > gamma-optimized.csv
```

The final optional metric filter is one of:

- `all`
- `price`
- `fd-delta`
- `fd-gamma`
- `fd-vega`
- `pathwise-delta`
- `pathwise-vega`
- `lr-delta`

Compare `gpu-reference` with `gpu-batch` for the same portfolio workload,
seed, path count, block count, and metric.

Compare `gpu-batch-marginals` with `gpu-individual` for marginal launch
batching.

Portfolio fields in those two marginal-only rows are intentionally NaN.

The CSV records requested blocks.
Actual blocks are capped for tiny workloads.

Use a quiet machine, Release builds, warm-ups, and repeated timings.
Inspect both kernel and total time.

No automated speed threshold is imposed because hardware, thermal
limits, WSL scheduling, and workload size affect results.

The benchmark gate requires finite portfolio statistics and absolute
analytical z-scores below six.

This is a stochastic diagnostic, not a proof.

Finite-difference targets are analytical stencils.
The gate does not test truncation bias relative to the exact derivative.

## Resource reports and profiling

```bash
./build.sh build -DQMC_CUDA_RESOURCE_REPORT=ON

ncu --set full --launch-count 1 \
  --kernel-name 'regex:.*european_risk_kernel.*' \
  ./build-cuda126/risk_benchmark 10000 4 1 304 fd-gamma
```

The CUDA target includes line information.

Inspect registers, local-memory spills, occupancy, instructions,
and execution time.

The metric filter prevents the first profiled optimized kernel from
being an unrelated price calculation.

Profiling changes timings.
Use unprofiled runs for performance claims.

## CPU-only validation

```bash
bash scripts/validate.sh --cpu --benchmark
```

GPU sanitizer checks cannot be combined with CPU-only mode.

Environment overrides for the runner are listed by:

```bash
bash scripts/validate.sh --help
```
