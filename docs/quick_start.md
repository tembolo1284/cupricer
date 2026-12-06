# Quick start

## Build and run

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
./build.sh run pricer
./build.sh risk 100000 4 5
```

The default selects CUDA 12.6, GCC 11, and `89-real`, using `build-cuda126`.

Build configures and compiles.
Other commands use existing executables without rebuilding.
Run defaults to the Phase 3 path demo.

## Profiles and debug builds

```bash
./build.sh --cpu build
./build.sh --cpu test
./build.sh --cpu risk 100000 4 5

./build.sh --system build

./build.sh --debug build
./build.sh --debug test
```

Profiles use `build-cuda126`, `build-cpu`, and `build-system`.
Debug adds `-debug`.

Use the same flags when launching or cleaning that build.

The system profile can recreate the earlier driver/runtime mismatch.
The pinned profile remains the validated choice for the current WSL setup.

Use Release for timings.

## Commands

| Command | Behavior |
| --- | --- |
| `configure` | Configure CMake only |
| `build` | Configure and compile |
| `run [target]` | Run an existing target |
| `test [args]` | Run CTest, forwarding arguments |
| `benchmark [args]` | Run Phase 3 path benchmarks |
| `risk [args]` | Run Phase 4 Greeks/portfolio benchmarks |
| `clean` | Clean outputs while retaining cache/dependencies |
| `help` | Print options and environment overrides |

Run targets are `demo`, `pricer`, `benchmark`, `reductions`, and `risk`.
CPU-only builds provide `benchmark` and `risk`.

```bash
./build.sh build && ./build.sh test && ./build.sh run

./build.sh test -R Risk
./build.sh --cpu test -R RiskCPU

QMC_JOBS=8 ./build.sh build
./build.sh clean
```

Options precede commands.
Additional CMake arguments follow configure/build:

```bash
./build.sh --cpu build -DBUILD_TESTING=ON
```

Compiler/toolkit changes need a fresh build directory.
Clean retains the cache.

Use CMake directly with a new directory for custom toolchains.
New directories prefer Ninja when available.

Dependency commits and release labels are in README.

Local sources can be supplied with `FETCHCONTENT_SOURCE_DIR_RANDOM123`
and `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`.

## Benchmarks

```bash
./build.sh benchmark 1000000 64 8 5 > paths.csv
./build.sh risk 1000000 8 5 304 > risk.csv
./build.sh --cpu risk 1000000 8 5 > risk-cpu.csv
./build.sh run reductions 1000000 5 > reductions.csv
```

Path arguments:

1. Even payoff count.
2. Steps.
3. Workers.
4. Repeats.

Risk arguments:

1. Even base-path budget.
2. Workers.
3. Repeats.
4. Optional blocks.
5. Optional metric name.

Workers zero means automatic selection.
Blocks zero means automatic occupancy sizing.

Use a fixed nonzero block count for optimized/reference comparisons.

One warm-up precedes each row.
Fixed-seed timing repetitions are not independent statistical experiments.

Finite differences evaluate several scenarios per base observation.
The path budget is not a count of all evolved paths.

Risk benchmarks use a four-position European book and sweep bumps.

For finite differences, `analytic_target` is the matching analytical
finite-difference stencil, not the exact derivative.

`z` measures sampling deviation from that target.

`gpu-reference` forces the generic portfolio kernel.
`gpu-batch` uses the optimized European kernel, including a portfolio row.

`gpu-batch-marginals` and `gpu-individual` compare the same marginal
workload. Their portfolio fields are NaN because covariance is not
recovered from marginal SEs.

Compare those two rows for launch batching rather than comparing
unequal aggregate workloads.

Phase 2 `mc_benchmark` retains `std::mt19937_64` as its serial CPU baseline.
Path and risk CPU engines use Random123 Philox.

For Asian/lookback studies, steps change the discrete contract.
For continuous GBM barriers, bridge weighting targets the same contract
at any step count.

Compare using SEs and repeat across independent seeds as needed.

## Metric filters

```bash
./build.sh risk 1000000 8 7 304 fd-gamma
./build.sh risk 1000000 8 7 304 fd-vega
```

Available names are:

- `all`
- `price`
- `fd-delta`
- `fd-gamma`
- `fd-vega`
- `pathwise-delta`
- `pathwise-vega`
- `lr-delta`

## Full validation

```bash
bash scripts/validate.sh --sanitizers --benchmark
bash scripts/validate.sh --cpu --benchmark
```

The runner builds with tests enabled, runs the suite, optionally runs all
four Compute Sanitizer tools, and checks benchmark fields and z-scores.

Logs go to a timestamped validation directory.

Missing sanitizer tools cause a clear failure rather than a silent skip.
See [Validation](validation.md).

## Diagnostics and profiling

```bash
compute-sanitizer --tool memcheck ./build-cuda126/test_risk_gpu
compute-sanitizer --tool initcheck ./build-cuda126/test_risk_gpu
compute-sanitizer --tool racecheck ./build-cuda126/test_risk_gpu
compute-sanitizer --tool synccheck ./build-cuda126/test_risk_gpu

nsys profile --trace=cuda --output=risk \
  ./build-cuda126/risk_benchmark 100000 4 1

ncu --set full --launch-count 1 \
  --kernel-name 'regex:.*european_risk_kernel.*' \
  ./build-cuda126/risk_benchmark 10000 4 1 304 fd-gamma
```

Use ordinary runs for timing.

Inspect spills, achieved occupancy, memory traffic, and compute utilization.

A roofline study needs measured FLOPs and bytes plus appropriate device
limits. Do not infer bandwidth from the size of the contract array.

Risk kernels support up to 256 threads with matching launch bounds.
Existing price kernels retain their 1024-thread bounds.

Runtime error 35 indicates a runtime/driver mismatch.
In WSL, the driver comes from Windows.
Do not install Linux display drivers in the distribution.
