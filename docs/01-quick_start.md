# Quick start

## Build and run

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
./build.sh run pricer
./build.sh risk 100000 4 5
./build.sh bermudan 65536 262144 4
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
| `bermudan [args]` | Train a policy, value it, and print tree references |
| `study [args]` | Run exercise-policy convergence studies |
| `timing [args]` | Run GPU clock diagnostics |
| `clean` | Clean outputs while retaining cache/dependencies |
| `help` | Print options and environment overrides |

Run targets are `demo`, `pricer`, `benchmark`, `reductions`, `risk`, `bermudan`,
`study`, and `timing` (CUDA only).
CPU-only builds provide `benchmark`, `risk`, `bermudan`, and `study`.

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

Path arguments: even payoff count, steps, workers, repeats.

Risk arguments: even base-path budget, workers, repeats, optional blocks,
and optional metric name. Blocks zero means automatic occupancy sizing; use a
fixed nonzero count for optimized/reference comparisons.
Workers zero means automatic selection.

One warm-up precedes each row.
Fixed-seed timing repetitions are not independent statistical experiments.

Finite differences evaluate several scenarios per base observation,
so the path budget is not a count of all evolved paths.

Risk benchmarks use a four-position European book and sweep bumps.

For finite differences, `analytic_target` is the matching analytical
finite-difference stencil, not the exact derivative.
`z` measures sampling deviation from that target.

Compare `gpu-reference` with `gpu-batch`, and `gpu-batch-marginals` with
`gpu-individual`, for matched workloads. See [Validation](11-validation.md#performance-comparison)
for the canonical benchmark-label and intentional-NaN explanation.

Phase 2 `mc_benchmark` retains `std::mt19937_64` as its serial CPU baseline.
Path and risk CPU engines use Random123 Philox.

For Asian/lookback studies, steps change the discrete contract.
For continuous GBM barriers, bridge weighting targets the same contract
at any step count.

Compare using SEs and repeat across independent seeds as needed.

## Full validation

```bash
bash scripts/validate.sh --sanitizers --benchmark --bermudan
bash scripts/validate.sh --cpu --benchmark --bermudan
```

The runner builds with tests enabled, runs the suite, optionally runs all four
Compute Sanitizer tools, and checks benchmark fields and analytical z-scores.
Logs go to a timestamped validation directory. Missing sanitizer tools cause a
clear failure rather than a silent skip. See [Validation](11-validation.md).

## Diagnostics and profiling

```bash
compute-sanitizer --tool memcheck ./build-cuda126/test_risk_gpu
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

## Bermudan exercise demo

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R 'Tree|Bermudan'
./build.sh bermudan 65536 262144 4

./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu test -R 'Tree|Bermudan'
./build.sh --cpu bermudan 65536 262144 4
```

Arguments are training path count, valuation payoff count, and CPU worker count.
The CLI takes positive integers; the C++ API also accepts zero workers for auto
selection. The demo uses antithetics, so its valuation count must be even and at
least four. Training paths are unpaired.

The default put has S=K=100, r=5%, volatility=20%, and T=1. Exercise is allowed at
0.1-year intervals through maturity, excluding time zero. Training uses seed 42;
valuation uses seed 43. CUDA builds report both CPU and GPU valuation, while CPU
builds report CPU only. Both print European, aligned Bermudan and American CRR
references on two grids.

The training value is diagnostic. The reported valuation interval conditions on
one policy and does not cover policy approximation, training uncertainty, or tree
error. Do not interpret a policy/tree difference as a pure sampling z-score.

See [Early exercise](08-early_exercise.md) for custom schedules and API examples.

## Exercise-policy convergence studies

```bash
./build.sh study quick both atm-put 4
./build.sh --cpu study quick cpu all 4
./build.sh study full both atm-put 4
./build.sh run study --help
```

Defaults are a quick CPU ATM-put study. Arguments are profile, backend, case,
workers, optional seed base and optional new output directory. CPU-only builds
accept the CPU backend. GPU requests use visible device zero.

Each run writes policies.csv, summary.csv, trees.csv and run.txt into a new
exercise-study directory. Completed runs contain `status=complete` in run.txt.
Existing output directories are rejected. The full/all experiment is substantial.

For fresh follow-up streams and a named output directory:

```bash
./build.sh study full both atm-put 4 90000000 exercise-study-holdout
```

These are numerical studies with diagnostic timings, not a warmed speed benchmark.
The default seed pairs are reused across configurations, so duplicate configurations
must not be pooled as independent evidence. See [Convergence](09-convergence.md) for
profiles, physical exercise dates, output columns and uncertainty interpretation.
The Phase 7 American obstacle-PDE demo is documented below.

## GPU timing diagnostics

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Timing
./build.sh timing 262144 20 3 128
```

Arguments are payoff count, measurement rounds, warmup calls per policy, blocks,
and an optional new output directory. Zero blocks selects automatic sizing.
The executable is available only in CUDA builds. Host helper tests also run in
CPU-only builds.

The probe reuses frozen policies at eight and 64 exercise intervals. It compares
the existing reported times with wrapper host clocks and optional outer CUDA
events. Timing flags are recorded without clamping measurements or failing the
probe solely because clocks disagree. See [Timing diagnostics](12-timing.md) for
modes, output files, calibration and optional telemetry.

## Host clock metadata

Production host intervals use std::chrono::steady_clock on every platform.
CLOCK_MONOTONIC_RAW remains diagnostic only. Availability and agreement with
CUDA events do not establish physical-time accuracy. A requested sleep is not
an independent time standard, so no automatic sleep-based clock selection or
rescaling is performed. Historical RAW totals must retain their clock labels.

## American PDE demo

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Pde
./build.sh pde 256 512 16 > pde.csv 2> pde-notes.txt
./build.sh --cpu pde 256 512 16 > pde-cpu.csv 2> pde-cpu-notes.txt
```

Arguments are space intervals, full time steps and batch size. Build the CPU
profile first if using it. The demo prints European/American comparisons, a CPU
PSOR check and independent Bermudan-policy diagnostics. CUDA builds also report
a warmed, reused-workspace GPU batch. See [PDE pricing](10-pde.md) for refinement
commands and the meaning of device versus total time. Run/test do not rebuild.

## Bermudan bounds

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Dual
./build.sh bounds 8192 64 4 3 both > bounds.csv 2> bounds-notes.txt
./build.sh sanitize dual
```

Arguments are outer observations, even inner evaluations, workers, replicas,
backend and optional seed base. CPU-only builds use cpu as the backend.
See [Primal-dual bounds](14-primal_dual.md) for estimates, seeds and confidence.
