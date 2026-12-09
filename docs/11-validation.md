# Validation

## Current status and scope

The user reported successful completion of `./build.sh check` on the pinned
CUDA 12.6 setup, including the full CTest suite and all four Compute Sanitizer
tools on both the PDE and dual GPU suites. Earlier target runs also checked
the optimized risk and Bermudan GPU suites separately.

The Phase 8 development CPU suite passed AddressSanitizer and
UndefinedBehaviorSanitizer with leak detection disabled because LeakSanitizer
cannot operate under the development tracing environment. This does not validate
leaks. A separate CUDA build compiled and linked; target execution supplies the
device evidence that compilation alone cannot provide.

Numerical correctness, memory/race safety, model assumptions and performance
are separate claims. Passing the tests does not cover every contract, market
regime, launch configuration or floating-point magnitude.

## Main target check

```bash
./build.sh check
```

This builds the project, runs the full CTest suite, then runs memcheck, initcheck,
racecheck and synccheck on the PDE and dual GPU tests in CUDA builds. It stops
on failure. CPU-only builds run their applicable tests without device tools.

Focused commands:

```bash
./build.sh test -R Dual
./build.sh sanitize dual
./build.sh test -R Pde
./build.sh sanitize pde
```

For broader focused device coverage, use `./build.sh sanitize all`. Consult
`./build.sh help` for available suites and profiles. Compute Sanitizer must
initialize successfully and report no errors. GoogleTests passing underneath
a sanitizer startup failure do not count as a sanitizer pass.

## Validation runner and saved logs

```bash
bash scripts/validate.sh --sanitizers --benchmark --bermudan
```

The runner builds Release, runs CTest, sanitizes the optimized risk and Bermudan
GPU suites, checks a risk benchmark and runs independent Bermudan valuation.
Its focused sanitizer selection differs from `./build.sh check`, which selects
PDE and dual. It saves logs and CSVs under ignored `validation-<timestamp>/`.

The runner prefers the pinned toolkit's `bin/compute-sanitizer`; override it
with `QMC_COMPUTE_SANITIZER` if needed. Tool findings produce a nonzero exit
status even when the test process itself returns success.

Repeated timing calls do not create independent statistical observations.
Keep training, valuation and timing repetitions distinct in reports.

## Numerical references and differential tests

European pricing and Greeks use analytical references. Finite-difference
comparisons use analytical stencils, so agreement does not establish that a
chosen bump has negligible truncation bias against the exact derivative.

Optimized European portfolio risk specializes the metric and shares terminal
and bumped scenarios across positions. The generic path remains an algorithmic
reference and fallback. Shared mathematical primitives mean agreement alone
cannot prove the payoff formulas correct; analytical and known-path tests matter.

CPU differential tests replay shocks across rates, calls/puts, paired/unpaired
draws and metrics. GPU tests compare optimized and generic paths with matched
shocks and fixed geometry, including both reductions, partial blocks, buffer
reuse, maximum batches and mixed-product fallback. Rounding differences are
handled numerically rather than with broad statistical tolerances.

Bermudan policy tests check QR regression, fallback, known stopping paths,
independent valuation, seed separation and reproducibility. A policy/tree
comparison includes policy approximation and tree discretization as well as
sampling error. It is not a pure z-score test against the optimal value.

Study tests check nested schedules, physical-date alignment, across-run
statistics and metadata. Python checks, when available, independently parse CSV
outputs and recompute relationships. Without Python, execution smoke tests
provide narrower coverage.

PDE tests cover European refinement, American trees, obstacle conditions,
PSOR residuals/nonconvergence, domain/time refinement, negative rates and
malformed requests. GPU comparisons include mixed batches, irregular system
sizes and workspace reuse. PDE residuals and refinement differences are
numerical diagnostics, not MC standard errors or certified price error bounds.

See [Early exercise](08-early_exercise.md), [Convergence](09-convergence.md) and
[PDE pricing](10-pde.md) for assumptions and reference limitations.

## Phase 8 primal-dual validation

The dual tests cover analytical maturity-only bounds, exact raw policy replay,
conditional centering, deterministic poor policies, aligned trees, negative-rate
calls, schedules without time zero, worker invariance, paired covariance and
rejected seeds/budgets. GPU tests cover statistical backend agreement, geometry,
partial blocks, fixed-seed repeatability and grow/shrink workspace reuse.

Six uploaded study CSVs were reviewed separately from the reported sanitizer
run. Training seed bases 100000 and 90000000 each fit one quadratic policy on
32768 paths. Each policy had three valuation replicas with 8192 outer
observations and inner budgets 8, 32 and 128.

The review found:

- All expected numeric fields were finite, with consistent gap and confidence
  arithmetic.
- CPU serial and parallel statistics matched exactly. Raw policy statistics
  remained unchanged across inner budgets.
- All reported approximate joint confidence envelopes contained the aligned
  Bermudan tree value 6.019779.
- CPU/GPU endpoint differences were at most 2.20 combined SEs.
- Terminal martingale means were within 2.57 SEs of zero.
- The GPU paired gap narrowed by about 72% and 68% for the two training seeds
  between inner budgets 8 and 128.

These are diagnostics and case-specific numerical evidence, not proofs of
conditional centering or nominal confidence coverage. Repeated budgets reuse
streams, and serial/parallel CPU rows duplicate numerical observations. Two
trained policies do not characterize training variability.

The theoretical bounds apply in expectation to the same Bermudan schedule.
Finite endpoints carry MC uncertainty. The paired-gap SE includes endpoint
covariance. The continuously exercisable American PDE is a different target;
a valid Bermudan upper bound can lie below it.

Full results, reproduction commands and the construction are documented in
[Primal-dual bounds](14-primal_dual.md).

## Host memory and undefined behavior

On an ordinary host, use a separate CPU sanitizer build:

```bash
cmake -S . -B build-cpu-asan -DQMC_ENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build-cpu-asan -j
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-cpu-asan --output-on-failure
```

Leave normal leak detection enabled where the host supports it. CUDA device
checks still require the GPU. The standalone [CUDA basics](02-cuda_basics.md)
teaching program is separate from the pricing validation suite.

## Timing and performance

Production host totals use `std::chrono::steady_clock`. `CLOCK_MONOTONIC_RAW`
remains diagnostic only. Clock availability or agreement with CUDA events does
not establish physical-time accuracy. Historical RAW totals retain their labels;
do not rescale old CSVs or present the clock change as a kernel speedup.

```bash
./build.sh timing 262144 20 3 128
./build.sh timing 262144 20 3 0
./build.sh risk 1000000 8 7 304 > risk-optimized.csv
./build.sh risk 1000000 8 7 304 fd-gamma > gamma-optimized.csv
```

Compare like workloads, seeds, geometry and metrics. Use Release builds,
warmups and a quiet machine. Inspect kernel and total times separately. Retain
kernel-greater-than-total diagnostic flags if they occur; do not conceal them
by choosing a different clock. See [Timing diagnostics](12-timing.md).

The risk benchmark's optional metric filter is `all`, `price`, `fd-delta`,
`fd-gamma`, `fd-vega`, `pathwise-delta`, `pathwise-vega` or `lr-delta`.
Its analytical z-score gate is a stochastic diagnostic, not a proof.

Benchmark labels:

- `gpu-reference`: generic portfolio estimator.
- `gpu-batch`: optimized portfolio estimator.
- `gpu-batch-marginals`: batched marginal estimates.
- `gpu-individual`: separate marginal calls.

Portfolio statistics in the two marginal-only rows are intentionally NaN:
marginal SEs do not recover the cross-contract covariance needed for portfolio
uncertainty. Compare their timings as marginal workloads, not portfolio accuracy.

No portable speed threshold is imposed. Hardware, workload, thermal limits and
WSL scheduling affect results. Phase 8 timings exclude policy training, tree
references, workspace construction and the demo warmup.

## Resource reports

```bash
./build.sh build -DQMC_CUDA_RESOURCE_REPORT=ON
ncu --set full --launch-count 1 \
  --kernel-name 'regex:.*european_risk_kernel.*' \
  ./build-cuda126/risk_benchmark 10000 4 1 304 fd-gamma
```

Inspect registers, spills, occupancy, instructions and execution time. The
metric filter selects the relevant optimized kernel. Profiling changes timings;
use unprofiled runs for performance claims.

## Generated artifacts

Keep validation/study directories, generated root CSVs, notes, charts and
downloaded packages outside source commits. Ignored local output can remain
available for inspection. Ignore rules do not untrack committed files.

Inspect the index independently:

```bash
git ls-files -- \
  ':(glob)validation-*/**' \
  ':(glob)exercise-study-*/**' \
  ':(glob)timing-probe-*/**' \
  ':(glob)dual-study-*/**' \
  ':(glob)**/*.deb' \
  ':(glob)**/*.deb.*' \
  ':(top,glob)*.csv' \
  ':(top,glob)*-notes.txt'
```

No output means those patterns match no tracked files. If artifacts are listed,
use `git rm --cached` on the specific generated paths to remove them from the
index while retaining local copies. Deliberate CSV test fixtures belong in a
test-data directory rather than among generated root outputs.

## Phase 9D: coupled European risk

The additive C ABI supports covariance-aware finite-difference Greeks and
scenario P&L. The capi sanitizer suite includes test_cup_risk. Local CPU checks
pass; the new CUDA kernel still needs target-device validation. See
[coupled risk](17-coupled_risk.md) for conventions, scope and commands.
