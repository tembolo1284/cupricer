# Validation

## Scope

The optimized path targets European contracts sharing spot, rate, volatility, and
maturity. It specializes the metric and reuses terminal/bumped scenarios across
positions within a portfolio observation. The original generic implementation
remains available as an independent algorithmic reference and fallback. It shares
some mathematical primitives with the optimized path, so analytical checks remain
necessary too.

Phase 4 target-GPU validation passed its CTest suite and all four CUDA sanitizer
checks. The optimized portfolio path improved measured runtime on that setup.
Those measurements do not establish speedups for other hardware or workloads.
The original CSV established a finite-difference slowdown; it did not identify its hardware
cause. Compiler resource reports and Nsight distinguish spills, occupancy,
instruction cost, and scheduling effects.

## Run on the CUDA 12.6 machine

```bash
chmod +x build.sh
bash scripts/validate.sh --sanitizers --benchmark --bermudan
```

The runner performs these steps, stopping on failure:

1. Configure and build Release with tests enabled.
2. Run the full CTest suite, including legacy pricing and Greek tests.
3. Run memcheck, initcheck, racecheck, and synccheck on optimized risk and
   Bermudan GPU tests, saving separate logs for each suite.
4. Run a fixed-block risk benchmark and validate finite fields and z-scores.
5. Run the independently valued Bermudan demo and aligned tree references.

It saves build, test, sanitizer, and CSV logs under `validation-<timestamp>/`.
This directory is ignored by Git. Repetition is for timing; it does not create
independent statistical observations.

Compute Sanitizer comes from CUDA. The runner prefers the pinned toolkit's
`bin/compute-sanitizer`; override it with `QMC_COMPUTE_SANITIZER` if necessary.
A tool finding errors returns a nonzero exit code even if the test process itself
returns success. This prevents false green validation results.

## Differential tests

CPU tests compare individual observations with RNG replay across model scales,
negative and positive rates, calls/puts, paired/unpaired draws, and every metric.
They check that generator consumption is unchanged, that portfolio means and SEs
agree, and that a known strike-crossing stencil is correct.

GPU tests compare the optimized and generic kernels at a fixed block count.
They cover both reductions, all metrics, seeds, partial blocks, small observation
counts, buffer growth, maximum batch size, offset quantities, and fallback for
mixed models/products.

Bit equality is not required between the two algorithms: direct terminal formulas
and factored bumps change rounding. Tolerances are numerical, not broad sampling
error bands, because fixed geometry aligns the shocks.

## Host memory and undefined-behavior checks

On a normal host, build a separate CPU sanitizer configuration:

```bash
cmake -S . -B build-cpu-asan -DQMC_ENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build-cpu-asan -j
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-cpu-asan --output-on-failure
```

The local development environment passed AddressSanitizer and UndefinedBehaviorSanitizer
checks with leak detection disabled because LeakSanitizer cannot operate under its
tracing environment. That does not validate leaks; run the command above on an
ordinary host for the normal sanitizer configuration. CUDA device checks still
require the target GPU.

## Performance comparison

```bash
./build.sh risk 1000000 8 7 304 > risk-optimized.csv
./build.sh risk 1000000 8 7 304 fd-gamma > gamma-optimized.csv
```

The final optional metric filter is one of `all`, `price`, `fd-delta`, `fd-gamma`,
`fd-vega`, `pathwise-delta`, `pathwise-vega`, or `lr-delta`.

Compare `gpu-reference` with `gpu-batch` for the same portfolio workload, seed,
path count, block count, and metric. Compare `gpu-batch-marginals` with
`gpu-individual` for marginal launch batching. Portfolio fields in those two
marginal-only rows are intentionally NaN: marginal standard errors do not
recover the cross-contract covariance needed for portfolio uncertainty.

The CSV records requested blocks. Actual blocks are capped for tiny workloads.
Use a quiet machine, Release builds, warm-ups, and multiple timing repetitions.
Inspect both kernel and total time. No automated speed threshold is imposed:
hardware, thermal limits, WSL scheduling, and workload size affect results.

The benchmark gate requires finite portfolio statistics and absolute analytical
z-scores below six. This is a stochastic diagnostic, not a proof. Finite-difference
targets are analytical stencils; the gate does not test truncation bias relative
to the exact derivative.

## Resource reports and profiling

```bash
./build.sh build -DQMC_CUDA_RESOURCE_REPORT=ON
ncu --set full --launch-count 1 \
  --kernel-name 'regex:.*european_risk_kernel.*' \
  ./build-cuda126/risk_benchmark 10000 4 1 304 fd-gamma
```

The CUDA target includes line information. Inspect registers, local-memory spills,
occupancy, instructions, and execution time. The metric filter prevents the first
profiled optimized kernel from being an unrelated price calculation. Profiling
changes timings; use unprofiled runs for performance claims.

## Phase 5 validation

The CPU suite covers CRR versus Black-Scholes, exercise ordering on a common
grid, American put refinement, the positive-rate non-dividend call limit,
deterministic and expiry cases, and malformed requests. Polynomial QR checks
recover known coefficients and reject a deficient design.

Policy checks cover independent valuation versus an aligned tree, European
reduction to Black-Scholes, worker-count invariance, repeated training,
degree fallback, empty ITM sets, seed separation, memory-budget overflow and
invalid policies. Known-path checks verify payment date, discounting and stopping.
The independent-seed experiment applies to a European schedule, where no policy
approximation obscures the analytical sampling reference.

The Bermudan/tree acceptance tolerance includes an explicit policy/tree allowance
in addition to sampling uncertainty. It must not be described as a pure z-score
check for the optimal Bermudan value.

The GPU suite covers statistical comparison with CPU valuation, independent-seed
European references, tiny and partial blocks, all supported block sizes, geometry
invariance, buffer growth/shrink reuse, deterministic exercise and invalid input.
The sanitizer runner executes this suite separately from the Phase 4 tests.

```bash
./build.sh test -R 'Tree|Bermudan'
bash scripts/validate.sh --cpu --bermudan
bash scripts/validate.sh --sanitizers --benchmark --bermudan
```

Phase 5 passed the complete target CUDA 12.6 test suite. Memcheck, initcheck,
racecheck and synccheck completed cleanly on both the optimized risk suite and
the Bermudan GPU suite. The benchmark checks and independent Bermudan demo also
completed. This is evidence for the tested configurations, not every possible
contract or input magnitude.

CPU tests also passed address and undefined-behavior checks in the development
environment, with leak detection disabled for the tracing limitation described
above. A separate complete build compiled and linked with NVCC 13.0/GCC 14.
The target CUDA 12.6 runtime results, rather than that compilation alone, establish
the validated project setup.

The standalone [CUDA basics example](02-cuda_basics.md) is a separate teaching program.
Its execution and sanitizer checks are not included in the pricing validation
runner. Use the commands in that tutorial to check it on the target machine.

## WSL debugger access

A sanitizer startup failure mentioning the WDDM debugger interface means the
instrumentation did not initialize. Passing GoogleTests underneath that failure
does not count as a sanitizer pass. Inspect the tool summary and exit status.

For the previously observed Windows/WSL driver setup, enabling the NVIDIA debug
interface resolved this startup failure. In an administrator Windows PowerShell:

```powershell
reg.exe add "HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger" /v EnableInterface /t REG_DWORD /d 1 /f
reg.exe add "HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm" /v EnableDebugInterface /t REG_DWORD /d 1 /f
```

Save running WSL work before `wsl --shutdown`, reopen Ubuntu, and rerun a focused
sanitizer command. These are Windows configuration steps, not repository build
steps. A new driver or WSL setup may have different requirements.

## Generated artifacts

Validation directories, root CSV output files and downloaded Debian
packages are ignored. Keep run output outside source commits. CSV test fixtures
can still be committed deliberately in a test-data directory.

The harness intentionally creates local validation directories. An ignored
output directory on disk is not evidence that it is tracked or pushed.
Check the index separately:

```bash
git ls-files -- \
  ':(glob)validation-*/**' \
  ':(glob)**/*.deb' \
  ':(glob)**/*.deb.*' \
  ':(top,glob)*.csv'
```

No output means those patterns match no currently tracked files. A successful
run's logs should remain available locally without entering source commits.
Generated outputs are excluded from version control. They may remain locally
for inspection. Ignore rules do not remove previously tracked files; if the
index lists generated artifacts, remove them from tracking with `git rm --cached`.

## Phase 6 study checks

The study unit tests verify known-sample across-run statistics, conditional-variance
subtraction, invalid result rejection, nested schedules and exact physical-date
alignment. CTest runs a quick CPU study and, for CUDA builds, a quick comparison
of CPU/GPU valuation on matched policies. If Python 3 is available, the integration
checks parse all CSVs, independently recompute summaries and verify stream
allocation, metadata consistency and rejected CLI requests. Without Python, these
entries perform execution smoke checks.

```bash
./build.sh test -R Study
./build.sh --cpu test -R Study
./build.sh study quick both atm-put 4
```

The complete Phase 6 CTest suite and quick CPU/GPU studies across all preset
cases passed on the target CUDA 12.6 setup. CPU tests and the full ATM-put CPU
profile also passed locally, including address and undefined-behavior checks
with the leak-detection limitation described above. A separate complete build
compiled and linked with NVCC 13.0/GCC 14.

These checks do not establish convergence of every configuration or certify
policy optimality. Full GPU studies remain a separate numerical experiment.
See [Convergence](09-convergence.md) for fresh-seed confirmation and the distinction
between conditional SE, training variation and policy bias.
No American obstacle-PDE reference is included in Phase 6.

## Bound terminology

A fixed admissible policy has expected discounted payoff below the optimal
Bermudan value. A valid martingale dual expectation supplies an upper bound.
Phase 8 estimates both with a stopped-martingale lower control and paired
gap statistics. Its confidence envelope is an approximate conditional CLT
statement, not a deterministic finite-sample guarantee. See
[Primal-dual bounds](14-primal_dual.md).

## Timing-probe checks

```bash
./build.sh test -R Timing
./build.sh timing 262144 20 3 128
```

CPU tests verify clock-delta arithmetic and timing summaries. The CUDA smoke test
runs warmed, fixed-seed valuations and, when Python is available, independently
checks the output structure and statistics. It deliberately permits timing-order
discrepancies: the probe records them as diagnostic evidence. Price/SE repetition
failures still cause a nonzero probe exit status.

This follow-up does not modify the pricing kernel or replace a reported timer.
The original timing probe passed target execution checks. Host tests and compile/link checks
are separate from that execution. See [Timing diagnostics](12-timing.md) for the
five output files and the interpretation of completion versus clock agreement.
Phase 7 adds the separate obstacle-PDE suite documented below.

## Shared host-clock follow-up

The preceding probe revision passed the target test suite and repeated every
fixed-policy price and SE exactly. Both grids showed raw host intervals about
1.0909 times the steady-clock intervals. CUDA event intervals fit inside the
raw host wrapper within the probe's diagnostic allowance, including all measured
64-interval calls. This is evidence of clock disagreement, not proof of its cause.

The new shared timer is used by CPU/GPU pricing, risk, Bermudan training and
valuation, and benchmark wrapper totals. Tests cover duration conversion, the
portable fallback conversion and monotonic reads. The diagnostic probe retains
its original steady, wall and raw readings. Its total-versus-wrapper check now
uses the selected production clock, and run.txt identifies that clock.

Run the target checks after rebuilding:

```bash
./build.sh build -DBUILD_TESTING=ON &&
./build.sh test &&
./build.sh timing 262144 20 3 128 &&
./build.sh timing 262144 20 3 0
```

The shared-clock migration passed the target execution checks. Do not reinterpret an older
validation result as acceptance of this revision. No speed threshold or clock
rescaling is introduced. See [Timing diagnostics](12-timing.md) for interpretation.

## Phase 7 PDE checks

The preceding shared-clock follow-up passed all target tests, both grid probes
and price/SE repeatability. Corrected totals accommodated every measured kernel
interval. The separate steady-clock rate discrepancy remains observable.

New PDE tests cover Black-Scholes refinement, American trees, grid obstacles,
PSOR residuals and nonconvergence, separate time/domain refinement, negative
rates, deterministic cases, malformed inputs and independent policy comparisons.
GPU differential tests cover mixed batches, non-power-of-two systems, tiny
systems and workspace grow/shrink reuse. The target CUDA 12.6 GPU tests and PDE device checks passed.

```bash
./build.sh test -R Pde
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool initcheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool synccheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
```

The existing validation runner does not yet select the PDE suite for its focused
sanitizer passes; use these explicit commands. PDE residuals are numerical
consistency diagnostics, not MC standard errors or certified price error bounds.
See [PDE pricing](10-pde.md) for scopes, tolerances and convergence limitations.

## Steady-clock revision

Production host intervals use std::chrono::steady_clock on every platform.
CLOCK_MONOTONIC_RAW remains diagnostic only. Availability and agreement with
CUDA events do not establish physical-time accuracy. A requested sleep is not
an independent time standard, so no automatic sleep-based clock selection or
rescaling is performed. Historical RAW totals must retain their clock labels.

The former RAW-based follow-up passed execution checks, but did not establish
absolute clock accuracy. Returning totals to steady may restore kernel_gt_total
flags on the affected WSL machine. Retain those flags rather than hiding them.
The new live test compares enclosing steady-clock read windows across actual
elapsed intervals. It is a consistency test, not physical clock calibration.

Rebuild and run ./build.sh check, then repeat the timing probe and a benchmark.
The clock-only prediction under the prior ratio is about 8.33% lower than RAW,
but real reruns vary. Do not rescale old CSVs or impose this as a speedup gate.

## Phase 8 validation

Tests cover analytical terminal bounds, raw policy replay, conditional centering,
deterministic bad policies, aligned references, negative rates, worker invariance,
paired covariance and invalid budgets/seeds. GPU tests cover statistical backend
comparison, geometry, partial blocks and workspace reuse. An optional Python CLI
check independently parses metadata and checks output relationships.

```bash
./build.sh test -R Dual
./build.sh sanitize dual
./build.sh check
```

check now sanitizes both PDE and dual suites after the full CTest run.
Target execution of the new dual suite remains pending. Local compile/link or
host sanitizer passes do not substitute for those device checks. See
[Primal-dual bounds](14-primal_dual.md) for the model and statistical limitations.
