# GPU and host timing diagnostics

Timing answers two different questions: how long the GPU kernel executes, and
how long the caller waits for a result. The first helps explain kernel behavior;
the second determines application latency and useful end-to-end throughput.
Neither measurement establishes pricing accuracy.

## What the timers measure

CUDA events bracket the pricing kernel. That interval includes its RNG work,
path evolution, payoff and on-device reduction. It excludes setup before the
start event, the final device-to-host copy and the host merge.

The production host timer encloses the synchronous pricing call. It includes
validation, applicable allocations and transfers, kernel completion and the host
merge. Reused-workspace calls exclude workspace construction. Fresh-workspace
benchmark wrappers additionally include construction and destruction.

CPU totals include the CPU work performed inside their timed scope, including
worker startup/join when applicable. Bermudan training time is reported separately
from frozen-policy valuation time.

Compare matching scopes, workloads, path budgets and precision. A speed claim
needs trustworthy clocks as well as equivalent numerical work.

## Why the probe exists

The full Phase 6 studies reported some CUDA kernel intervals longer than their
enclosing host calls. Identical configurations also slowed substantially later
in those studies. The probe isolates repeatable valuation workloads and records
multiple clocks without changing prices or rescaling measurements.

The PDE implementation is documented separately in [PDE pricing](10-pde.md).

## Observed target results

The original probe ran on an RTX 4090 Laptop GPU under WSL, GCC 11.4, CUDA runtime
12.6 and driver capability 12.7. Both fixed 128-block and automatic-grid runs
completed with no price, standard-error or observation-count repetition failures.
The accompanying target CTest suite passed.

Each run measured 120 calls. All 60 calls with 64 exercise intervals exceeded
the enclosing steady-clock duration by the diagnostic threshold. None exceeded
the raw host wrapper by that threshold. Synchronizing the outer start event did
not eliminate the discrepancy.

Across both runs, raw intervals were approximately 1.0909 times steady intervals.
The sleep calibrations showed about 50.07 ms on steady/wall clocks and 54.62 ms
on the raw clock, with CUDA events around 54.8 ms. Those are observations from
that setup, not a universal correction factor.

The data support a host-clock rate disagreement. They do not identify the WSL,
clock-adjustment, virtualization or driver mechanism responsible. They also do
not establish the cause of the earlier large slowdown later in a full study.

## Shared production host clock

`include/qmc/detail/host_clock.hpp` selects Linux `CLOCK_MONOTONIC_RAW` when its
initial read succeeds. Otherwise it uses `std::chrono::steady_clock`. Selection
is fixed for the process and shared by the pricing engines and benchmark totals.

Linux's raw clock avoids frequency adjustments applied to the adjusted monotonic
clock. This distinction motivates its use here; raw does not mean independently
certified physical time on every virtualized machine.

A later raw-clock read failure raises `std::system_error`. The timer never switches
between unrelated epochs within an interval. CUDA runtime failures retain their
existing handling. No result structure or pricing estimator changes.

CPU pricing, CPU risk, Bermudan training/valuation, GPU host totals and fresh-call
benchmark wrappers use the shared clock. CUDA event kernel timing is unchanged.
The probe deliberately retains its separate steady, wall and raw snapshots.

Benchmark programs print `host_clock=...` to stderr, preserving their CSV schemas:

```bash
./build.sh risk 1000000 8 5 304 > risk.csv 2> risk-metadata.txt
./build.sh benchmark 1000000 64 8 5 > paths.csv 2> paths-metadata.txt
./build.sh run reductions 1000000 5 > reductions.csv 2> reductions-metadata.txt
```

Study and timing-probe directories store `host_clock` in run.txt. Older studies
without this field used the preceding steady-clock implementation. Do not compare
old and new host timings as if their clock sources were identical.

## Build and run the probe

```bash
./build.sh build -DBUILD_TESTING=ON &&
./build.sh test &&
./build.sh timing 262144 20 3 128 &&
./build.sh timing 262144 20 3 0
```

The executable is CUDA-only; its host helper tests also run in CPU-only builds.
Arguments are optional and positional:

```text
timing_probe [PATHS] [REPETITIONS] [WARMUPS] [BLOCKS] [NEW_DIRECTORY]
```

Defaults are 262144 payoff evaluations, 20 rounds, 3 warmups per policy and
128 blocks. Paths must be even and at least four; repetitions are 2..10000 and
warmups 1..10000. Zero blocks selects automatic sizing. Threads per block stay
at 128. The optional output directory must not already exist; otherwise the
probe creates an ignored `timing-probe-<epoch-microseconds>/` directory.

The probe trains quadratic ATM-put policies once on 65536 unpaired paths with
seed 100000. Exercise schedules contain eight and 64 intervals, including time
zero, on the study's common 64-step denominator. Both use S=K=100, r=0.05,
volatility=0.2 and T=1, without dividends.

Both policies finish training before warmup. Measured calls reuse one workspace,
valuation seed 100001 and antithetic observations. Repetitions are timing trials,
not independent statistical evidence. Changing the grid may change reduction
rounding between separate runs, while each fixed configuration must repeat.

## Three modes and calibration

| Mode | Additional instrumentation |
| --- | --- |
| `plain` | Host snapshots only |
| `bracketed` | Outer CUDA start and stop events around the workspace call |
| `anchored` | Also synchronize the outer start before the host interval |

Mode order rotates; schedule order reverses on alternate rounds. The existing
kernel events remain active in all modes. Extra instrumentation can change
submission behavior, so compare modes rather than assuming they are equivalent.

Outer event intervals can include transfers and host submission/merge gaps.
They are not pure kernel measurements. Wrapper host intervals exclude the probe's
outer event recording and synchronization operations.

Three calibration trials before and after measurements bracket a roughly 50 ms
host sleep with host snapshots and synchronized events. Sleep may overshoot and
API calls add overhead. Exactly 50 ms is not an acceptance condition.

## Output files

| File | Purpose |
| --- | --- |
| `calls.csv` | All calls, prices, SEs, clock readings and repeat checks |
| `summary.csv` | Minimum, median, nearest-rank p95 and maximum per group |
| `checks.csv` | Repetition failures and timing-discrepancy counters |
| `calibration.csv` | Before/after sleep-based clock comparisons |
| `run.txt` | Configuration, GPU identity, clock source and completion |

Probe version 2 uses the selected production clock for
`material_reported_total_gt_selected_wrapper`. The independent kernel-versus-
steady and kernel-versus-raw counters remain, so the original disagreement stays
visible after migration. Version 1 compared reported total with steady only.

Material discrepancies use `a > b + 0.05 ms + 0.02 * abs(b)`. This is a reporting
allowance, not a clock-accuracy guarantee. All strict kernel/total reversals are
also counted. No timings are clamped. Wall-clock adjustments can produce negative
wall intervals; unavailable raw fields are empty. Clock reads are consecutive,
not simultaneous, and may share underlying hardware.

`status=complete` means outputs were written. Check exit status and repetition
failures too. Timing flags alone do not fail the probe. A passing CTest smoke
check does not certify clock agreement.

## Validation and next step

Host tests cover duration arithmetic, portable fallback conversion, stable source
selection, monotonic reads and diagnostic summaries. The Python GPU smoke checker
independently recomputes summaries and verifies repeated results. These checks
complement the existing pricing tests; they do not replace device sanitizers.

The shared-clock follow-up passed the target CUDA 12.6 test suite. Both new
probe grids retained exact price/SE repeatability, and every measured kernel
interval fit inside its corrected host total. Selected-wrapper discrepancy
counters were zero. The steady-clock rate disagreement remains visible by design.
A fresh full study can separately investigate the earlier temporal slowdown.

Do not multiply old timings by 1.0909 or quote speedups from contradictory clocks.
Profiler and sanitizer runs alter execution conditions and serve diagnosis rather
than ordinary performance claims.

Optional telemetry, collected in another terminal during a longer run:

```bash
nvidia-smi \
  --query-gpu=timestamp,index,pci.bus_id,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,utilization.gpu \
  --format=csv --loop-ms=200 > timing-telemetry.csv
```

Stop with Ctrl+C after the probe finishes. Match PCI identity to run.txt; CUDA
ordinals and nvidia-smi indices may differ. WSL may report unsupported fields as
N/A. Polling has overhead, so keep an unmonitored comparison. Record AC power and
other active GPU work; do not change clocks or power limits for the first check.

## References

- [Linux clock_gettime](https://man7.org/linux/man-pages/man2/clock_gettime.2.html)
- [CUDA event API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__EVENT.html)
- [CUDA timing guidance](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#timing)
- [NVIDIA-SMI documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
