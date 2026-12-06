# Diagnosing GPU timing discrepancies

The full Phase 6 runs produced repeatable pricing results but inconsistent timing:
some rows reported a kernel interval longer than the enclosing host call, and the
same policy/configuration ran much slower later in a study. This document does
not attribute those observations to a particular driver, clock or power condition.

`timing_probe` collects evidence while leaving the pricing kernel and its reported
values unchanged. This is a Phase 6 diagnostic follow-up. The Phase 7 obstacle-PDE
implementation has not started.

## Build and run

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Timing
./build.sh timing 262144 20 3 128
```

The probe is a CUDA-only target. CPU-only builds include its host helper tests,
but do not build the executable.

Arguments are optional and positional:

```text
timing_probe [PATHS] [REPETITIONS] [WARMUPS] [BLOCKS] [NEW_DIRECTORY]
```

Defaults are 262144 payoff evaluations, 20 measurement rounds, 3 warmup calls per
policy and 128 blocks. Paths must be even and at least four. Repetitions must be
2..10000; warmups must be 1..10000. Zero blocks uses the workspace's automatic
occupancy-based sizing. Threads per block are fixed at 128.

To reproduce the study's automatic grid selection in a separate run:

```bash
./build.sh timing 262144 20 3 0
```

A default run writes `timing-probe-<epoch-microseconds>/`. An explicitly named
output directory must not already exist:

```bash
./build.sh timing 262144 100 5 128 timing-probe-fixed-grid
```

These directories are ignored by Git. They remain available locally for analysis.

## Frozen policies and order

The probe trains two quadratic ATM-put policies once on 65536 unpaired paths,
using training seed 100000. Their exercise schedules have eight and 64 intervals
on the same 64-step denominator used by `exercise_study`, including time zero.
The model is S=K=100, r=0.05, volatility=0.2, T=1, without dividends.

Both policies finish training before GPU warmup begins. The same workspace then
warms up on both schedules, retaining enough capacity for either. Measured calls
reuse the policies and valuation seed 100001, with antithetics enabled. Training,
workspace construction and warmup are outside the recorded measurement rounds.

These repetitions are timing trials, not independent Monte Carlo observations.
Price, conditional SE and observation count must repeat within the fixed build,
device and launch configuration. A mismatch is recorded and causes a nonzero
exit status. Changing the grid can change reduction rounding across separate
runs, so bit equality across different grid configurations is not required.

Each round measures both schedules in three modes. Mode order rotates between
rounds, and schedule order reverses on alternate rounds. This reduces simple
position confounding without claiming to eliminate all time-dependent effects.

## Three measurement modes

| Mode | Extra CUDA events around the workspace call |
| --- | --- |
| `plain` | None; only host-clock snapshots are added |
| `bracketed` | Record an outer start before the call, then an outer stop afterward |
| `anchored` | Also wait for the outer start event before beginning the host measurement |

The underlying workspace's existing kernel events remain active in every mode.
Both event-bracket modes wait for the outer stop before reading its interval.
`plain` has no outer-event measurement, so that CSV field is empty.

Extra event calls and synchronization can change submission behavior. If the
anomaly disappears only in anchored mode, that is useful evidence about the
measurement conditions, not proof that the original pricing timer is fixed.

The outer interval includes applicable transfers and host submission/merge gaps
between its device timestamps. It is not another pure-kernel measurement.
The wrapper host interval covers only the workspace call, excluding the probe's
outer-event recording and waiting operations.

## Clock readings

Every measured call records:

- The workspace's original CUDA-event kernel interval.
- The workspace's original `steady_clock` total call time.
- A surrounding `std::chrono::steady_clock` interval.
- A surrounding `std::chrono::system_clock` interval.
- A surrounding `CLOCK_MONOTONIC_RAW` interval when available.
- The outer CUDA-event interval in the two bracket modes.

The clock snapshots are consecutive reads, not simultaneous observations. Small
differences include clock-read overhead. The host APIs may also share underlying
hardware; they are not three physically independent clocks. `system_clock` can
be adjusted, so negative wall-clock deltas are retained as diagnostic observations.

Raw-clock fields are empty when that clock is unavailable. No timing value is
clamped to force an expected ordering.

Before and after the measurement rounds, three calibration trials bracket an
approximately 50 ms host sleep with host snapshots and synchronized CUDA events.
They compare clock behavior over an idle interval. Sleep can overshoot and event
submission adds overhead, so exactly 50 ms is not an acceptance condition. These
calibrations do not measure GPU kernel throughput.

## Output files

| File | Contents |
| --- | --- |
| `calls.csv` | Every measured call, mode, schedule, epoch timestamp, clocks and repeat check |
| `summary.csv` | Minimum, median, nearest-rank p95 and maximum for each mode/schedule/metric |
| `checks.csv` | Counts of price mismatches and timing-order discrepancies |
| `calibration.csv` | Before/after sleep-based clock comparisons |
| `run.txt` | Configuration, GPU/PCI identity, compiler, driver/runtime and completion status |

In `checks.csv`, `kernel_gt_reported_total` counts every strict reversal.
The material-discrepancy counters use a diagnostic allowance:

```text
a > b + 0.05 milliseconds + 2% of abs(b)
```

That allowance is a reporting threshold, not a claim about expected platform
accuracy. Signed raw measurements remain in `calls.csv` for other analyses.
`material_kernel_gt_raw` counts only calls with an available raw-clock reading.

`status=complete` means all output was written. Check the process exit status and
`repeat_mismatches` too. Timing discrepancies do not themselves fail the probe:
they are the observations it was created to collect. A clean CTest result does
not establish agreement between host and GPU clocks.

## Optional GPU telemetry

In another terminal, collect telemetry during a sufficiently long probe:

```bash
nvidia-smi \
  --query-gpu=timestamp,index,pci.bus_id,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,utilization.gpu \
  --format=csv --loop-ms=200 > timing-telemetry.csv
```

Run the probe in the first terminal, then stop telemetry with Ctrl+C after the
probe completes. Match its PCI bus identity to `run.txt`; CUDA-visible ordinals
and nvidia-smi indices are not guaranteed to name the same device. Unsupported
telemetry may be reported as N/A, especially in WSL. Telemetry polling also has
cost, so retain an unmonitored run for comparison.

This command only reads telemetry. Do not change power limits or lock clocks as
part of the first diagnostic run. Record whether the laptop is plugged in and
whether other GPU workloads were active.

## Validation and interpretation

Host tests cover clock-delta arithmetic, missing raw-clock readings, material
thresholds and summary statistics. The GPU smoke check uses small valuations.
With Python available, it independently parses the outputs, recomputes timing
summaries, checks row counts and verifies fixed-seed valuation results. It does
not reject the timing anomaly being investigated.

The local development environment can compile and link the CUDA executable, but
cannot execute it on the target GPU. Run it on the pinned CUDA 12.6 setup and
return calls.csv, summary.csv, checks.csv, calibration.csv and run.txt. Telemetry
is optional. The existing pricing test suite remains applicable.

Interpret the data before changing the production timers. Compare plain versus
bracketed/anchored modes, kernel versus enclosing event intervals, host-clock
agreement and before/after calibration. Diagnose large temporal changes with
telemetry or profiling. Do not quote performance ratios from contradictory clocks.

Running under a profiler or Compute Sanitizer changes execution conditions; those
runs serve diagnosis and correctness checks rather than ordinary speed claims.

## References

- [CUDA event API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__EVENT.html)
- [CUDA timing guidance](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#timing)
- [NVIDIA-SMI documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
