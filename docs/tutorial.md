# CUDA and Monte Carlo tutorial

## Start with an independent observation

For ordinary European Monte Carlo, one observation is one discounted payoff.

With antithetic sampling, one observation is the average of two payoffs
using Z and -Z. These legs are correlated on purpose.
Count pair averages, not legs, when estimating uncertainty.

A GPU thread can process many observations in a grid-stride loop.
Thousands of threads perform similar work concurrently.

Time steps within one path remain sequential because the next state
depends on the previous state.
Adding more steps increases work per path; it does not make those steps
independent.

## Follow one GPU call

1. Validate the contract and sampling configuration.
2. Select a grid using occupancy or explicit settings.
3. Each thread initializes cuRAND Philox and processes observations.
4. It maintains a Welford accumulator for discounted observations.
5. Shared memory or warp shuffles merge thread statistics into block
   statistics.
6. Copy block statistics to the host and merge them in a fixed order.

Warp shuffles exchange values between lanes without a shared-memory
round trip. That does not automatically make the entire kernel faster.

Philox setup, exponentials, statistical updates, and spills may dominate.
The Phase 2 measurements already showed that the shared-memory version
can be competitive.

## Registers, shared memory, and occupancy

A thread's local state is ideally held in registers.
A warp-based reduction uses shared memory for one result per warp.
A traditional block reduction stores one result per thread and
synchronizes repeatedly.

Occupancy measures how much work can reside on an SM, not how efficiently
the kernel uses it.

More resident warps can hide latency, but forcing low register counts
may add spills.

`__launch_bounds__(1024)` tells the compiler the largest supported block
size. It does not select that size and can affect register use.

Start around 128 or 256 threads, measure, and inspect Nsight before tuning.

The kernel avoids writing every simulated spot to global memory.
There is little path-array coalescing to optimize yet.

If Longstaff-Schwartz later stores exercise-date states, layout and
coalescing become central.

## CPU parallelism is a separate baseline

CPU workers process independent chunks using `std::jthread`.

No lock protects the payoff accumulator because each chunk owns its
statistics. A single atomic counter assigns work.

Fixed chunk boundaries and merge order preserve reproducibility.

Thread startup and joining are included in timings.
A persistent pool might improve small repeated requests, but should be
justified by measurements.

## Distinguish throughput from useful accuracy

Four times as many independent observations usually halve standard error,
costing about four times the sampling work.

Variance reduction can improve accuracy without that proportional cost.
A control variate may be more valuable than a faster reduction.

Measure both kernel time and full pricing time.

Reusing buffers removes repeated allocation and event creation, but
default-stream scheduling, transfers, and host work remain.

The lower-is-better `total_ms * se^2` metric is a local efficiency proxy
when variance scales as 1/N.
It does not account for bias or changed contracts.

Compare CPU and GPU using the same product, schedule, estimator, and
precision. Do not describe a serial CPU comparison as an optimized
multicore comparison.

Use the profiler to investigate bottlenecks, then ordinary runs to report
timings.
