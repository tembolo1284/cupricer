# CUDA and Monte Carlo tutorial

## Start with an independent observation

For ordinary Monte Carlo, one observation is one discounted payoff.

With antithetic sampling, one observation is the average of two
discounted payoffs generated using Z and -Z. Those legs are correlated
on purpose. Count pair averages, not legs, when estimating uncertainty.

This distinction connects the financial estimator to the parallel
implementation. The work unit must preserve the statistical meaning of
an observation.

## Why Monte Carlo suits a GPU

Different simulated paths can usually evolve independently. Thousands
of GPU threads can therefore perform similar calculations concurrently.

Time steps within one path remain sequential because the next state
depends on the previous state. Adding more steps increases work per
path; it does not make those steps independent.

A thread does not need to own exactly one path. In a grid-stride loop,
each thread processes several observations, accumulating local results.

This separates the number of launched threads from the number of
simulated paths.

## Follow one pricing call

1. Validate the contract and sampling settings.
2. Select a grid using occupancy or explicit geometry.
3. Initialize one cuRAND Philox state per GPU thread.
4. Evolve paths and calculate discounted observations.
5. Accumulate thread-local Welford statistics.
6. Merge thread statistics into block statistics.
7. Copy block statistics to the host.
8. Merge blocks in a fixed order to obtain price and standard error.

A reusable workspace retains the buffers and timing events between
calls. It does not retain RNG states, so each call still initializes
the generator states.

## Registers, shared memory, and reductions

Thread-local path state is ideally held in registers. Registers are
fast, but each SM has a finite register budget.

Shared memory is visible to threads in a block. The traditional
reduction stores one statistics record per thread and repeatedly merges
pairs, synchronizing between stages.

The warp version first merges within each warp using shuffle
instructions. It stores one result per warp in shared memory, then
uses the first warp to finish the block reduction.

Warp shuffles avoid some shared-memory traffic and synchronization.
They do not guarantee a faster pricing kernel. RNG setup, exponentials,
statistical updates, and spills may dominate.

The Phase 2 measurements showed that shared-memory reduction can remain
competitive.

## Occupancy and launch bounds

Occupancy describes how many warps can reside on an SM relative to its
capacity. It is a resource measure, not a direct measure of useful work.

More resident warps can help hide latency. Reducing register usage too
aggressively can introduce spills and make a kernel slower.

`__launch_bounds__(1024)` tells the compiler the largest supported
block size. It does not force every launch to use 1024 threads.

The compiler can adjust register allocation to accommodate that bound.
This fixed the earlier large-block resource failure, but it remains
a performance tradeoff.

Start around 128 or 256 threads, measure, and inspect Nsight before
tuning further.

## Why paths are not stored in a large matrix

The current products need running state rather than the complete path:

- Asians need running sums or log sums.
- Barriers need current state and survival information.
- Lookbacks need running extrema.

Keeping this state within the thread avoids writing every simulated
spot to global memory.

Consequently, there is little path-array coalescing to optimize yet.
If Longstaff-Schwartz later stores exercise-date states, memory layout
and coalescing become central.

## CPU parallelism

The CPU implementation divides observations into fixed chunks.
`std::jthread` workers claim and process chunks.

Each chunk owns its statistics, so the payoff loop needs no accumulator
lock. A single atomic counter distributes work.

Randomness is indexed by observation rather than worker. Fixed chunk
boundaries and a fixed final merge order preserve results when the
worker count changes.

Thread startup and joining are included in timings. For small requests,
their overhead can outweigh the benefit of extra workers.

A persistent pool is a possible later optimization, guided by
measurement.

## Randomness and reproducibility

Philox produces pseudorandom output from a counter and key. This makes
parallel stream allocation explicit.

On CPU, the counter identifies the observation and draw block.
On GPU, cuRAND subsequences are assigned by thread ID.

A fixed seed makes experiments repeatable under a defined execution
configuration. It does not make a result accurate or prove that the
pricing formula is correct.

Changing GPU geometry can change samples. CPU and GPU results should
agree within statistical uncertainty, not necessarily in their bits.

## Accuracy is part of performance

Four times as many independent observations usually halve standard
error, requiring about four times the sampling work.

Variance reduction can improve accuracy without that proportional cost.
A control variate can be more valuable than a faster reduction.

The benchmark's `total_ms * se^2` is a local efficiency proxy when
variance scales as 1/N. Lower is better under that approximation.

It does not account for bias, model error, or a changed contract.
Compare like products, schedules, estimators, and precision choices.

## Measure the whole call

Kernel time measures GPU execution inside CUDA events.
Full pricing time also includes host setup, transfers, and merging.

Reusing buffers removes repeated allocations and event creation, but
other overhead remains. A faster kernel may barely change total time
when setup dominates.

Compare against both serial and multicore CPU implementations.
Do not describe a serial CPU comparison as an optimized multicore
comparison.

Use Nsight to investigate bottlenecks, then ordinary benchmark runs to
report timings. Profiling changes execution costs.

See [Quick start](quick_start.md) for commands and
[Financial mathematics](financial_math.md) for the estimators and payoffs.
