# Architecture

## Public APIs

`price_european(option, config)` preserves the Phase 2 one-shot CUDA API.

`price_cpu(contract, config, workers)` prices supported contracts on CPU.

`GpuWorkspace::price(contract, config)` prices them on GPU with reusable
resources.

The new path API requires double precision.
Workers one gives a serial CPU baseline.
Zero selects hardware concurrency, capped by useful chunks and 1024.

`Contract` wraps `OptionSpec` with a product, schedule, barrier settings,
and an optional fixed geometric control coefficient.

`MCConfig` retains paths, seed, antithetic mode, reduction, precision,
and GPU geometry. GPU geometry is validated but does not affect CPU
work partitioning.

## Files and ownership

| File | Responsibility |
| --- | --- |
| `paths.hpp` | Contracts, analytics, CPU API, GPU workspace declaration |
| `detail/path_sample.hpp` | Shared CPU/device evolution and payoffs |
| `paths.cpp` | Contract validation and analytical references |
| `cpu_pricer.cpp` | CPU Philox, chunks, scheduling, merging |
| `path_pricer.cu` | GPU RNG, kernel, reductions, reusable resources |
| `detail/moments.hpp` | Mergeable Welford mean and variance |
| `path_demo.cpp` | Calls, puts, and analytical references |
| `path_benchmark.cpp` | Serial/multicore and fresh/reused comparisons |

## CPU scheduling and randomness

Observations are partitioned into fixed chunks of 2048.
Workers claim chunk indices using a relaxed atomic counter.

Every chunk has exactly one writer and local statistics.
Joining workers publishes completed statistics before host merging.
Chunks merge in index order, independent of which worker processed them.

Random123 Philox4x32 uses seed low/high words as its key.
Its counter contains observation low/high words and draw-block low/high
words. Each observation has a disjoint counter range.

Four output words make two open-interval uniforms.
Box-Muller produces two normals, caching the second.

Worker count does not change the RNG mapping or reduction tree.
Price and standard error therefore repeat across worker counts in a
fixed executable/environment.

This is pseudorandom simulation, not a mathematical proof of independence
or a cryptographic generator.

GPU cuRAND Philox assigns subsequences by global thread ID, retaining
the Phase 2 mapping. Changing geometry can change samples.

CPU and GPU use different mappings and normal transformations.
Compare them statistically, not bit for bit.

## Memory and execution

Each path maintains log spot, sums, extrema, and survival weight.
Antithetic sampling maintains two path states but uses one normal draw
with opposite signs.

No full path matrix is stored.
State is logically thread-local; register pressure can cause spills.
Only per-block moments cross the GPU/host boundary.

A workspace owns a device partial array, host array, and two CUDA events.
It grows when needed and retains capacity.

Calls are synchronous and use the default stream.
A workspace is not safe for concurrent calls.
Construct separate workspaces for concurrent clients and use each on its
construction device.

Persistent RNG states, custom streams, pinned transfers, CUDA Graphs,
and thread pools are future optimizations.

## Timing and errors

Kernel time includes RNG initialization, evolution, and block reduction.

Reusable total time includes per-call setup, transfer, and host merging,
but excludes workspace construction and destruction.
If capacity grows, that allocation is included.

The fresh benchmark explicitly measures the full workspace lifecycle.

Invalid inputs return errors before simulation.
The GPU workspace constructor itself initializes CUDA.

Device failures still abort through `CUDA_CHECK`.
Host allocation or thread creation can throw.
Using a workspace on another current device throws a logic error.

Non-finite path statistics return `NumericalFailure`.
Finite inputs alone do not ensure numerical stability at extreme magnitudes.

## Validation boundaries

CPU/device payoff code is shared.
CPU/GPU agreement alone cannot prove payoff correctness.

Analytical European, geometric Asian, and restricted down-out call
references provide independent checks.

Known synthetic paths verify lookback conventions.

Control identity, barrier inequalities, partial blocks, workspace growth,
and CPU worker invariance test different parts of the implementation.

Statistical gates are regression checks with a nonzero false-alarm
probability.
