# Architecture

## Public APIs

The project provides three pricing interfaces.

| API | Purpose |
| --- | --- |
| `price_european(option, config)` | Phase 2 one-shot CUDA European pricing |
| `price_cpu(contract, config, workers)` | Serial or multicore CPU path pricing |
| `GpuWorkspace::price(contract, config)` | GPU path pricing with reusable resources |

The new path API requires double precision. The Phase 2 European API also
supports float payoff arithmetic with double statistics.

For CPU pricing, one worker gives the serial baseline. Zero selects
hardware concurrency, capped by useful chunks and 1024.

`Contract` wraps `OptionSpec` with a product, schedule, barrier settings,
and an optional fixed geometric control coefficient.

`MCConfig` retains payoff count, seed, antithetic mode, reduction,
precision, and GPU geometry. GPU geometry is validated but does not
affect CPU work partitioning.

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `build.sh` | Build profiles, executable selection, tests, and cleanup |
| `CMakeLists.txt` | Targets, dependencies, language standards, and tests |
| `include/qmc/option.hpp` | Vanilla contract and market parameters |
| `include/qmc/mc_config.hpp` | Sampling and launch settings |
| `include/qmc/pricer.hpp` | Common validation, errors, and Phase 2 API |
| `include/qmc/paths.hpp` | Path contracts, analytics, CPU API, workspace declaration |
| `include/qmc/detail/path_sample.hpp` | Shared CPU/device path evolution and payoffs |
| `include/qmc/detail/moments.hpp` | Mergeable Welford statistics |
| `src/black_scholes.cpp` | European analytical reference |
| `src/paths.cpp` | Path validation and analytical references |
| `src/cpu_pricer.cpp` | CPU Philox, chunks, scheduling, and merging |
| `src/pricer.cu` | Phase 2 European CUDA implementation |
| `src/path_pricer.cu` | GPU path kernel and reusable workspace |
| `src/path_demo.cpp` | Product examples and analytical references |
| `benchmarks/benchmark.cu` | Phase 2 pricing and reduction comparisons |
| `benchmarks/path_benchmark.cpp` | Serial/multicore and fresh/reused comparisons |

## Build targets

`qmc_cpu` contains analytics, contract validation, and CPU pricing. It has
no CUDA runtime dependency.

`qmc` adds the CUDA implementations and links to `qmc_cpu`.

Random123 is a pinned, header-only dependency of the CPU implementation.
cuRAND supplies the GPU normal draws. CUB and Thrust are used by the
Phase 2 benchmark rather than the core pricing algorithms.

GoogleTest is fetched only when testing is enabled.

## CPU scheduling and randomness

Observations are partitioned into fixed chunks of 2048. Workers claim
chunk indices using a relaxed atomic counter.

Each chunk has one writer and local statistics. Joining workers makes
completed statistics available before host merging. Chunks merge in
index order, independent of which worker processed them.

Random123 Philox4x32 uses seed low/high words as its key. Its counter
contains observation low/high words and draw-block low/high words.

Each observation therefore has a disjoint counter range. Four output
words make two open-interval uniforms. Box-Muller produces two normals,
caching the second.

Worker count changes scheduling but not the RNG mapping, chunk
boundaries, or reduction tree. Price and standard error repeat across
worker counts in a fixed executable and environment.

CPU calls create and join workers for each pricing request. A persistent
thread pool is not implemented.

## GPU scheduling and randomness

GPU cuRAND Philox assigns subsequences by global thread ID, retaining
the Phase 2 mapping.

Each thread processes observations in a grid-stride loop. Changing
geometry can change which random draws belong to which observations.

CPU and GPU use different mappings and normal transformations. Compare
their results statistically rather than bit for bit.

Both use pseudorandom generators. Counter separation is an explicit
stream-allocation strategy, not a mathematical proof of independence.

## Path state and memory

Each path maintains log spot, sums, extrema, and survival weight.
Antithetic sampling maintains two path states while using one normal
draw with opposite signs.

No full path matrix is stored. State is logically thread-local, although
register pressure can cause spills to local memory.

Each thread accumulates Welford statistics. Shared memory or warp
shuffles merge them into one statistics record per block. Only these
block records cross the GPU/host boundary.

This streaming design suits the current payoffs. Longstaff-Schwartz
will need additional state storage or a deliberate recomputation
strategy at exercise dates.

## GPU workspace ownership

A workspace owns:

- A device array of block statistics.
- A host array of block statistics.
- Start and stop CUDA events.
- Its construction-device identity and device properties.

Capacity grows when needed and is retained for subsequent calls.

Calls are synchronous and use the default stream. A workspace is not
safe for concurrent calls. Use separate workspaces for separate
concurrent clients, and call each on its construction device.

Destruction releases the resources on their owning device.

Persistent RNG states, custom streams, pinned transfers, CUDA Graphs,
and asynchronous pricing are not implemented.

## Timing boundaries

Kernel time includes RNG initialization, path evolution, payoff
calculation, and block reduction.

Reusable total time includes per-call setup, transfer, and host merging.
It excludes workspace construction and destruction. If capacity grows,
that allocation is included.

The fresh-workspace benchmark explicitly includes construction,
pricing, and destruction.

CPU total time includes allocation, random draws, simulation, worker
startup/join, and final merging.

The benchmark reports medians of repeated timings. The displayed
kernel-time median and total-time median need not come from the same
individual repetition.

## Errors and numerical limits

Invalid inputs return a `PriceResult` error before simulation.
The workspace constructor itself initializes CUDA.

CUDA failures currently abort through `CUDA_CHECK`. Host allocation or
thread creation can throw. Using a workspace on a different current
device throws a logic error.

The new engines return `NumericalFailure` for non-finite statistics.
Finite inputs alone do not ensure stability at extreme magnitudes.

Floating lookbacks ignore strike economically, but the common
`OptionSpec` validation still requires a positive strike.

## Validation boundaries

All 28 tests passed on the CUDA 12.6 setup.

CPU/device payoff code is shared, so CPU/GPU agreement alone cannot
prove payoff correctness.

Independent checks include analytical European, geometric Asian, and
restricted continuous down-and-out call references.

Known synthetic paths verify lookback conventions. Other tests cover
control identity, barrier inequalities, initial barrier touches,
partial blocks, workspace growth, and CPU worker-count invariance.

Statistical gates are regression checks with a nonzero false-alarm
probability. Passing them does not establish correctness for every
contract or parameter range.

## Build orchestration

The root script wraps CMake without changing system-wide CUDA links.

CUDA 12.6 is the default profile. CPU-only and system-toolkit profiles
use separate directories. Debug builds use separate directories too.

Build includes configuration. Run, test, and benchmark use existing
outputs. Clean uses the CMake clean target and preserves configuration.
