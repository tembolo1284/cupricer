# GPU and CPU execution in cupricer

This project runs the same Monte Carlo on two backends: a multicore CPU
implementation and a CUDA GPU implementation. This document explains why both
exist, how each maps the problem onto its hardware, and which one to reach for.
It describes the infrastructure as built, not CUDA in general.

## Why two backends

The two backends are not redundant. Each earns its place.

The CPU path is the reference. Its payoff and path code is shared with the GPU
(see below), so when the two agree it confirms the GPU plumbing, and when a
product has no closed form the CPU result is the thing the GPU is checked
against. It is also the fallback when no GPU is present, and for small jobs it
has lower latency because there is no kernel launch or device transfer.

The GPU path is the throughput engine. Once the work is large enough to hide
launch and transfer overhead, it prices and risks far faster than the CPU, and
the fused European risk kernel widens that gap further.

## One simulation, two execution models

A Monte Carlo price is an average over independent sample paths. Both backends
compute the same estimator. They differ only in how the samples are spread
across hardware.

The CPU divides the observations into fixed chunks of 2048. Worker threads
(`std::jthread`) claim chunk indices through a relaxed atomic counter, each
chunk is processed by one thread into its own statistics record, and the
records merge in index order at the end. A handful of cores each do a large
slice of the work.

The GPU launches thousands of threads. Threads are grouped into warps of 32
that execute in lockstep (SIMT: one instruction, many threads). Warps are
grouped into blocks that share fast on-chip memory, and blocks are distributed
across the streaming multiprocessors (SMs) of the device. Each thread does a
small slice of the work, and the hardware hides memory and arithmetic latency
by keeping many warps resident and switching between them.

The headline consequence: the CPU wins on per-job latency and on small jobs,
the GPU wins on throughput once the job is large enough to fill it.

## The shared sample core

The per-path math lives in one place, `detail::path_sample.hpp`, marked
`__host__ __device__` so the exact same source compiles for both backends. The
CPU calls it from its worker loop; the GPU calls it from the kernel. The Greeks
layer does the same through `risk_sample.hpp`.

This is deliberate. It means a CPU/GPU agreement test is checking that the two
execution models and reductions produce the same answer, not that two separate
reimplementations of the payoff happen to match. It also means a payoff bug
shows up identically on both sides, which is why CPU/GPU agreement alone cannot
prove payoff correctness. That job is left to the analytic oracles and the
known-path tests.

## Random numbers for parallel work

Ordinary sequential generators like Mersenne Twister are a poor fit for
parallel Monte Carlo, because a single stream has to be advanced in order and
splitting it across threads without overlap is awkward.

Both backends use counter-based Philox instead. A Philox draw is a stateless
function of a counter and a key, so any thread can jump directly to its own
slice of the sequence with no shared state and no coordination. On the GPU each
thread takes a cuRAND Philox subsequence indexed by its global thread id. On the
CPU each observation gets a disjoint Philox counter range through Random123,
then Box-Muller turns the uniform output into normals.

Because the stream assignment is explicit, a fixed seed gives reproducible
results. Note what that does and does not buy you. It buys repeatability under a
fixed execution configuration. It does not make a result accurate, and it is not
a proof that the streams are statistically independent. The CPU and GPU draw
different numbers and transform them differently, so they agree statistically,
not bit for bit.

## Grid-stride loops decouple threads from paths

A thread does not own exactly one path. Each GPU thread runs a grid-stride loop:
it handles path `i`, then `i + total_threads`, and so on until the paths run
out. The same pattern appears on the CPU as the chunk loop.

This separates how many threads you launch from how many paths you simulate.
The launch is sized to fill the hardware, using
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` times the SM count, and each
thread then strides over as many paths as the job requires. You never launch one
thread per path and oversubscribe the device.

## Reductions: combining per-thread results

Each thread accumulates running statistics for its own paths using Welford
moments (`detail::moments.hpp`), which track count, mean, and sum of squared
deviations, and merge pairwise. Welford is used rather than summing raw payoffs
and payoffs-squared because the raw-moment formula subtracts two large nearly
equal numbers and loses precision. Welford avoids that cancellation.

Combining the per-thread results into one block result is the reduction, and the
GPU offers two, selectable at runtime:

The warp-shuffle reduction uses `__shfl_down_sync` to sum the 32 lanes of a warp
directly through registers, with no shared memory and no barrier. Each warp
leader then writes its partial to a small shared buffer, and the first warp
reduces those. The shared-memory reduction instead stores one record per thread
in shared memory and merges pairs in a tree, synchronizing between stages.

Measured on this workload the two are close, and shared memory is often as fast
as warp. The reason is that this kernel is bound by the per-path cost (the
Philox draw, the `exp`, the payoff), not by the reduction. The warp version is
the right primitive to know, but on a simulation-bound kernel it does not move
total time much. That is a finding worth stating plainly, not a disappointment.

The final cross-block combine happens on the host, in fixed array order. This is
what makes a run bitwise reproducible for a given seed and launch geometry. An
`atomicAdd` into one global accumulator would reintroduce nondeterministic
floating-point ordering, so identical inputs could differ in the low bits from
run to run. Copying a few hundred block partials back and summing them in order
costs almost nothing and buys exact reproducibility.

## The workspace: owning device resources

Device allocations and CUDA events are expensive to create and destroy on every
call. The `GpuWorkspace` and `RiskWorkspace` types own those resources (the
device and host partial buffers, the timing events, the device identity) and
reuse them across calls, growing capacity when a larger job needs it.

The pattern is deliberately simple and has limits worth knowing. Calls are
synchronous and use the default stream. A workspace is not safe for concurrent
calls, so concurrent clients need separate workspaces, each used on the device
it was constructed on (the destructor checks this). Persistent RNG state, custom
streams, pinned transfers, and CUDA graphs are not implemented. These are
deliberate omissions, not oversights, and the benchmark's `gpu-fresh` versus
`gpu-reused` rows show what the reuse is worth.

## Timing: what the numbers mean

Kernel time is measured with CUDA events bracketing the launch. It covers RNG
initialization, path evolution, payoff, and the on-device reduction. It does not
include host setup, the device-to-host copy, or the host merge.

Total time includes those. The gap between kernel and total is launch overhead,
transfers, and merging, and for small jobs that overhead can dominate, so a
faster kernel barely changes total time. CPU total time includes allocation, the
draws, the simulation, worker startup and join, and the final merge. Compare
like with like, and never report a serial CPU time as if it were the multicore
number.

## Precision: FP32 versus FP64

The path math can run in single or double precision; the accumulators and the
reduction stay double either way. On this hardware (an RTX 4090 Laptop GPU)
single precision roughly triples path throughput, because consumer GPUs
rate-limit FP64 to a small fraction of their FP32 rate. On a datacenter GPU with
full-rate FP64 the gap is much smaller.

Single precision is not free. It adds noise to the estimate, which shows up as a
slightly larger spread in the validation z-score. For the vanilla contracts here
that spread stays inside the gate, so the speed is worth it, but a contract with
heavy cancellation could change that calculus. Precision is a knob to measure,
not a default to assume.

## When to use which

Reach for the CPU when the job is small, when you want the lowest latency for a
single price, when no GPU is available, or when you need the reference answer to
validate the GPU against.

Reach for the GPU when the job is large enough to amortize launch and transfer,
when you need many prices or Greeks at once, and above all for the batched
European risk path, where sharing one set of terminal values across every bump
turns the finite-difference Greeks into a 15 to 20x win over the reference and a
larger one over the multicore CPU.

The rule of thumb: the CPU owns latency and correctness, the GPU owns
throughput. The project keeps both so each can do the job it is best at.

## See also

- [Architecture](architecture.md) for targets, files, and the workspace API.
- [Tutorial](tutorial.md) for the CUDA concepts at more length.
- [Financial mathematics](financial_math.md) for the estimators and RNG details.
- [Validation](validation.md) for the test and sanitizer harness.
