# CUDA and Monte Carlo tutorial

## Work units

A plain observation is one discounted payoff.

An antithetic observation is the average of two payoffs with opposite shocks.

In Phase 4, an observation can be a finite-difference stencil, tangent,
likelihood-ratio contribution, or weighted portfolio sum.

Reduce these observations rather than independently estimated components.

GPU threads process observations in grid-stride loops.
Paths are independent work units; time steps within a path remain sequential.

Generic finite differences replay the same RNG state for bumped parameters.

Optimized Europeans construct bumped scenarios directly from the same
normal shock.

Neither approach stores a path matrix.

## Kernel flow

1. Validate and prepare contracts and analytical control expectations.
2. Upload batch inputs into reusable buffers.
3. Initialize per-thread Philox state and simulate observations.
4. Accumulate Welford statistics locally.
5. Merge through shared memory or warp shuffles into block partials.
6. Transfer partials and merge on the host.

A risk batch uses grid.y for contracts and an optional portfolio row.

For compatible Europeans, metric-specialized kernels prepare each
observation's terminal and bumped values once for the portfolio.

The strike/quantity loop then uses those values without repeating
simulation. This removes expensive RNG replay from the portfolio loop.

Marginal rows still perform their own simulation.
Mixed models and products use the generic path.

A future terminal-state/tangent buffer could share work across marginal
rows too, at the cost of additional global-memory traffic.

## Resource use

Thread-local state ideally stays in registers.
High pressure causes local-memory spills.

Shared reductions store one result per thread.
Warp reductions first use shuffles and store one result per warp before
the final merge.

Neither automatically wins an entire pricing workload.

Occupancy is a resource measure, not a speed target.

More resident warps can hide latency, while tight register budgets
can add spills.

Price kernels support up to 1024 threads.
Risk kernels support up to 256 because RNG replay and derivatives
increase state.

Launch bounds constrain compilation; they do not force every launch
to use the maximum size.

There is no large global path matrix in the current engine.

Coalescing becomes more significant if exercise-date states or shared
terminal buffers are introduced.

## CPU baseline

Workers own fixed chunks and local statistics.
One atomic counter distributes chunks.

Observation-indexed Philox and an index-ordered merge preserve results
across worker counts.

Thread creation and joining are timed.
Small jobs can lose to overhead.

A persistent pool is an optimization to investigate later.

## Accuracy and performance

Common random numbers reduce noise in bumped differences.
They do not remove finite-difference bias.

Gamma and discontinuous barrier payoffs need particular care when
choosing bumps.

A smaller SE does not establish that bias is small.

Controls can reduce variance more than a low-level kernel optimization.

Compare time at similar useful accuracy.

`total_ms * se^2` is a local proxy when variance scales as 1/N.
It excludes bias and model error.

Use serial and multicore baselines, matched products/schedules/estimators,
and both kernel and full-call timings.

Compare `gpu-reference` with `gpu-batch` for the same aggregate workload.

Compare `gpu-batch-marginals` with `gpu-individual` for equal marginal
workloads.

The portfolio row adds work and provides covariance-aware uncertainty.

Use Nsight for diagnosis and ordinary runs for timing.

A roofline needs measured operation and traffic counts plus appropriate
device limits, not elapsed time alone.

Record build flags, GPU, driver, toolkit, and configuration with results.

See [Greeks](greeks.md) for formulas and
[Quick start](quick_start.md) for commands.
