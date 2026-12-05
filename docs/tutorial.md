# CUDA and Monte Carlo tutorial

## Work units

A plain observation is one discounted payoff.
An antithetic observation is the average of two payoffs with opposite shocks.

In Phase 4, an observation can be a finite-difference stencil, tangent,
likelihood-ratio contribution, or weighted portfolio sum.

Reduce these observations rather than independently estimated components.

GPU threads process observations in grid-stride loops.
Paths are independent work units; time steps within a path remain sequential.

Finite differences replay the same RNG state for bumped parameters
instead of storing a path matrix.

## Kernel flow

1. Validate and prepare contracts and analytical control expectations.
2. Upload batch inputs into reusable buffers.
3. Initialize per-thread Philox state and simulate observations.
4. Accumulate Welford statistics locally.
5. Merge through shared memory or warp shuffles into block partials.
6. Transfer partials and merge on the host.

A risk batch uses grid.y for contracts and an optional portfolio row.

It reduces launch overhead but still evolves each contract's paths
separately. Common streams align scenarios; they do not eliminate
duplicate computation.

A future terminal-state/tangent buffer could trade memory traffic for
less repeated European simulation. Measure before choosing that tradeoff.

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
The risk kernel supports up to 256 because RNG replay and derivatives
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
choosing bumps. A smaller SE does not establish that bias is small.

Controls can reduce variance more than a low-level kernel optimization.

Compare time at similar useful accuracy.
`total_ms * se^2` is a local proxy when variance scales as 1/N.
It excludes bias and model error.

Use serial and multicore baselines, matched products/schedules/estimators,
and both kernel and full-call timings.

Compare `gpu-batch-marginals` with `gpu-individual` for equal marginal
workloads. The portfolio row adds work and provides covariance-aware
uncertainty.

Use Nsight for diagnosis and ordinary runs for timing.

A roofline needs measured operation and traffic counts plus appropriate
device limits, not elapsed time alone.

Record build flags, GPU, driver, toolkit, and configuration with results.

See [Greeks](greeks.md) for formulas and
[Quick start](quick_start.md) for commands.
