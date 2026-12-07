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
Optimized Europeans construct bumped scenarios directly from the same normal
shock. Neither approach stores a path matrix.

## Kernel flow

1. Validate and prepare contracts and analytical control expectations.
2. Upload batch inputs into reusable buffers.
3. Initialize per-thread Philox state and simulate observations.
4. Accumulate Welford statistics locally.
5. Merge through shared memory or warp shuffles into block partials.
6. Transfer partials and merge on the host.

A risk batch uses grid.y for contracts and an optional portfolio row.
For compatible Europeans, metric-specialized kernels prepare each observation's
terminal and bumped values once for the portfolio. The strike/quantity loop then
uses those values without repeating simulation. This removes expensive RNG replay
from the hot portfolio loop.

Marginal rows still perform their own simulation. Mixed models and products use
the retained generic path. A future terminal-state/tangent buffer could share work
across marginal rows too, at the cost of additional global-memory traffic.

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

The European/path/risk valuation engines do not store a full path matrix.
Phase 5 CPU training does store exercise-date states; forward policy valuation
does not.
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

See [Greeks](07-greeks.md) for formulas and
[Quick start](01-quick_start.md) for commands.

## Why early exercise needs a training stage

A European payoff depends on a realized path. An early-exercise decision also
needs an estimate of the value of waiting, conditional on today's state.
Longstaff-Schwartz learns that continuation function by working backward across
training paths. The current implementation uses in-the-money observations and
a scaled polynomial fit with Householder QR, avoiding normal equations.

Once fitted, the policy can be evaluated on independent paths in a forward pass.
That pass fits the GPU well: one thread evolves a path or antithetic pair,
compares immediate payoff with estimated continuation at each exercise date,
and emits exactly one discounted observation. Different paths can stop at
different dates, causing branch divergence. Correct stopping semantics come
before tuning that divergence.

Training has cross-path regressions and backward dependencies. This phase keeps
it on the CPU. GPU valuation includes both path generation and policy decisions.
Any later GPU training implementation must preserve regression quality, exercise
dates, and independent valuation before its speed is meaningful.

The new CUDA policy engine uses observation-indexed cuRAND subsequences. Changing
grid size therefore changes work assignment without changing its random samples.
Earlier CUDA engines retain their existing per-thread mapping. CPU and CUDA
normal transforms still differ, so their prices need statistical comparison.

Exact GBM transitions let vanilla training jump directly between exercise dates.
This saves memory and simulation work without changing the specified exercise
contract. A future path-dependent early-exercise product would need additional
state and a new continuation basis.

See [Early exercise](08-early_exercise.md) for the stopping equations, tree reference,
policy uncertainty and American exercise-grid limits.
