# Bermudan primal-dual bounds: Phase 8

This module complements frozen-policy valuation with a martingale dual upper
estimate on exactly the same Bermudan exercise dates. It supports the existing
vanilla GBM calls and puts, with CPU and CUDA execution. It does not supply an
upper bound for continuously exercisable American options or a new asset model.

## Build and run

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Dual
./build.sh bounds 8192 64 4 3 both > bounds.csv 2> bounds-notes.txt
./build.sh sanitize dual
```

CPU-only:

```bash
./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu bounds 8192 64 4 3 cpu > bounds-cpu.csv 2> bounds-cpu-notes.txt
```

Arguments are outer observations, even inner evaluations per nonterminal interval,
CPU workers, replicas, backend and optional seed base. Defaults are 8192, 64, 4,
3 and seed base 100000; backend defaults to both for CUDA and cpu otherwise.
Use cpu, gpu or both. Zero workers selects hardware concurrency.

The demo fits one quadratic policy on 32768 training paths. The contract is an
ATM put with S=K=100, r=0.05, sigma=0.2 and T=1. It uses eight exercise intervals,
including time zero, on a 64-step denominator. The same policy serves every row.
Aligned 1024/2048-step tree references are printed; neither is an exact oracle.

## Why the construction bounds the value

Let Y_j be the discounted payoff on allowed exercise date j. Let tau be the
stopping time selected by a fixed admissible policy. For an integrable martingale
M with M_0=0, optional stopping and weak duality give

$$
E[Y_\tau-M_\tau]=E[Y_\tau]\le V^*\le
E[\max_{j\in\mathcal T}(Y_j-M_j)].
$$

The code reports the raw policy payoff Y_tau, the controlled lower observation
Z=Y_tau-M_tau, the upper observation U=max_j(Y_j-M_j), and the paired gap U-Z.
Z is one of the candidates in U, so sample ordering follows the construction.
The code does not clamp endpoints or gaps to manufacture an ordering.
A raw policy estimate can exceed a finite upper estimate through sampling noise.

The gap's SE comes from individual paired differences. Summing endpoint SEs or
assuming independent endpoints would discard covariance. The raw policy payoff
is retained so the martingale control's variance reduction can be inspected.

## The martingale and fresh conditional sampling

At each nonterminal date j define a deterministic surrogate f_j from the frozen
policy. Its value is the maximum of intrinsic value, a European continuation
baseline and the fitted continuation where the state is in the money. A disabled
fit uses the baseline. The result is capped by a financial integrability bound:
S for calls, or K*max(1,exp(-r*remaining)) for puts. It is a value surrogate,
not itself a certified upper bound or a newly fitted policy.

For a transition from the preceding outer state, estimate
mu_j=E[f_j(S_j) | previous state] with fresh conditional draws. The increment is

$$
\Delta M_j=e^{-rt_j}\left(f_j(S_j)-\widehat\mu_j\right).
$$

Each inner estimate uses antithetic pairs. Its conditional mean equals that of
the outer target. Reveal the current outer state and current inner draws together;
relative to the enlarged filtration, the increment has zero conditional mean.
Past inner draws do not reveal future outer shocks. This is a sampled martingale
construction, not merely substituting a fitted regression for an expectation.

At maturity f is the vanilla payoff. Its conditional expectation is evaluated
analytically with the Black-Scholes transition formula instead of inner simulation.
A zero-length transition adds no martingale increment. Zero-volatility transitions
are deterministic and use no random draws. Maturity must remain positive, as in
the existing Bermudan policy API.

For a maturity-only schedule, controlled lower and upper reduce to the analytical
European price, up to floating-point error. This is an important regression test.

The martingale argument is under the model and idealized independent random
sampling. Floating-point implementation and RNG mappings still require checks.
This is a Rogers-type dual with policy-inspired one-step value surrogates; it is
not a literal implementation of Andersen-Broadie's full policy-rollout algorithm.

## What finite inner samples do

Independent unbiased conditional estimates preserve the martingale in the enlarged
filtration. Finite inner noise generally loosens the upper expectation through
the convex maximum. More inner samples reduce that source of looseness, but a
measured finite-run gap need not decrease monotonically. A fixed surrogate can
also leave a positive gap even with very accurate conditional estimates.

The expected gap bounds policy suboptimality from above, but includes dual slack
and finite-inner noise. It is not a pure estimate of policy error. Training-size,
basis and exercise-schedule studies remain separate from inner-budget studies.

## Streams, observations and uncertainty

Training, outer and inner seeds must differ. CPU uses Random123 Philox and CUDA
uses cuRAND Philox, so compare backends statistically. Streams are assigned by
outer observation ID. Inner streams use observation_id*date_count+date_index,
with a distinct inner key. Changing inner budget retains per-date draw prefixes
and the full raw outer policy paths. The implementation checks index range.
These assignments avoid intentional overlap; they do not prove RNG independence.

Outer paths are unpaired in this first version. Inner paths use antithetic pairs.
The number of independent SE observations is outer_paths, not the product of
outer and inner counts. Each observation carries its own nested samples.

The API returns a CLT-based confidence envelope:

$$
[\widehat L-1.959964\,SE_L,\quad \widehat U+1.959964\,SE_U].
$$

The two one-sided 97.5% endpoints provide an approximate joint 95% envelope by
Bonferroni. It conditions on the frozen trained policy and uses a large-sample
normal approximation. It is not an exact finite-sample confidence guarantee or
a deterministic price sandwich. Separate policy-training replicas are needed
to study training variability. No statistical acceptance claim is made by simply
observing the tree inside one interval.

terminal_martingale and its SE diagnose mean centering. An unconditional mean
near zero alone cannot prove the conditional martingale property; the construction
and conditional-state tests matter too.

## API, resources and timing

```cpp
#include "qmc/dual.hpp"

// fit is a successful train_bermudan result.
qmc::DualConfig cfg;
cfg.outer_paths=8192;
cfg.inner_paths=64;
cfg.outer_seed=43;
cfg.inner_seed=44; // Both must also differ from fit.policy.training_seed.
cfg.workers=4;
auto cpu=qmc::bermudan_bounds_cpu(fit.policy,cfg);

// CUDA build only; keep its construction device current.
qmc::DualWorkspace workspace;
auto gpu=workspace.price(fit.policy,cfg);
```

CPU uses fixed chunks of 64 and deterministic index-ordered merges. Worker count
changes scheduling, not values. CUDA uses 128 threads per block, per-observation
streams and ordered host merging of block statistics. Geometry may alter low-bit
reduction rounding. A workspace retains buffers/events and is synchronous on
the default stream, with one caller and one construction device at a time.

Budgets are outer_paths 2..2^24, even inner_paths 2..65536, workers 0..1024,
and blocks 0..2^20. Zero blocks requests occupancy sizing; actual blocks are
capped for small jobs. Large combinations can still require substantial work.
Numerical failures fail the estimate; bad observations are never dropped.

kernel_ms includes Philox initialization, nested samples, surrogate/payoff work
and reductions. total_ms uses steady_clock and includes host work inside the
call. GPU workspace construction and the demo's full-size warmup are outside
reported calls. Training and references are also outside valuation times.
The demo is a numerical experiment, not a comprehensive speed benchmark.

## CSV and studies

Rows contain raw and controlled estimates/SEs, upper and gap/SEs, confidence
endpoints, terminal martingale diagnostics, matched tree references, budgets,
seeds, geometry and clock/timing metadata. CPU serial and parallel rows with
the same seeds are duplicate numerical observations, not independent replicas.
All replicas share one trained policy; their outer/inner seed pairs differ.

Keep the same outer budget and repeat inner-budget studies:

```bash
./build.sh bounds 8192 8 4 3 both > bounds-inner-8.csv 2> bounds-inner-8-notes.txt
./build.sh bounds 8192 32 4 3 both > bounds-inner-32.csv 2> bounds-inner-32-notes.txt
./build.sh bounds 8192 128 4 3 both > bounds-inner-128.csv 2> bounds-inner-128-notes.txt
```

The raw policy rows repeat across those configurations. Controlled lower values
may vary because their martingale controls contain inner noise. Confirm conclusions
with a disjoint seed base, for example 90000000. Do not select a favorable seed
or replace the tree reference with whichever simulated endpoint looks best.

## One chart, with the right reference

The primary target is the aligned Bermudan tree, not the continuously exercisable
American PDE. For this ATM case the references are about 6.0198 and 6.0896,
respectively. A valid and tight Bermudan upper can be below the American PDE.
Finite endpoint means can also fall on the wrong side of a reference through
sampling error; assess endpoint uncertainty rather than forcing point estimates
to bracket it. Tree and PDE discretization are numerical errors, not MC SEs.

Optional plotting uses matplotlib, separate from the pricing build:

```bash
python3 scripts/plot_dual.py bounds.csv --backend gpu-reused \
  --pde pde-800.csv --pde-coarse pde-400.csv
```

Pass several bounds CSVs to compare inner budgets. The chart shows endpoint
means with +/-1.96 SE bars and a separate paired-gap panel. It checks market and
exercise-schedule consistency. The American PDE is labeled as a different target;
reference shading shows refinement differences, not certified error bounds.
Default charts live in ignored dual-study-plot/. Tiny budgets are supported for
execution checks, but do not justify reliable CLT confidence statements.

## Validation status

Tests cover analytical maturity-only bounds, exact raw policy replay, conditional
centering at several states, deterministic poor policies with positive gaps,
aligned-tree comparisons, negative-rate calls, schedules without time zero,
worker-count repeatability, covariance-aware gaps and rejected budgets/seeds.
GPU tests cover statistical agreement, fixed-seed repeats, geometry, partial
blocks and grow/shrink reuse. The Python CLI check independently parses output,
checks metadata and recomputes endpoint relationships.

Local CPU and compile/link results do not replace target GPU execution. Run the
full suite and ./build.sh sanitize dual on CUDA 12.6. That validation is pending.
The American PDE remains a separate numerical reference, not the target of this
discrete-schedule upper bound. See [Next steps](13-next_steps.md) for integration.

## References

- [Andersen and Broadie, primal-dual simulation](https://www.columbia.edu/~mnb2/broadie/Assets/primal_dual_ms_2004.pdf)
- [Rogers, Monte Carlo valuation of American options](https://doi.org/10.1111/1467-9965.02010)

