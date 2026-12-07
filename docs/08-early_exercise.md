# Trees, Bermudan policies, and American exercise

## Scope and conventions

This phase supports vanilla calls and puts under constant-parameter, risk-neutral
GBM without dividends. The policy API is separate from the Phase 3 path contract
and Phase 4 risk API. Early-exercise Asians, barriers, lookbacks, dividends,
Bermudan Greeks, dual bounds and GPU policy training are not implemented.

`BermudanContract::steps` defines the denominator of a uniform time grid:

$$
t_j=Tj/n.
$$

`exercise_steps` lists strictly increasing indices smaller than n. Maturity is
always available and must not be listed. Include zero if immediate exercise is
allowed. An empty list gives European exercise. The default allows exercise at
0.1, 0.2, ..., 0.9 and 1.0 years for a one-year put, excluding time zero.

The tree and policy APIs require positive finite spot and strike, finite rate,
and nonnegative finite volatility. The tree permits zero maturity and returns
intrinsic value after validation. The policy API requires positive maturity.
Zero volatility is supported by both. Existing pricing APIs retain their own
input restrictions.

There are no intermediate cash flows. A path's selected intrinsic payoff is paid
at exercise and discounted from that date to time zero.

## Independent CRR reference

For a tree step of length dt, the Cox-Ross-Rubinstein construction uses

$$
u=\exp(\sigma\sqrt{dt}),\qquad d=1/u,
$$

$$
p=\frac{\exp(rdt)-d}{u-d}.
$$

The implementation evaluates an equivalent expression using `expm1` to reduce
cancellation. Probabilities outside [0,1] are rejected instead of clamped;
refining the tree can resolve that failure for otherwise reasonable parameters.
Extreme inputs can still cause a numerical failure.

At a non-exercise node, value is discounted risk-neutral continuation. At an
exercise node it is the maximum of continuation and intrinsic payoff:

$$
V_{i,j}=\max\left(g(S_{i,j}),
 e^{-r dt}\left[(1-p)V_{i+1,j}+pV_{i+1,j+1}\right]\right).
$$

For a European tree, only maturity is exercisable. For an American tree, every
date including time zero is exercisable. A Bermudan tree uses its listed indices
plus maturity. With zero volatility, the implementation directly compares
available discounted payoffs along the deterministic GBM path.

The tree uses linear memory and quadratic work. It has discretization error and
no Monte Carlo SE. Refine its grid before treating its price as a reference.
CRR prices need not converge monotonically as the tree itself changes.

For a fixed tree grid and nested exercise schedules,

$$
V_{European}\le V_{Bermudan}\le V_{American}.
$$

To refine a Bermudan reference without changing the contract, multiply both tree
step count and every exercise index by the same integer. To study American
exercise-grid error, add exercise dates separately from tree refinement.

## Longstaff-Schwartz training

The exercise payoff is g(S)=max(S-K,0) for a call and max(K-S,0) for a put.
Continuation at an exercise date is the expected discounted cash flow obtained
by following the later stopping rules, conditional on today's state.

Training proceeds as follows:

1. Generate unpaired training paths with Random123 Philox.
2. Store spots at the specified exercise dates and maturity.
3. Initialize each path's future cash flow to terminal intrinsic value.
4. Work backward, discounting each selected future cash flow to the current date.
5. On in-the-money paths, regress those cash flows against a polynomial of S/K.
6. Replace future cash flow with immediate payoff where the fitted rule exercises.
7. Save each date's fitted rule for independent forward valuation.

Exact GBM transitions can jump between exercise dates. For vanilla exercise,
skipping non-exercise grid points changes neither the contract nor the transition
law. Training storage is approximately

$$
8 N_{train}(m+1)\text{ bytes}
$$

for m listed pre-maturity dates. Cash-flow, regression and temporary arrays add
memory beyond that matrix. `max_matrix_bytes` limits the stored spot matrix and
is checked for size overflow before allocation. It is not a process-memory cap.
Allocation and thread-creation failures can throw standard exceptions.

Training is serial in this phase. CUDA accelerates the subsequent forward
valuation, including its path generation and stopping decisions.

## Scaling and regression quality

On each date's in-the-money training subset, form

$$
x=\frac{S/K-\mu}{s},\qquad
\widehat C(x)=\sum_{k=0}^{p}b_kx^k.
$$

The API supports p from zero through three, with default two. Centering and
scaling improve conditioning. Householder QR solves the small least-squares
problem without forming normal equations. The current implementation does not
use column pivoting; a numerically deficient polynomial fit is retried at lower
degree. A nearly constant state uses a constant fit. The result records how many
dates reduced the requested degree.

If no training path is in the money, the rule is disabled, so valuation continues
through that date. A positive evaluation payoff alone does not enable a rule
that was never fitted. Poor training coverage can therefore lose exercise value.

At valuation, exercise occurs only when intrinsic value is positive and strictly
exceeds max(fitted continuation,0). A tie continues. A non-finite simulation or
continuation fails the request instead of silently choosing a stopping decision.

These choices provide a usable policy, not a guarantee that the continuation fit
is accurate. More polynomial terms do not automatically improve policy value.
Study training size, degree, independent training seeds and reference prices.

## Independent forward valuation

Freeze the policy before drawing valuation paths. Each path follows the first
exercise decision selected by that policy, or reaches maturity. The observation
is

$$
X_i=\exp(-r\tau_i)g(S_{\tau_i}).
$$

The API rejects a valuation seed equal to the policy's training seed. Different
seeds provide separate streams under the generator design, but the check cannot
verify the provenance of a manually edited policy or prevent intentional data
reuse elsewhere.

`training_value` is an in-sample diagnostic. It must not be substituted for the
independent price. Regressing and valuing on the same paths creates look-ahead
concerns that the separate valuation stage avoids.

For a fixed admissible policy, the expected discounted payoff is no greater than
the optimal Bermudan value. A finite MC estimate can exceed that value through
sampling noise. A discretized tree is also not an exact upper bound. The policy
estimate is not a certified interval for the optimal option value.

## Optional future primal-dual bounds

For a fixed admissible policy pi, let L(pi) be its expected discounted payoff.
For the same exercise dates, L(pi) <= V*, the optimal Bermudan value. The finite
MC price estimates L(pi); its realized value is not a guaranteed lower bound.

For an integrable martingale M with M0=0 in the pricing filtration, a dual
quantity is

$$
U(M)=E\left[\max_{t\in\mathcal T}
\{e^{-rt}g(S_t)-M_t\}\right],
\qquad L(pi)\le V^*\le U(M).
$$

Rogers' martingale duality and Andersen-Broadie's primal-dual simulation provide
established approaches to these bounds. A future implementation could reuse the
fitted policy, but fitted continuation values alone do not establish the required
martingale property. Conditional-expectation estimation needs a validated
construction, potentially with nested simulation and additional computational cost.

The expectations form a sandwich; finite MC endpoints need statistical uncertainty
before claiming a confidence bracket. A discrete-date dual addresses that Bermudan
contract, not the entire gap to continuous American exercise. The tree is a useful
numerical reference, not a certified dual upper bound.

Dual bounds are not implemented here. A later implementation should validate its
martingale construction, outer/inner sampling, endpoint uncertainty and gap
against known cases before exposing a bound-reporting API. Phase 6 retains the
convergence studies; Phase 7 retains the independent obstacle-PDE reference.

## Antithetics and standard errors

Valuation optionally uses two paths with shocks Z and -Z. The legs can exercise
at different dates. Their average discounted cash flow is one observation.
The supplied path count counts legs, so paired valuation requires an even count
of at least four and produces N/2 observations.

Welford statistics estimate the variance of those pair averages. CPU workers
process fixed chunks with an index-ordered merge. Changing worker count does not
change the CPU result for the same build and inputs.

The approximate interval price plus/minus 1.96 SE describes sampling uncertainty
conditional on one frozen policy. It excludes:

- Variability from fitting another policy on another training sample.
- Approximation error from the chosen basis and training coverage.
- The difference between a Bermudan and an American exercise schedule.
- Tree discretization and model error.

To study training variability, refit across independent training seeds and value
each policy on independent evaluation streams. To reduce conditional valuation
SE, increase valuation paths. These answer different questions.

## CUDA execution

`BermudanWorkspace` uploads a compact policy into reusable device storage. Threads
simulate and stop paths, accumulate local moments, and produce warp/block
partials. The host merges partials in index order. No full valuation path matrix
is stored. The workspace is synchronous, uses the default stream, and must be
used by one caller on its construction device.

This kernel initializes cuRAND Philox using the observation index. Launch
geometry therefore preserves the sampled shocks, although reduction rounding can
change low-order bits. Earlier project CUDA engines retain their existing
thread-indexed mapping. CPU Random123 and CUDA cuRAND streams differ, so CPU/GPU
comparisons use their sampling uncertainty rather than bit equality.

Per-observation RNG initialization and differing stopping dates have performance
costs. Measure total time and kernel time separately. The demo includes one call
per backend and is not a warmed, repeated performance benchmark. Training time
is reported separately and is not included in valuation timing.

## API example

```cpp
#include "qmc/bermudan.hpp"
#include "qmc/tree.hpp"

qmc::BermudanContract contract;
contract.steps = 12;
contract.exercise_steps = {3, 6, 9};

qmc::BermudanTrainingConfig training;
training.n_paths = 65536;
training.seed = 123;
training.degree = 2;

auto fitted = qmc::train_bermudan(contract, training);
if (!fitted.ok) {
    // Handle fitted.error before using the policy.
    return;
}

qmc::BermudanValuationConfig valuation;
valuation.n_paths = 262144;
valuation.seed = 456;
valuation.workers = 4;

auto cpu = qmc::price_bermudan_cpu(fitted.policy, valuation);
// Check cpu.ok before using cpu.price and cpu.std_error.

// In CUDA builds only:
qmc::BermudanWorkspace gpu;
auto device = gpu.price(fitted.policy, valuation);
// Check device.ok before using the result.

qmc::TreeConfig tree;
tree.steps = 1200;
tree.exercise = qmc::ExerciseStyle::Bermudan;
tree.exercise_steps = {300, 600, 900};
auto reference = qmc::price_binomial(contract.option, tree);
// Check reference.ok and refine the aligned grid to assess tree error.
```

## Next numerical work

Nested Bermudan dates approach American exercise in the model under appropriate
regularity conditions. Retrained finite-sample policies need not improve
monotonically when dates are added. Separate exercise-grid, training and valuation
studies before claiming American accuracy.

Phase 6 [convergence studies](09-convergence.md) now automate repeated-seed,
training-size, basis-degree, exercise-date and aligned-tree experiments. Use their
conditional and across-run uncertainty diagnostics before selecting defaults.
Phase 7 adds the independent American obstacle-PDE reference. Richer policy
features, dual bounds and GPU training remain future work; they must retain
independent policy valuation.

## References

- [Longstaff and Schwartz (2001), Valuing American Options by Simulation](https://doi.org/10.1093/rfs/14.1.113)
- [Author paper copy](https://people.math.ethz.ch/~hjfurrer/teaching/LongstaffSchwartzAmericanOptionsLeastSquareMonteCarlo.pdf)
- [Andersen and Broadie (2004), Primal-Dual Simulation](https://www.columbia.edu/~mnb2/broadie/Assets/primal_dual_ms_2004.pdf)
- [Rogers (2002), Monte Carlo Valuation of American Options](https://doi.org/10.1111/1467-9965.02010)
- [Cox, Ross and Rubinstein (1979), Option Pricing: A Simplified Approach](https://doi.org/10.1016/0304-405X(79)90015-1)

## American PDE reference

Phase 7 adds a separate American obstacle solver and CPU PSOR cross-check.
It prices continuous exercise in the limiting PDE problem, with finite space,
time, domain and splitting errors. The fitted Bermudan policy still acts on its
specified dates. A PDE/policy difference therefore combines exercise-schedule,
policy and numerical effects. See [PDE pricing](10-pde.md).
The martingale dual upper bound remains a separate future extension.
