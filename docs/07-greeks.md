# Greeks and portfolio risk

## Units and supported estimators

Delta is dV/dS, gamma is d2V/dS2, and vega is dV/dsigma.

Vega is per unit absolute volatility.
Multiply it by 0.01 for a one-percentage-point volatility move.

Spot and volatility bumps are absolute changes, not relative percentages.

| Metric | Products |
| --- | --- |
| Price | All Phase 3 `Contract` products |
| FD delta, gamma, vega | All Phase 3 `Contract` products |
| Pathwise delta, vega | European, arithmetic Asian, geometric Asian |
| LR delta | European only |

Pathwise barrier/lookback requests and non-European LR delta are rejected.

Arithmetic-Asian controls support finite differences and pathwise Greeks.
Beta is fixed; its parameter derivative is zero.

## Analytical references

Under Black-Scholes without dividends,

$$
d_1=
\frac{\log(S/K)+(r+\sigma^2/2)T}{\sigma\sqrt T}.
$$

Call delta is Phi(d1), put delta is Phi(d1)-1.

Both have

$$
\Gamma=\frac{\phi(d_1)}{S\sigma\sqrt T},
\qquad
Vega=S\phi(d_1)\sqrt T.
$$

The geometric Asian reference differentiates the lognormal formula in
[Financial mathematics](03-financial_math.md).

## Common-random-number finite differences

For each observation, use identical shocks for base and bumped payoffs:

$$
D_h=\frac{X(S+h)-X(S-h)}{2h},
$$

$$
G_h=\frac{X(S+h)-2X(S)+X(S-h)}{h^2},
$$

$$
V_b=\frac{X(\sigma+b)-X(\sigma-b)}{2b}.
$$

Average these observations and calculate their sample variance.
This includes covariance between bumped payoffs.

Antithetic mode forms the same stencils from pair averages.
Do not calculate uncertainty by treating bumped prices as independent.

Central differences have O(h^2) truncation error when the expected
price is sufficiently smooth.

Their standard errors describe uncertainty in the stencil expectation,
not the exact derivative.

Small bumps increase cancellation and may increase variance, especially
for gamma and discontinuous payoffs. Sweep bumps and sample sizes.

Barrier differences target the specified discrete or continuous contract.
A bump can change an initial breach or monitoring decision.

For a controlled Asian, every bumped scenario uses its own analytical
geometric expectation. Freezing it would differentiate a different
estimator.

## Pathwise derivatives

For a European terminal spot,

$$
\partial_S S_T=S_T/S_0,
\qquad
\partial_\sigma S_T=S_T(W_T-\sigma T).
$$

Multiply tangents by the discounted payoff slope:

- +1 for an in-the-money call.
- -1 for an in-the-money put.
- Zero otherwise.

Under a nondegenerate continuous distribution, the exact strike event
has probability zero.

For an arithmetic Asian, average spot tangents at fixing dates.
For a geometric Asian, differentiate the average log spot and multiply
by the geometric average.

The implementation tracks Brownian sums and tangents without storing
complete paths.

For controlled arithmetic Asians, it differentiates the geometric
payoff and adds the analytical derivative of its expectation.

Naively differentiating a call slope again gives zero almost everywhere
and misses gamma's strike-boundary contribution.
Gamma therefore uses finite differences here.

Ordinary pathwise rules are not applied to barrier indicators.

## Likelihood-ratio delta

For the European terminal normal Z, the spot density score is

$$
\frac{Z}{S_0\sigma\sqrt T}.
$$

Multiply the discounted payoff by this score.

Antithetic legs use opposite scores as well as opposite shocks.
The score method does not pathwise-differentiate the payoff.

Its variance differs from a pathwise estimator's variance.
Compare rather than assume which is better.

## Batches and portfolio uncertainty

Batch outputs are per unit.

With aggregation enabled, each observation is

$$
P_i=\sum_j q_jX_{ij}.
$$

Calculate the estimate and SE from these portfolio observations.
This includes covariance.

Summing marginal SEs or assuming independent contracts is incorrect
under shared shocks.

Opposite quantities in identical contracts cancel value and uncertainty.
Identical positive positions scale both together.

Aggregation requires Europeans with identical spot, rate, volatility,
and maturity. Strikes, call/put type, and quantities may differ.

Delta/gamma describe a common spot shift.
Vega describes a common volatility shift.

Multi-underlying correlation and heterogeneous-maturity portfolio
dynamics are not modeled.

Batching uses one GPU launch with separate item rows. Compatible European
portfolio rows share terminal and bumped scenarios within each observation.
Marginal rows remain separate simulations. Mixed-model/product batches use the
generic reference path, and an optional flag can force that path for comparisons.
The portfolio row still adds work, but avoids repeating the underlying calculation
for each strike. Optimized and reference results need only agree within floating-
point tolerance at fixed geometry; they need not have identical bits.

Compare matched marginal workloads when measuring launch batching alone.
See [Validation](11-validation.md#performance-comparison) for benchmark labels and
the intentionally unavailable portfolio fields in marginal-only rows.

## Example

```cpp
#include "qmc/risk.hpp"

qmc::Contract c;
c.option = {
    100, 100, .05, .2, 1, qmc::OptionType::Call
};

qmc::MCConfig cfg;
cfg.antithetic = true;

qmc::Evaluation request{
    qmc::Metric::FDGamma,
    .5,
    .001
};

auto cpu = qmc::risk_cpu(c, cfg, request, 4);

qmc::RiskWorkspace gpu;
auto device = gpu.estimate(c, cfg, request);
```

Check `ok` before reading an estimate.

Batch calls accept up to 256 positions.
Risk supports block sizes 32..256 and double precision.

The path budget counts base path legs.
Finite differences evolve several scenarios per observation.

Timing repetitions reuse the seed and do not improve sampling error.

Reference:
[Martin Haugh, Estimating the Greeks](https://www.columbia.edu/~mh2078/MonteCarlo/MCS_Greeks.pdf).

## Early-exercise scope

Phase 5 `BermudanContract` and `BermudanPolicy` are separate from the Phase 4 risk
API. Bermudan Greeks and portfolio aggregation are not implemented.

Bumping a frozen policy values a fixed exercise strategy under changed market
parameters. Retraining a policy at each bump also changes the strategy and adds
training noise. Those are different experiments, and neither is automatically a
validated optimal-exercise Greek estimator. Independent valuation, common shocks,
bump sweeps and policy-quality studies will be needed before adding that API.
