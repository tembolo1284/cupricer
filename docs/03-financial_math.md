# Financial mathematics and contract conventions

## Model and estimator

The underlying follows risk-neutral GBM without dividends:

$$
dS_t=rS_t\,dt+\sigma S_t\,dW_t.
$$

Exact grid-point transitions are

$$
S_{t+\Delta t}
=
S_t\exp((r-\sigma^2/2)\Delta t+\sigma\sqrt{\Delta t}Z).
$$

There is no Euler discretization error in these values.
A monitoring grid can still define a different contract from continuous
monitoring.

Price is the sample mean of discounted observations.
Standard error is sample standard deviation divided by the square root
of observation count.

Welford updates and merges avoid cancellation in $E[X^2]-(E[X])^2$.

A 95% interval is approximately mean plus/minus 1.96 standard errors
under a normal approximation. It is not a correctness guarantee or
a model-error bound.

Antithetic sampling averages discounted payoffs generated from Z and -Z
at every step. N payoff evaluations give N/2 observations.

It helps these examples but does not guarantee variance reduction for
every exotic payoff.

## Asian options

Fixings are at T/n, 2T/n, ..., T.
S0 is excluded.

Arithmetic average A and geometric average G use these n observations.
Calls pay max(A-K,0) or max(G-K,0).
Puts reverse the difference. Payment occurs at T.

The logarithm of G is normal, with

$$
m=\log S_0+(r-\sigma^2/2)T\frac{n+1}{2n},
$$

$$
v=\sigma^2T\frac{(n+1)(2n+1)}{6n^2}.
$$

Let

$$
F=\exp(m+v/2),\qquad
d_2=(m-\log K)/\sqrt v,\qquad
d_1=d_2+\sqrt v.
$$

The geometric call price is

$$
e^{-rT}[F\Phi(d_1)-K\Phi(d_2)].
$$

The put uses

$$
e^{-rT}[K\Phi(-d_2)-F\Phi(-d_1)].
$$

One fixing reduces to the European formula.

## Arithmetic Asian control

For discounted arithmetic and geometric payoffs X and Y from the same
path, use

$$
X_{cv}=X-\beta(Y-E[Y]).
$$

The coefficient is fixed before pricing, default beta=1.
It is not fitted on the pricing paths.

Since E[Y] is analytical, the correction preserves expectation.
SE is measured from corrected observations, after antithetic pairing
when enabled.

A separate pilot fit could improve beta later.
Corrected individual observations need not be nonnegative.

## Knock-out barriers

Single up-and-out and down-and-out barriers have no rebate.
They are observed at S0 and every subsequent grid point.
Touching counts as a breach.

Discrete monitoring ignores between-date crossings by definition.

For continuous monitoring under constant-volatility GBM, use log-price
Brownian-bridge survival.

If both endpoints are safe, let a and b be their positive log distances
from the barrier. Interval survival is

$$
p=1-\exp\left(-\frac{2ab}{\sigma^2\Delta t}\right).
$$

Multiply the vanilla terminal payoff by the product of interval survival
probabilities. An endpoint breach gives zero survival.

The code uses `-expm1(...)` for accuracy near zero.
It integrates crossing uncertainty rather than sampling an extra
Bernoulli event.

Under this model it targets the continuous barrier at any grid density.
It is not a general correction for stochastic volatility or jumps.

## Continuous down-and-out call reference

The restricted analytical reference requires 0 < B <= K and B < S0.

With

$$
\mu=(r-\sigma^2/2)/\sigma^2,
$$

the price is

$$
C_{DO}
=
C_{BS}(S_0,K)
-
(B/S_0)^{2\mu}C_{BS}(B^2/S_0,K).
$$

Other barrier cases use CPU/device comparisons and payoff invariants,
not this restricted formula.

For the same endpoints and nonnegative vanilla payoff, discrete
knock-out value is at least continuous knock-out value.

## Discrete lookbacks

Extrema include S0 and every grid point through T.
These have European exercise and path-dependent payoffs.

| Product | Call payoff | Put payoff |
| --- | --- | --- |
| Fixed strike | max(M-K,0) | max(K-m,0) |
| Floating strike | S_T-m | M-S_T |

M and m are the observed maximum and minimum.

Floating lookbacks ignore strike economically, although shared
OptionSpec validation still requires a positive strike.

Continuous lookbacks are not implemented.

Discrete monitoring observes a maximum no greater than the continuous
maximum and a minimum no smaller than the continuous minimum.
Thus all four implemented discrete lookback payoffs underestimate their
continuous counterparts path by path.

This monitoring bias is separate from Monte Carlo sampling error.
Refining the grid changes the discrete contract.

## Philox and validation

Philox is a counter-based pseudorandom generator.
A counter and key determine an output block.

CPU observations use disjoint counter ranges through Random123.
GPU threads use cuRAND subsequences. The Phase 5 policy engine assigns them
by observation index; earlier CUDA engines assign them by thread.

Box-Muller or cuRAND transforms uniform bits into normal shocks.
A seed gives reproducibility, not accuracy.

Use analytical references, independent-seed experiments, known payoff
paths, and convergence checks together.

The Phase 2 benchmark retains a serial `std::mt19937_64` baseline.
The path/risk CPU engines use Random123 Philox.

## Greeks

See [Greeks](07-greeks.md) for analytical delta/gamma/vega, stencil bias,
pathwise derivatives, likelihood ratios, and portfolio covariance.

Greek SEs are computed from observation-level derivatives or differences,
not independently estimated price errors.

## Early exercise

A Bermudan option permits exercise at specified dates. An American option permits
continuous exercise. The CRR reference supports European, Bermudan and American
exercise on a tree; Monte Carlo values a fitted Bermudan stopping policy.

Longstaff-Schwartz fits continuation values backward on training paths and then
values the frozen policy on fresh paths. Its reported SE is conditional on that
policy. Policy error, training variability and American exercise-grid error are
separate from this SE.

The basis uses centered/scaled S/K and polynomial Householder QR. Negative fitted
continuation is floored at zero when making exercise decisions. Only positive
intrinsic value can trigger early exercise.

Full conventions, equations, limitations and references are in
[Early exercise](08-early_exercise.md).

## References

- [Random123](https://github.com/DEShawResearch/random123)
- [QuantLib geometric Asian engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/asian/analytic_discr_geom_av_price.cpp)
- [QuantLib barrier engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/barrier/mcbarrierengine.hpp)
