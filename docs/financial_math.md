# Financial mathematics and contract conventions

## Model and estimator

The underlying follows risk-neutral GBM without dividends:

$$
dS_t = r S_t\,dt + \sigma S_t\,dW_t.
$$

Exact increments at grid points are

$$
S_{t+\Delta t}
=
S_t \exp((r-\sigma^2/2)\Delta t+\sigma\sqrt{\Delta t}Z).
$$

There is no Euler discretization error in these grid-point values.
A monitoring grid can still define a different contract from continuous
monitoring.

For discounted observations X, price is their sample mean.
Standard error is sample standard deviation divided by the square root
of observation count.

Welford updates and merges avoid cancellation in E[X^2] minus E[X]^2.

A 95% interval is approximately mean plus/minus 1.96 standard errors
under a normal approximation.
It is neither a correctness guarantee nor a model-error bound.

Antithetic sampling uses one observation equal to half the sum of two
discounted payoffs generated from Z and -Z at every step.

N payoff evaluations give N/2 observations.
This is useful for these examples but does not guarantee a variance
reduction for every possible exotic payoff.

## Asian options and the control variate

Fixings are at T/n, 2T/n, ..., T.
S0 is excluded.

Define arithmetic average A and geometric average G over the n
observations.

Calls pay max(A-K,0) or max(G-K,0).
Puts reverse the difference.
All payments occur at T.

The logarithm of G is normal, with

$$
m=\log S_0+(r-\sigma^2/2)T\frac{n+1}{2n},
$$

$$
v=\sigma^2 T\frac{(n+1)(2n+1)}{6n^2}.
$$

Let

$$
F=\exp(m+v/2),
\qquad
d_2=\frac{m-\log K}{\sqrt v},
\qquad
d_1=d_2+\sqrt v.
$$

The geometric call price is

$$
e^{-rT}[F\Phi(d_1)-K\Phi(d_2)].
$$

The corresponding put uses

$$
e^{-rT}[K\Phi(-d_2)-F\Phi(-d_1)].
$$

One fixing reduces to the European formula.

For arithmetic pricing, let X and Y be discounted arithmetic and
geometric payoffs from the same path.

The corrected observation is

$$
X_{cv}=X-\beta(Y-E[Y]).
$$

The implementation fixes the coefficient before pricing, default beta=1.
It does not fit beta on the pricing paths.

Since E[Y] is analytical, the correction preserves the expectation.

Standard error is measured directly from corrected observations,
after antithetic pairing when enabled.

A separate pilot fit could improve beta later.
Corrected individual observations need not be nonnegative.

## Knock-out barriers

Only single up-and-out and down-and-out barriers with no rebate are
implemented.

The barrier is monitored at S0 and every subsequent grid point.
Touching counts as a breach.

Discrete monitoring ignores between-date crossings by definition.

For continuous monitoring under this constant-volatility GBM, use
log-price Brownian-bridge survival.

If both interval endpoints are on the safe side, let a and b be their
positive log distances from the barrier.
Conditional survival is

$$
p=1-\exp\left(-\frac{2ab}{\sigma^2\Delta t}\right).
$$

Multiply the terminal vanilla payoff by the product of interval survival
probabilities.

The code uses `-expm1(...)` to retain accuracy near zero.
An endpoint breach gives zero survival.

This integrates out crossing uncertainty instead of simulating an extra
Bernoulli event.

Under the stated model it targets the continuous barrier at any grid
density. It is not a general correction for stochastic volatility
or jumps.

For validation, a restricted continuous down-and-out call oracle is
provided for 0 < B <= K and B < S0.

With

$$
\mu=\frac{r-\sigma^2/2}{\sigma^2},
$$

the price is

$$
C_{DO}
=
C_{BS}(S_0,K)
-
(B/S_0)^{2\mu}C_{BS}(B^2/S_0,K).
$$

Other barrier cases are compared with the CPU engine and payoff
invariants, not this restricted formula.

A discrete knock-out value is at least the continuous value for the
same endpoints and a nonnegative vanilla payoff.

## Discrete lookbacks

Extrema include S0 and every grid point through T.

These are European-exercise options with path-dependent payoffs,
not American options.

| Product | Call payoff | Put payoff |
| --- | --- | --- |
| Fixed strike | max(M-K,0) | max(K-m,0) |
| Floating strike | S_T-m | M-S_T |

M and m are the observed maximum and minimum.

Floating lookbacks ignore strike economically, although the shared
OptionSpec still requires a positive strike for validation.

Continuous lookbacks are not implemented.

Refining the observation grid changes these discrete contracts.
Do not label that difference as Monte Carlo sampling error.

## Philox and validation

Philox is a counter-based pseudorandom generator: a counter and key
determine an output block.

CPU observations use disjoint counter ranges through Random123.
GPU threads use cuRAND subsequences.

Box-Muller or cuRAND normal transformations turn uniform bits into
normal shocks.

A fixed seed provides reproducibility, not accuracy.

Use analytical references, independent-seed experiments, known payoff
paths, and convergence checks as complementary validation tools.

References:

- [Random123](https://github.com/DEShawResearch/random123)
- [QuantLib geometric Asian engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/asian/analytic_discr_geom_av_price.cpp)
- [QuantLib barrier engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/barrier/mcbarrierengine.hpp)
