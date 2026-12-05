# Financial mathematics and contract conventions

## Risk-neutral model

The underlying follows geometric Brownian motion without dividends:

$$
dS_t = rS_t\,dt+\sigma S_t\,dW_t.
$$

The rate and volatility are constant. The exact grid-point transition is

$$
S_{t+\Delta t}
=
S_t\exp\left(
(r-\sigma^2/2)\Delta t+\sigma\sqrt{\Delta t}Z
\right),
\qquad Z\sim N(0,1).
$$

There is no Euler discretization error in these grid-point values.
Monitoring conventions can still define different contracts.

All implemented products exercise at maturity. Path dependence does
not imply American exercise.

## Monte Carlo price and standard error

For discounted observations X, the price estimate is

$$
\widehat V=\frac{1}{N}\sum_{i=1}^{N}X_i.
$$

The estimated standard error is

$$
\widehat{SE}=\frac{s_X}{\sqrt N},
$$

where s_X is the sample standard deviation using the N-1 denominator.

Welford updates and merges avoid the cancellation associated with
subtracting two large raw moments.

An approximate 95% confidence interval is

$$
\widehat V\pm1.96\,\widehat{SE}.
$$

This interval describes sampling uncertainty under the normal
approximation. It does not bound numerical, monitoring, or model error.

A correct estimator can fall outside a 95% interval. Statistical test
gates are useful regression checks, not proofs of correctness.

## Antithetic variates

For each sequence of normal shocks, simulate a second path with every
shock negated.

One observation is the average of the two discounted payoffs:

$$
X_{\mathrm{anti}}
=
\frac{X(Z)+X(-Z)}{2}.
$$

The pair legs are correlated. Standard error must therefore be computed
from pair averages.

N payoff evaluations give N/2 observations in antithetic mode.
The implementation requires an even payoff count of at least four.

Antithetic sampling helps the current examples, but does not guarantee
variance reduction for every possible exotic payoff.

## European options

Calls pay

$$
(S_T-K)^+,
$$

and puts pay

$$
(K-S_T)^+.
$$

The implementation uses the Black-Scholes analytical price as an
independent reference.

European pricing needs only the terminal spot. The path engine
therefore uses one transition for this product, regardless of the
configured path step count.

## Asian monitoring convention

Fixings occur at

$$
T/n,\;2T/n,\;\ldots,\;T.
$$

Today's spot S0 is excluded.

The arithmetic and geometric averages are

$$
A=\frac1n\sum_{i=1}^{n}S_{iT/n},
\qquad
G=\exp\left(\frac1n\sum_{i=1}^{n}\log S_{iT/n}\right).
$$

Calls pay max(A-K,0) or max(G-K,0).
Puts reverse the difference.
All payments occur at T.

Changing n changes the discrete fixing schedule and therefore the
contract.

## Geometric Asian analytical reference

The logarithm of G is normal, with mean

$$
m=\log S_0+(r-\sigma^2/2)T\frac{n+1}{2n}
$$

and variance

$$
v=\sigma^2T\frac{(n+1)(2n+1)}{6n^2}.
$$

Define

$$
F=\exp(m+v/2),
\qquad
d_2=\frac{m-\log K}{\sqrt v},
\qquad
d_1=d_2+\sqrt v.
$$

The call price is

$$
e^{-rT}\left[F\Phi(d_1)-K\Phi(d_2)\right].
$$

The put price is

$$
e^{-rT}\left[K\Phi(-d_2)-F\Phi(-d_1)\right].
$$

Here Phi is the standard normal cumulative distribution function.

One fixing reduces to the European option. This supplies both an
analytical reference and a useful consistency test.

## Arithmetic Asian control variate

Let X be the discounted arithmetic payoff and Y the discounted
geometric payoff generated from the same path.

Use

$$
X_{\mathrm{cv}}
=
X-\beta(Y-E[Y]).
$$

The geometric expectation E[Y] is available analytically.
For a coefficient fixed before pricing, the correction preserves
the expectation.

The implementation defaults to beta=1. It does not estimate beta from
the pricing paths.

Standard error is calculated from the corrected observations,
including antithetic pairing when enabled.

A separate pilot sample could estimate a better coefficient later.
Corrected individual observations need not be nonnegative.

## Discrete knock-out barriers

The implementation supports single up-and-out and down-and-out
barriers, with no rebate.

The barrier is observed at S0 and every grid point through T.
Touching counts as a breach.

A surviving path pays the corresponding vanilla terminal payoff.
A breached path pays zero.

Discrete monitoring ignores between-date crossings by definition.
It should not be described as continuous monitoring merely because
the grid is fine.

## Continuous barriers through Brownian bridges

Under constant-volatility GBM, conditional log-price crossings can be
integrated out.

Suppose both interval endpoints are on the safe side of the barrier.
Let a and b be their positive log distances from the barrier.

For an upper barrier:

$$
a=\log B-\log S_t,
\qquad
b=\log B-\log S_{t+\Delta t}.
$$

For a lower barrier, reverse these differences.

Conditional interval survival is

$$
p=
1-\exp\left(
-\frac{2ab}{\sigma^2\Delta t}
\right).
$$

Multiply the terminal vanilla payoff by the product of these interval
survival probabilities. Any endpoint breach gives zero survival.

The code evaluates survival using `-expm1(...)` to retain accuracy
when the result is close to zero.

This integrates crossing uncertainty rather than simulating an
additional Bernoulli event.

Under the stated GBM assumptions, it targets the continuous barrier
contract at any grid density. It is not a general correction for
stochastic volatility, jumps, moving barriers, or rebates.

For the same simulated endpoints, the continuous survival weight is no
greater than the discrete survival indicator. This gives a useful
pathwise pricing inequality for nonnegative knock-out payoffs.

## Continuous down-and-out call reference

An analytical reference is provided for the restricted case

$$
0<B\le K,
\qquad
B<S_0.
$$

Let

$$
\mu=\frac{r-\sigma^2/2}{\sigma^2}.
$$

Then

$$
C_{DO}
=
C_{BS}(S_0,K)
-
(B/S_0)^{2\mu}C_{BS}(B^2/S_0,K),
$$

where the Black-Scholes calls share the same rate, volatility, and
maturity.

An initial barrier breach gives zero value.

This formula is not used as an oracle for every barrier configuration.
Other cases rely on CPU/GPU comparisons and payoff invariants.

## Discrete lookbacks

Extrema include S0 and every grid point through T.

Let M and m be the observed maximum and minimum.

| Product | Call payoff | Put payoff |
| --- | --- | --- |
| Fixed strike | max(M-K,0) | max(K-m,0) |
| Floating strike | S_T-m | M-S_T |

Floating lookbacks ignore strike economically, although the common
`OptionSpec` validation still requires a positive strike.

Continuous lookbacks are not implemented.

Adding monitoring dates changes these discrete contracts. Do not
interpret that change as Monte Carlo sampling error.

Known synthetic paths test the extrema and payoff conventions
independently of the random generator.

## Philox and normal shocks

Philox is a counter-based pseudorandom generator. A counter and key
determine an output block.

CPU observations receive disjoint counter ranges through Random123.
The seed determines the key, while observation and draw-block indices
determine the counter.

The CPU implementation converts output bits to open-interval uniforms,
then uses Box-Muller to obtain normal shocks.

GPU threads use cuRAND Philox subsequences and cuRAND's normal
transformation.

CPU and GPU samples are not identical. Their estimates should agree
statistically rather than bit for bit.

A fixed seed provides reproducibility, not accuracy. Use analytical
references, independent-seed experiments, known payoff paths, and
convergence checks together.

## References

- [Random123](https://github.com/DEShawResearch/random123)
- [QuantLib geometric Asian engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/asian/analytic_discr_geom_av_price.cpp)
- [QuantLib barrier engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/barrier/mcbarrierengine.hpp)
