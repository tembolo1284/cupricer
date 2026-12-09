# Phase 9D: coupled European risk across the C ABI

The additive `cupricer/cup_stencils.h` API evaluates a weighted sum of up to
three European forward payoffs per observation. It supports finite-difference
Greeks and scenario P&L without discarding covariance between bumped values.
The original pricing ABI and existing C structs remain unchanged.

## Estimator and uncertainty

For active legs j, one observation is X = sum_j w_j Y_j(Z). Every leg uses the
same normal Z. With antithetics, each Y_j is its pair average at Z and -Z.
Welford moments are accumulated on X itself. The returned SE therefore includes
cross-leg covariance. Subtracting independently reported prices and combining
marginal SEs does not reproduce this estimator's uncertainty.

Evaluation is anchored at the first payoff:

    X = (sum_j w_j) Y_0 + sum_{j>0} w_j (Y_j - Y_0)

This avoids multiplying large price levels by cancelling weights before taking
differences. It does not eliminate finite-precision cancellation for tiny bumps.
A zero-shock P&L has exactly zero value and zero SE.

`payoff_paths` is the path budget PER LEG. With antithetics, observations are
payoff_paths / 2. Legs are coupled evaluations, not extra independent samples.
More legs increase work without increasing the observation count.

## C interface

Initialize each active leg as a valid `cup_european_v1`. Initialize the stencil's
size/version, leg_count in 1..3, reserved=0 and finite coefficients. Unused slots
are ignored. Submit 1..256 stencils with `cup_evaluate_stencils_v1` and the
existing MC config/output layout. `cup_stencil_api_version()` returns 1.

Signed estimates are returned in `cup_result_v1.price`; standard_error is
nonnegative. Validation or numerical failures leave every caller output intact.
Rebuild and install the header and shared library together; the shared library
is version 1.1.0 with SONAME 1. Older libraries lack the new symbols.

Native contexts remain synchronous, exclusive per caller and tied to their
selected device. The stencil GPU workspace is allocated lazily, reused on
subsequent calls and destroyed with the context. CUDA failures return statuses;
there is no mid-call backend fallback.

## Conventions

Central delta uses F+h and F-h with weights +1/(2h), -1/(2h).
Central gamma uses F, F+h, F-h with weights -2/h^2, +1/h^2, +1/h^2.
Central vega uses sigma+h and sigma-h with weights +1/(2h), -1/(2h).

Vega is per 1.0 decimal volatility; multiply by 0.01 for one volatility point.
Positive forward and nonnegative volatility constraints apply to every leg.

The ferrumquant adapter resolves futures discounting to expiry. FX uses its
delivery forward and delivery discount factor, with volatility time to expiry.
These are the existing instrument conventions, not a universal statement about
exchange premium settlement. Risk scenarios hold dates, strike and kind fixed.
A discount-factor shock alone does not recompute curve-implied forward carry.

This remains constant-volatility lognormal European execution. It does not
route rates Bermudans, SABR dynamics or commodity path models through GBM.
See ferrumquant's `docs/gpu_risk.md` for safe requests and instrument units.

## Validation

The full local CPU suite passes, including coupled analytical stencil checks,
zero differences, signed values, repeated calls, partial observation budgets,
maximum batches, worker invariance and unchanged outputs after failure.

The C ABI suites also pass AddressSanitizer and UndefinedBehaviorSanitizer with
leak detection disabled because the local tracing environment cannot run it.
This does not establish leak freedom.

Phase 9D CUDA sources passed a compile/link check with CUDA 13.0/GCC 14 only.
GPU execution and Compute Sanitizer checks for the new stencil kernel remain
to be run on the pinned CUDA 12.6 target. Prior device results concern earlier
phases and do not validate this new kernel.

On that target, run from cuPricer:

```bash
./build.sh build
./build.sh test
./build.sh sanitize capi
```

The capi sanitizer suite now includes both test_cup and test_cup_risk, using
memcheck, initcheck, racecheck and synccheck. See
[validation](11-validation.md) for harness details and
[C ABI](16-c_abi.md) for ownership and error rules.
