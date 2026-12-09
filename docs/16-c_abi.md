# Phase 9A: European forward C ABI

The interface in `include/cupricer/cup.h` exposes one shared model: a European
terminal payoff on a positive lognormal forward with constant volatility.
It provides CPU execution and optional CUDA execution. It is not a general
backend for every instrument in ferrumquant.

## Financial contract

For expiry T, forward F, strike K, volatility sigma and discount factor D:

$$
F_T=F\exp(-\tfrac12\sigma^2T+\sigma\sqrt T Z),\qquad
PV=D\,E[\max(\phi(F_T-K),0)].
$$

Call uses phi=1, put uses phi=-1. Inputs require F,K,D>0 and sigma,T>=0.
Discount factors above one are accepted. Zero expiry or volatility is deterministic.
Prices and SEs are per unit quantity. Apply quantity to price and its absolute
value to SE. Discounts and volatility are dimensionless; expiry is in years.

Ferrumquant supplies forwards, discount factors, dates and conventions. This
contract supports compatible European equity, FX and Black-76 terminal payoffs.
FX expiry and delivery may differ: use the delivery forward and discount factor,
and volatility time to expiry. Spot Greeks and forward Greeks are not interchangeable.
The first ABI returns price only, not Greeks.

No dividend schedule, curve object, currency, Hull-White model, commodity forward
curve dynamics or SABR process crosses this boundary. Negative/zero forwards,
normal pricing, path dependence and early exercise are unsupported. A SABR smile
may supply a strike's constant implied volatility for a European approximation;
that does not turn this simulator into a SABR path model.

## Build and run

After copying the Phase 9A files:

```bash
python3 scripts/apply_phase9a.py
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Cup
./build.sh capi
./build.sh sanitize capi
```

`./build.sh check` also includes the C ABI sanitizer suite after integration.
The plain C example requests CPU execution. CUDA-specific tests explicitly
request CUDA; a missing device is a failure, not a skipped success.

CPU-only:

```bash
./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu test -R Cup
./build.sh --cpu capi
```

The new shared library is `libcupricer_c.so` on Linux, with SONAME major 1.
Existing C++ targets retain their APIs. This module shares the Philox CPU helper
and Welford moments, but uses a dedicated forward-payoff execution path so the
exported API never invokes the existing aborting CUDA_CHECK macros.

The CUDA implementation uses 128-thread blocks and at most 64 blocks per option.
The CPU uses fixed 256-observation chunks and ordered merging. This first batch
implementation is a correctness/integration baseline, not a new performance claim.

## API and ownership

1. Fill `cup_context_config_v1`, including size, ABI version and zero reserved fields.
2. Create an opaque handle with `cup_context_create_v1`.
3. Submit input/output arrays using `cup_price_european_v1`.
4. Destroy the handle exactly once with `cup_context_destroy`.

The full example is `examples/cup_c_example.c`, compiled as C11. Exported calls
use C linkage and fixed-width integer fields, not C++ objects, enums or containers.
Structure layout follows the target platform ABI. Version 1 requires exact
structure sizes and ABI version 1; it does not silently accept incompatible layouts.
`result_size` must match sizeof(cup_result_v1). Outputs include their size/version.

All input/output storage belongs to the caller. Arrays must be correctly sized,
aligned, valid and non-overlapping for the call. Null or malformed arguments
are rejected where detectable; arbitrary invalid pointers cannot be made safe
by a C library. Do not copy handles or destroy them during a call. A concurrent
pricing call on one context returns CUP_BUSY; separate contexts can be used by
separate callers. Destruction requires exclusive ownership.

The handle retains only execution settings/resources, not instruments or curves.
CUDA buffers are retained across calls. Calls are synchronous and use the default
stream. CUDA calls select the context's device on the calling thread and do not
restore the previous device. Device synchronization may wait for unrelated work
on that device. Custom streams and service scheduling are later extensions.

Destroy(NULL) succeeds. Destroy consumes a valid handle even when CUDA cleanup
returns an error. Do not retry destruction on the same pointer. Serious driver
or context errors can prevent resource cleanup; a returned error does not imply
that a damaged CUDA context can safely continue.

## Backends and errors

CUP_CPU explicitly selects CPU. CUP_CUDA explicitly requests CUDA and fails if
unavailable. CUP_AUTO attempts CUDA during context creation and may select CPU
if CUDA support is absent or initialization fails. Invalid settings, including
an out-of-range device on an available CUDA system, remain errors.

Each result identifies requested and actual backend plus fallback_status.
CUP_OK means no fallback. Other fallback codes identify the initialization
failure category. An AUTO call that subsequently encounters a CUDA execution
failure returns that failure; it does not silently retry on CPU.

The optional cup_error buffer receives status and a bounded, null-terminated
message. No C++ exception crosses the boundary. Host allocation failures,
invalid requests, numerical failures and CUDA failures have distinct status
codes. CUDA allocation failures use CUP_CUDA_FAILURE and the CUDA error message.

Batch validation is all-or-nothing. Every result remains unchanged if validation,
execution or numerical checks fail. Capacity must cover count, and count must
be 1..256. Reserved fields must be zero. A failed create sets its output handle
to NULL; callers must not pass an existing live handle as that output slot.

CPU-only builds neither compile nor link CUDA. A CUDA-enabled shared library
still requires its CUDA runtime libraries to load, even for CPU requests.
AUTO fallback cannot repair a missing dynamic-loader dependency.

## Sampling semantics

payoff_paths counts terminal payoff evaluations. With antithetic=1 it must be
even and at least four; pair means are independent observations. Otherwise it
must be at least two. The maximum is 2^26 evaluations. Workers range from 0 to
1024, with zero selecting hardware concurrency. The implementation uses FP64.

Each option uses the same observation-indexed shocks within a batch. Marginal
prices therefore have cross-option covariance. The API does not report portfolio
SEs; never combine marginal SEs as though the options were independent.

CPU uses Random123 Philox and CUDA uses cuRAND Philox. Fixed seeds reproduce
results on a fixed backend/build. Worker count does not change CPU results.
CPU/GPU comparison is statistical, not bitwise. The seed alone does not prove
stream independence. Non-finite samples fail the batch rather than being dropped.

## Validation and next steps

Tests cover calls/puts against an independent Black formula, discount factors
above one, deterministic limits, scaling, paired/unpaired observation counts,
worker invariance, exact repeats, invalid sizes/versions, unchanged failure
outputs, batch limits, numerical failures and CPU-only fallback metadata.
CUDA tests add analytical/statistical comparisons, repeated calls, partial blocks,
deterministic paths and maximum batches. The C example independently checks that
the public header and shared library work from a C translation unit.

The complete local CPU suite and plain C example passed, including address and
undefined-behavior instrumentation with leak detection disabled for the tracing
environment. This does not establish leak freedom. The new CUDA source also
passed a compile/link check only with CUDA 13.0/GCC 14; this was not a GPU
execution check. A CUDA-linked C client ran on CPU,
and missing-driver initialization returned a recoverable error or AUTO fallback.
The original Phase 9A suite and device tools passed on CUDA 12.6. The
Phase 9B finite-transition guard subsequently passed the updated cuPricer check,
and the Rust adapter passed its explicit CUDA test and example without fallback.
Phase 9C adds ferrumquant instrument mappings without changing this C ABI.

Phase 9B added fq-cupricer-sys and a safe fq-gpu adapter in ferrumquant, keeping unsafe
FFI confined to the boundary crate and CUDA optional for ordinary Rust builds.
Use ferrumquant's existing Black formulas as references. It already implements
SABR smile evaluation/calibration; reuse it rather than duplicating that layer.
A later gRPC service can own execution contexts and submit bounded batches;
network transport is separate from this in-process ABI.

## Phase 9D: coupled European risk

The additive C ABI supports covariance-aware finite-difference Greeks and
scenario P&L. The capi sanitizer suite includes test_cup_risk. Local CPU checks
pass; the new CUDA kernel still needs target-device validation. See
[coupled risk](17-coupled_risk.md) for conventions, scope and commands.
