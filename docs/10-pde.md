# American obstacle PDE: Phase 7

This engine prices European and continuously exercisable American vanilla calls
and puts under constant-rate GBM, without dividends. It supplies a numerical
reference independent of the CRR tree and fitted exercise policy. It does not
implement a martingale dual bound or early-exercise Greeks.

## Build and run

```bash
python3 scripts/apply_phase7.py --check
python3 scripts/apply_phase7.py
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Pde
./build.sh pde 256 512 16 > pde.csv 2> pde-notes.txt
```

CPU-only:

```bash
./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu test -R Pde
./build.sh --cpu pde 256 512 16 > pde-cpu.csv 2> pde-cpu-notes.txt
```

The optional arguments are spatial intervals, full time steps and batch size.
Defaults are 256, 512 and 16. Run/test do not rebuild automatically. The existing
CUDA 12.6/GCC 11/Ada profile remains the target configuration.

The demo prints CPU splitting and, in CUDA builds, warmed reused-workspace GPU
results. It also prints a CPU PSOR check and independently valued eight-interval
Bermudan-policy diagnostics to stderr. It is a numerical comparison, not a full
performance study: CPU timings are single calls and batch times repeat across
rows. Do not sum repeated batch times or interpret rows as independent repeats.

## The financial problem

For time remaining tau, the Black-Scholes generator is

$$
\mathcal L V=\tfrac12\sigma^2S^2 V_{SS}+rS V_S-rV.
$$

European values satisfy $V_\tau=\mathcal L V$. American values instead satisfy

$$
V\ge g,\qquad V_\tau-\mathcal L V\ge0,\qquad
(V-g)(V_\tau-\mathcal L V)=0,
$$

where $g$ is intrinsic value. In the continuation region the PDE holds; in the
exercise region the value meets the obstacle. Initial data at tau=0 is the payoff.

A Bermudan policy permits exercise only on specified dates. The American PDE
allows exercise at any time in its limiting problem. Their price difference
therefore includes schedule effects as well as policy and numerical errors.

## Space, boundaries and time

The grid is uniform on [0,S_max], with space_steps intervals and both endpoints.
The default S_max is four times max(spot,strike) for each request. A supplied
positive S_max must exceed both spot and strike. Spot values use linear
interpolation; domain, interpolation and spatial errors need separate checks.

Interior diffusion and drift use centered differences. Where centered drift
would make an off-diagonal generator entry negative, that row uses upwind drift.
This protects the sign structure but can reduce local spatial order. Do not
promise universal quadratic convergence for low-volatility or drift-heavy cases.

At S=0 the European put is discounted strike and the call is zero. At S_max the
European call uses its large-spot asymptote and the put is zero. American endpoint
values also respect immediate exercise. The upper boundary is an approximation:
for high volatility, long maturity or strongly negative rates the default domain
may be inadequate.

The first two full steps become four backward-Euler half steps by default.
This Rannacher startup damps the payoff kink. Remaining steps use Crank-Nicolson.
Turning startup off is supported for experiments, not asserted to improve results.
Neither startup nor implicit stability proves positivity or universal accuracy
for every coarse grid.

Expiry and zero-volatility requests use exact deterministic values. Under constant
rates the discounted deterministic vanilla payoff attains its maximum at an
endpoint, so American valuation compares immediate exercise with maturity.

## Obstacle splitting and PSOR

Let L be the spatial generator, h a time increment and theta the implicit weight.
The splitting solver first computes an intermediate value:

$$
(I-\theta hL)\bar U=
(I+(1-\theta)hL)U_{old}+h\lambda_{old},
$$

with the prescribed boundary rows. It then updates each interior component:

$$
U_{new}=\max(\bar U-h\lambda_{old},g),\qquad
\lambda_{new}=\max(0,\lambda_{old}+(g-\bar U)/h).
$$

This is an Ikonen-Toivanen multiplier split. Retaining the multiplier distinguishes
it from simply clipping an unconstrained European step. Splitting still has
finite-step error; it is not an exact LCP solve at each step.

The CPU also offers projected SOR, independently solving the discrete obstacle
problem to a residual tolerance. It uses the same grid, boundaries and time
scheme, so agreement checks the obstacle/linear-solve implementation, while
Black-Scholes and trees supply external numerical references. PSOR failure to
meet tolerance returns NoConvergence rather than a successful partial result.

## API and CUDA execution

```cpp
#include "qmc/pde.hpp"

qmc::PdeRequest request{
    {100,100,.05,.2,1,qmc::OptionType::Put},
    qmc::PdeExercise::American
};

qmc::PdeConfig cfg;
cfg.space_steps=400;
cfg.time_steps=800;
auto cpu=qmc::price_pde_cpu(request,cfg);

cfg.solver=qmc::PdeSolver::Psor;
auto psor=qmc::price_pde_cpu(request,cfg);

// CUDA builds only. Separate workspace for each concurrent caller/device.
cfg.solver=qmc::PdeSolver::Splitting;
std::vector<qmc::PdeRequest> book{request};
qmc::PdeWorkspace workspace;
auto gpu=workspace.price(book,cfg);
```

CPU batches are serial. CUDA batches use separate strided tridiagonal systems
solved by cusparseDgtsv2StridedBatch, with kernels assembling each step and updating
the multiplier. Requests share space/time counts, but can have different market
parameters, maturities, styles and domains. The workspace retains buffers and
cuSPARSE resources, uses the default stream and is synchronous. It is neither
thread-safe nor device-migratable. Keep its construction device current for use
and destruction. GPU PSOR is unsupported and rejected before launching work.

Arrays include boundary rows. CUDA storage is capped at 4096 requests and
2^22 grid nodes per batch; this limits allocation size, not computational work.
Space intervals are 4..8192 and time steps 2..100000. Allocation failures may
throw; CUDA errors use CUDA_CHECK and cuSPARSE failures throw runtime_error.

The CUDA device_ms interval includes initialization, assembly, cuSPARSE solves,
updates and submission gaps between events. It is not a single-kernel time.
Batch total_ms also includes validation, applicable allocations/copies, host
residual checks and extraction. GPU per-contract total_ms is zero because batch
latency is not apportioned. CPU scalar totals measure the individual call.
All host totals use the shared clock identified in the CSV.

Returned grids are values at valuation time. residual is the final discrete
LCP residual divided by max(1,strike,S_max), using the unsplit right-hand side.
For Europeans it is a normalized linear residual. For splitting, a nonzero LCP
residual can reflect splitting error; the PSOR tolerance is not a gate on it.
This residual is neither a price error bound nor a Monte Carlo standard error.

## Refinement and validation

Start with the ATM put. Run spatial refinement with many fixed time steps:

```bash
./build.sh pde 100 1600 4 > pde-space-100.csv
./build.sh pde 200 1600 4 > pde-space-200.csv
./build.sh pde 400 1600 4 > pde-space-400.csv
./build.sh pde 800 1600 4 > pde-space-800.csv
```

Then fix the spatial grid and vary time steps. Use the C++ API to enlarge S_max
while increasing space_steps proportionally, preserving spatial spacing. Widening
the domain at fixed node count also coarsens the grid and confounds the test.

Compare Europeans with Black-Scholes, American puts with refined trees and
splitting with PSOR. Positive-rate non-dividend American calls should approach
the European value. Negative rates require separate tests. The demo's 2048-step
American tree is a reference approximation, not an exact target or dual bound.

The CPU tests cover these cases, malformed requests, deterministic limits,
notional scaling, obstacle shape and an independently valued Bermudan policy.
The policy comparison includes sampling and numerical allowance; it does not
certify an upper bound. GPU tests compare all grid nodes on mixed batches and
exercise tiny/non-power-of-two systems plus buffer grow/shrink reuse.

Run the four explicit Compute Sanitizer commands in [Validation](11-validation.md).
The current validation runner does not automatically select test_pde_gpu for its
focused sanitizer passes. Target GPU execution and sanitizer validation of this
phase remain pending. Local compilation alone cannot establish their outcome.

Phase 8 can add valid martingale dual bounds. The PDE provides an independent
numerical check for that work, but does not itself produce a certified sandwich.

## References

- [Ikonen and Toivanen, operator splitting methods](https://masterfinance.math.univ-paris-diderot.fr/attachments/article/50/ikonen_toivanen.pdf)
- [cuSPARSE CUDA 12.6 tridiagonal routines](https://docs.nvidia.com/cuda/archive/12.6.0/cusparse/index.html)
