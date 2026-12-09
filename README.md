# cuPricer

cuPricer started with a simple question: can a CUDA Monte Carlo simulation
reproduce the Black-Scholes price? It has grown into a C++20/CUDA project for
learning how pricing models, numerical methods and parallel hardware fit together.

The project now covers European options, Asians, barriers and discrete lookbacks;
Greeks and portfolio risk; fitted Bermudan exercise policies with primal-dual
bounds; and an American obstacle-PDE solver. Serial and multicore CPU
implementations sit alongside CUDA engines, with analytical formulas, trees and
independent numerical methods used to check the results.

The emphasis is on understanding the answer as well as computing it: sampling
uncertainty, exercise-policy error, grid convergence and trustworthy timings all
have their own checks. The model is constant-parameter GBM without dividends.
Product-specific assumptions and limitations are documented below.

## Get running

```bash
chmod +x build.sh
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:/usr/lib/wsl/lib"
./build.sh build
./build.sh test
./build.sh run
```

The default profile pins CUDA 12.6, GCC 11 and Ada architecture. Use `--cpu`
before the command for a CPU-only build. See the
[quick start](docs/01-quick_start.md) for requirements, runtime-library selection,
other profiles and commands for pricing, risk and exercise studies.

Exact Random123 and GoogleTest dependency pins are recorded in
[CMakeLists.txt](CMakeLists.txt). GPU routines use cuRAND and cuSPARSE.

The target CUDA 12.6 setup has passed the full test suite and all four Compute
Sanitizer tools on both the PDE and dual GPU suites. See
[validation](docs/11-validation.md) for the scope of the checks and how to repeat
them. Numerical refinement remains a separate check from memory and race safety.

## Explore the project

The numbered documents provide a suggested reading order. Start where your
background makes the material useful:

- **New to CUDA:** [CUDA basics](docs/02-cuda_basics.md), then the
  [CUDA tutorial](docs/05-tutorial.md).
- **Understand the pricing:** [Financial mathematics](docs/03-financial_math.md)
  and [Greeks](docs/07-greeks.md).
- **Understand the implementation:** [Compute model](docs/04-compute_model.md)
  and [architecture](docs/06-architecture.md).
- **Explore early exercise:** [Bermudan policies](docs/08-early_exercise.md),
  [convergence studies](docs/09-convergence.md), then the
  [American PDE](docs/10-pde.md) and
  [primal-dual bounds](docs/14-primal_dual.md).
- **Check results and performance:** [Validation](docs/11-validation.md) and
  [timing diagnostics](docs/12-timing.md). For budget sweeps, see
  [dual convergence studies](docs/15-dual_studies.md).

## What comes next

Phase 8 target validation and two ATM-put seed studies are complete. The
[primal-dual documentation](docs/14-primal_dual.md) records the construction,
uncertainty and scope of that evidence. C ABI/ferrumquant integration is next;
forward pricing foundations and SABR follow. See [Next steps](docs/13-next_steps.md).

## C ABI preview: Phase 9A

A versioned C interface supports European lognormal forward batches with
explicit discount factors, CPU execution and optional CUDA execution.
It reports standard errors, observation counts and backend/fallback metadata.
See [C ABI](docs/16-c_abi.md) for ownership, error handling and validation status.
The ferrumquant Rust adapter passed explicit CUDA acceptance. Phase 9C adds instrument mappings.

## Phase 9D: coupled European risk

The additive C ABI supports covariance-aware finite-difference Greeks and
scenario P&L. The capi sanitizer suite includes test_cup_risk. Local CPU checks
pass; the new CUDA kernel still needs target-device validation. See
[coupled risk](docs/17-coupled_risk.md) for conventions, scope and commands.
