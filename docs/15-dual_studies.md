# Running primal-dual convergence studies

These optional studies vary inner and outer simulation budgets separately.
They complement unit tests and device sanitizers. Successful execution alone
is not a numerical convergence verdict.

## Build and check first

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh check
```

`check` runs CTest and all four device tools on the PDE and dual GPU suites
for CUDA profiles. `./build.sh sanitize all` selects broader device coverage.
The existing validation runner covers risk and Bermudan checks and benchmarks:

```bash
bash scripts/validate.sh --sanitizers --benchmark --bermudan
```

That runner is separate from the convergence sweeps below. Repeating all these
commands after a documentation-only edit is unnecessary.

## Study helper

```bash
./build.sh bounds-study quick cpu 4 100000
./build.sh bounds-study full cpu 4 100000
```

Arguments are mode, backend, CPU workers and training seed base. Defaults are
`full cpu 4 100000`. This command runs existing executables; it does not build.
The default CUDA 12.6 profile retains its toolkit and runtime-library pinning
when the chosen valuation backend is CPU.

For a CPU-only build:

```bash
./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu bounds-study quick cpu
./build.sh --cpu bounds-study full cpu
```

For paired CPU/GPU studies using the CUDA build:

```bash
./build.sh bounds-study quick both
./build.sh bounds-study full both
```

GPU-only studies accept `gpu`. CPU profiles require `cpu`. Zero workers selects
hardware concurrency. GPU runtime depends on the nested work, and full CPU/GPU
studies can take substantially longer than quick execution checks.

| Mode | Inner sweep | Outer sweep |
| --- | --- | --- |
| quick | 256 outer observations; inner 4, 16; 2 replicas | Outer 128, 512; inner 8; 2 replicas |
| full | 16384 outer observations; inner 16, 64, 256, 1024; 5 replicas | Outer 8192, 32768, 131072; inner 64; 3 replicas |

Quick mode checks execution and output generation. Its small budgets do not
justify convergence conclusions or reliable CLT confidence statements.

Each command creates a unique ignored `dual-study-<UTC timestamp>-<suffix>/`
directory under the repository. It contains:

- `run.txt`: profile, build type, backend, budgets, workers, seed and Git commit.
- `dual-inner-<budget>.csv` and matching `-notes.txt` files.
- `dual-outer-<budget>.csv` and matching `-notes.txt` files.
- `COMPLETE`: created only after every study process exits successfully.

The helper stops on failure and retains partial output. Inspect the relevant
notes file. An absent `COMPLETE` marker means the requested run did not finish.
A present marker establishes execution success, not statistical acceptance.
The Git commit label does not certify that the working tree was clean.

## What changes between budgets

Each `dual_demo` invocation trains a quadratic policy on 32768 paths. The same
seed and configuration reproduce that policy across the sweep. Each valuation
replica has distinct outer and inner seeds, separate from training.

Across budgets the stream mapping retains draw prefixes. Rows are correlated
comparisons, not additional independent replicas. CPU serial and parallel rows
are duplicate numerical observations. Count only one CPU backend when pooling.

The inner sweep changes the accuracy of conditional estimates inside the
martingale. The upper expectation generally becomes tighter as nested noise
falls, but finite-run estimates need not change monotonically. Policy loss and
surrogate slack can leave a positive gap even at large inner budgets.

The outer sweep holds inner budget fixed and estimates the same expectations
more precisely. A fourfold observation increase should approximately halve the
lower, upper and gap SEs. It should not systematically drive the expected gap
to zero. A price difference between two budget rows needs a paired analysis;
reused draw prefixes invalidate an assumption of independent rows.

## Reviewed CPU sweeps

The uploaded full sweeps used training seed 100000 and the ATM put described in
[Primal-dual bounds](14-primal_dual.md). These tables average distinct valuation
replicas from the CPU-parallel rows. Their conditional SE is
`sqrt(sum(SE_i squared))/replica_count`; it excludes policy-training variation.

Inner sweep: 16384 outer observations, five valuation replicas.

| Inner samples | Lower +/- SE | Upper +/- SE | Paired gap +/- SE |
| ---: | ---: | ---: | ---: |
| 16 | 6.01383 +/- 0.00241 | 6.04430 +/- 0.00234 | 0.03048 +/- 0.00042 |
| 64 | 6.01333 +/- 0.00148 | 6.02991 +/- 0.00142 | 0.01658 +/- 0.00028 |
| 256 | 6.01221 +/- 0.00113 | 6.02490 +/- 0.00107 | 0.01270 +/- 0.00024 |
| 1024 | 6.01161 +/- 0.00102 | 6.02337 +/- 0.00097 | 0.01176 +/- 0.00023 |

The measured gap fell about 61%, with diminishing reductions at larger inner
budgets. This supports reduced nested noise without establishing the remaining
policy loss or a limiting gap.

Outer sweep: 64 inner samples, three valuation replicas.

| Outer observations | Lower SE | Upper SE | Gap +/- SE |
| ---: | ---: | ---: | ---: |
| 8192 | 0.002689 | 0.002594 | 0.01701 +/- 0.000507 |
| 32768 | 0.001349 | 0.001297 | 0.01674 +/- 0.000276 |
| 131072 | 0.000674 | 0.000648 | 0.01654 +/- 0.000137 |

Lower and upper SEs approximately halved at each fourfold increase. Gap SE
improved by factors of about 1.84 and 2.02. The gap itself stayed near 0.017,
consistent with greater precision at fixed inner budget.

The reviewed files had finite numeric fields, consistent gap/confidence
arithmetic, exact CPU serial/parallel agreement and the aligned Bermudan tree
inside each reported approximate confidence envelope. This is evidence for
this fixed-policy case, not a confidence-coverage study or a proof of correctness.
The separate `dual.csv` CPU/GPU run also retained finite, consistent output.

## Repeat with an independent training seed

```bash
./build.sh bounds-study full cpu 4 90000000
```

This changes training, outer and inner seeds. More independent training replicas
and additional contracts are needed to characterize policy variation and wider
numerical behavior. The target is the matched Bermudan exercise schedule, not
the continuously exercisable American PDE.

The pricing construction, uncertainty conventions, optional plotting and earlier
CPU/GPU studies are documented in [Primal-dual bounds](14-primal_dual.md).
