# Exercise-policy convergence studies

Phase 6 adds `exercise_study`, a controlled experiment around the existing
Longstaff-Schwartz trainer, independent valuation engines and CRR reference.
It adds no pricing kernel and no American obstacle-PDE solver. That solver is
implemented separately in Phase 7; see [PDE pricing](10-pde.md).

## Run a study

Build first. The executable defaults to a quick CPU study of the ATM put.

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh study quick both atm-put 4

./build.sh --cpu build -DBUILD_TESTING=ON
./build.sh --cpu study quick cpu all 4

./build.sh study full both atm-put 4
./build.sh study full both all 4
./build.sh run study --help
```

The full/all experiment is substantial. Begin with quick mode to check the
workflow, then run full mode on one case before expanding to every case.

Arguments, all optional and positional:

```text
exercise_study [quick|full] [cpu|gpu|both] [CASE|all] [WORKERS] [SEED_BASE] [NEW_DIRECTORY]
```

Defaults are `quick cpu atm-put 0 100000`. Zero workers requests automatic CPU
selection. An explicit count in 1..1024 is also accepted. GPU requests use visible
device zero. A CPU-only build rejects `gpu` or `both`; it does not silently change
the requested backend.

By default, the program creates `exercise-study-<epoch-microseconds>/`. An explicit
output directory must not already exist. For example:

```bash
./build.sh study full both atm-put 4 90000000 exercise-study-holdout
```

The standard output prefix is ignored by Git. Keep custom output outside source
commits too. The run finishes successfully only after closing all CSV files and
writing `status=complete` to `run.txt`. Missing that status means the files may be
partial, even if some rows look reasonable.

## Cases and model

All cases have strike 100 and maturity one year, without dividends.

| Case | Spot | Rate | Volatility | Type |
| --- | --- | --- | --- | --- |
| `atm-put` | 100 | 0.05 | 0.20 | Put |
| `itm-put` | 80 | 0.05 | 0.20 | Put |
| `otm-put` | 120 | 0.05 | 0.20 | Put |
| `low-vol-put` | 100 | 0.05 | 0.03 | Put |
| `negative-rate-put` | 100 | -0.03 | 0.20 | Put |
| `negative-rate-call` | 110 | -0.03 | 0.20 | Call |
| `positive-rate-call` | 100 | 0.05 | 0.20 | Call |

The positive-rate non-dividend call is an exercise-policy diagnostic: optimal
early exercise provides no premium in this model. A fitted policy can still
exercise badly and lose value. Negative-rate calls do not have that same
no-early-exercise guarantee.

## What changes in each experiment?

| Setting | Quick | Full |
| --- | --- | --- |
| Baseline training paths | 8192 | 65536 |
| Training-size sweep | 2048, 8192 | 4096, 16384, 65536 |
| Basis degrees | 1, 2 | 0, 1, 2, 3 |
| Exercise intervals | 0, 2, 8, 32 | 0, 1, 2, 4, 8, 16, 32, 64 |
| Tree steps | 256, 512, 1024 | 512, 1024, 2048 |
| Independent replicas per configuration | 3 | 8 |
| Valuation payoff count | 16384 | 262144 |

Training is unpaired. Valuation uses antithetics, so the observation count is half
the valuation payoff count. The baseline degree is two and the baseline schedule
uses eight intervals. Each sweep varies one setting around that baseline.

The `seeds` experiment repeats the baseline configuration to make training-seed
variation easy to inspect. Other configurations also use independent replicas.
Quick mode is a wiring check, not evidence for selecting production defaults.
Even the full replica count is modest for estimating a distribution's tails.

## Exercise-grid conventions

Every contract uses a 64-step denominator for physical dates. Zero intervals
means maturity-only exercise. For a positive interval count k, exercise is allowed
at 0, T/k, ..., (k-1)T/k and maturity. Thus k=1 permits immediate exercise or expiry;
it is not the European schedule. Positive schedules are nested as k increases.

The baseline eight-interval schedule differs from the Phase 5 demo's ten-interval
schedule. Do not expect those two prices to match exactly.

For each schedule, tree grids multiply date indices by the same integer factor.
This refines the CRR lattice without changing the Bermudan exercise dates.
Every policy row uses the finest listed tree grid for its reference. `trees.csv`
retains the coarser grids to show discretization sensitivity.

At a fixed tree resolution, optimal Bermudan values obey exercise-set inclusion
and lie between the European and American tree values. Retrained finite-sample
policies need not improve monotonically as dates or basis terms are added.
Tree prices themselves need not converge monotonically when the lattice changes.
A dense Bermudan grid is still not a continuous-time American solution.

## Seeds and matched policies

For scenario index j, zero-based in the table above, replica r uses:

```text
training_seed = seed_base + 100000*j + 2*r
valuation_seed = training_seed + 1
```

The program checks for seed-allocation overflow. Within one configuration,
replicas use different training and valuation seeds. The same configuration uses
the same seeds in quick/full overlap or another run with the same seed base.
Re-running a command does not create new independent statistical evidence.

Configurations within a study deliberately reuse replica seed pairs. This helps
comparison, but their results are correlated. Some baseline configurations also
appear under more than one study label. Do not pool those duplicate observations
as independent replicas.

Changing exercise dates changes the normal-to-time-increment mapping. Equal
seeds across schedules are not a Brownian-bridge coupling of the same continuous
path. This experiment does not implement such a coupling.

With `both`, training happens once per replica. CPU and GPU then evaluate that
same frozen policy with the same valuation seed argument. Their generator mappings
differ, so compare statistically. The policy is not fitted separately per backend.

## Output files

`policies.csv` has one row per replica and requested backend. It records training
and valuation seeds/counts, degree, exercise intervals, observation count, price,
conditional SE, finest aligned tree reference, signed policy-minus-tree difference,
disabled-rule count, degree reductions, in-sample training diagnostic and timings.

`summary.csv` groups replicas by case, study, backend and configuration:

| Column | Meaning |
| --- | --- |
| `mean_price` | Average independently valued policy estimate |
| `between_run_sd` | Sample SD across replica price estimates |
| `mean_price_se` | Between-run SD divided by sqrt(replica count) |
| `rms_conditional_se` | sqrt(mean of squared conditional SEs) |
| `noise_adjusted_policy_sd` | Clipped variance-subtraction diagnostic below |
| `tree_bermudan` | Finest aligned CRR reference |
| `mean_minus_tree` | Signed difference, not a z-score |
| `mean_training_ms` | Mean CPU training time |
| `mean_kernel_ms` | Mean GPU kernel interval, zero for CPU |
| `mean_total_ms` | Mean valuation call time, excluding training |

`trees.csv` records European, Bermudan and American tree values for each schedule
and resolution. Its refinement delta is the current minus previous Bermudan
reference on the same physical schedule. The first delta is empty because there
is no preceding grid; it is not an error or a missing portfolio estimate.

`run.txt` records profile, seed base, worker request, compiler, scenario parameters
and applicable GPU/runtime/driver information. Preserve build flags and machine
information and the Git revision separately when making performance claims.

## Reading the uncertainty correctly

For replica r, let P_hat_r estimate the value of its fitted policy and e_r be its
conditional valuation SE. Across independent training/evaluation replicas,

$$
\operatorname{Var}(\widehat P)
=
\operatorname{Var}(P_{policy})
+
E[\operatorname{Var}(\widehat P\mid policy)].
$$

The summary estimates the first component descriptively using

$$
s_{policy}=\sqrt{\max(0,s_{between}^2-\operatorname{mean}(e_r^2))}.
$$

This subtracts estimated valuation noise from the observed across-run variance.
It is noisy, and clipping at zero introduces bias. Zero does not establish that
training variability is absent. It is not a confidence bound or a measure of bias
relative to the optimal policy.

`mean_price_se` describes variability of the repeated training-and-valuation
workflow's mean. It does not turn the result into an estimate of optimal exercise
without policy error. Conditional SE covers one frozen policy's sampling noise.
Neither quantity includes tree error or the American exercise-grid gap.

A valid stopping policy's expected value is no greater than the optimal Bermudan
value. A finite sample can exceed that value through noise; a finite tree also
has approximation error. Therefore no policy-versus-tree difference is presented
as a pure statistical correctness z-score.

## Timing and selecting defaults

These are instrumented single valuation calls, not a warmed repeated performance
benchmark. Allocation growth, first-use effects and execution order can affect
comparisons. One retained GPU workspace is reused across calls. Its construction
is excluded from valuation timing, while allocation growth inside a call is
included. CPU training is timed separately and shared across the two backend rows.

Use the existing benchmark tools for performance claims. Use this study primarily
to understand numerical sensitivity and whether a proposed default loses material
exercise value.

Inspect training size, basis degree, exercise-grid and tree-grid sensitivity
together. If a configuration looks best, confirm it with fresh seed ranges before
selecting it as a default. Choosing the largest measured value on the same
valuation sample can introduce selection bias. Disjoint seed bases such as
90000000 and 92000000 provide separate follow-up batches for these presets.

No default pricing parameter is changed automatically by a study result.

## Optional dual-bound extension

Policy-versus-tree differences are numerical diagnostics, not primal-dual gaps.
A future martingale-dual implementation could assess policy quality where a tree
reference is impractical. It would reuse parts of the policy infrastructure but
requires a separately validated bound construction and sampling uncertainty.
See [Primal-dual bounds](08-early_exercise.md#optional-future-primal-dual-bounds).
It is an optional later extension, not an implemented Phase 6 feature or a
replacement for the Phase 7 obstacle-PDE reference.

## Validation and Phase 7 boundary

```bash
./build.sh test -R 'Study|Tree|Bermudan'
./build.sh --cpu test -R 'Study|Tree|Bermudan'
```

Unit tests check the variance decomposition summary against known samples,
invalid results, nested schedules and physical-date preservation. CTest also runs
a quick CPU integration study and, in CUDA builds, a quick `both` study. When
Python 3 is available, these tests independently parse the CSVs, recompute summary
statistics and check seed allocation, matched-policy metadata and CLI failures.
Without Python they run the study as an execution smoke test. Successful
completion checks execution and output production; it does not certify policy
optimality or monotonic MC convergence.

The existing CUDA sanitizer runner still checks the underlying pricing kernels.
For an additional check of the study's GPU calls:

```bash
/usr/local/cuda-12.6/bin/compute-sanitizer \
  --tool memcheck --error-exitcode 1 \
  ./build-cuda126/exercise_study quick both atm-put 2
```

Dual bounds, GPU regression and early-exercise Greeks remain future work.
Phase 7 adds the independent obstacle-PDE reference; the finest tree here remains
a numerical approximation.

See [Early exercise](08-early_exercise.md) for policy mathematics and
[Validation](11-validation.md) for the existing sanitizer workflow.

## Phase 7 reference is available

The [American obstacle PDE](10-pde.md) adds an independent solver, with explicit
space/time/domain refinement and a CPU PSOR cross-check. Phase 6 remains the
Bermudan policy study; its finest tree is still an approximation. A Bermudan
reference and an American PDE target different exercise sets. Dual bounds and
early-exercise Greeks remain future work.
