#!/usr/bin/env python3
"""Integrate Phase 7 with existing build commands and documentation."""

import argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    changes={}

    def edit(name,fn):
        p=ROOT/name
        old=p.read_text()
        new=fn(old)
        if new!=old:
            changes[p]=new

    def once(s,old,new):
        if new in s:
            return s
        if s.count(old)!=1:
            raise RuntimeError(
                f'Expected one occurrence of {old!r}'
            )
        return s.replace(old,new,1)

    def append(s,section):
        if section.strip() in s:
            return s
        return s.rstrip()+'\n\n'+section.strip()+'\n'

    edit(
        'CMakeLists.txt',
        lambda s:append(
            s.replace('VERSION 0.6.1','VERSION 0.7.0'),
            'include(cmake/Phase7.cmake)'
        )
    )

    def build(s):
        s=once(
            s,
            '  timing [ARGS...]          Run GPU clock diagnostics; does not build',
            '  timing [ARGS...]          Run GPU clock diagnostics; does not build\n'
            '  pde [ARGS...]             Run the American PDE demo; does not build'
        )
        s=once(
            s,
            '        timing) executable=timing_probe ;;',
            '        timing) executable=timing_probe ;;\n'
            '        pde) executable=pde_demo ;;'
        )
        s=once(
            s,
            '          "$target" != study ]]; then',
            '          "$target" != study &&\n'
            '          "$target" != pde ]]; then'
        )
        s=s.replace(
            'provides benchmark, risk, bermudan, and study targets.',
            'provides benchmark, risk, bermudan, study, and pde targets.'
        )
        s=once(
            s,
            '    timing)\n        run_target timing "$@"\n        ;;',
            '    timing)\n        run_target timing "$@"\n        ;;\n'
            '    pde)\n        run_target pde "$@"\n        ;;'
        )
        return s

    edit('build.sh',build)

    sections={
        'README.md':'''## Phase 7: American obstacle PDE

European and American vanilla PDE pricing is implemented with Rannacher startup,
Crank-Nicolson stepping, CPU Thomas/Ikonen-Toivanen splitting, an independent CPU
PSOR cross-check, and batched cuSPARSE CUDA solves. Read [PDE pricing](docs/pde.md)
for assumptions, convergence experiments and target validation commands.
GPU execution of this new phase remains pending; earlier GPU passes do not cover it.
''',
        'docs/architecture.md':'''## Phase 7 PDE engine

`qmc/pde.hpp` exposes CPU scalar/batch pricing and a retained `PdeWorkspace`.
`detail/pde_math.hpp` shares grid coefficients and boundary formulas, while
`src/pde.cpp` uses Thomas and PSOR and `src/pde.cu` uses cuSPARSE batched solves.
`cmake/Phase7.cmake` attaches these sources, tests and the demo to existing targets.
The CPU batch is serial. CUDA batches complete independent PDE systems sharing
space/time counts, with separate model parameters, exercise styles and domains.
See [PDE pricing](pde.md) for obstacle updates, ownership, residuals and limitations.
''',
        'docs/quick_start.md':'''## American PDE demo

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Pde
./build.sh pde 256 512 16 > pde.csv 2> pde-notes.txt
./build.sh --cpu pde 256 512 16 > pde-cpu.csv 2> pde-cpu-notes.txt
```

Arguments are space intervals, full time steps and batch size. Build the CPU
profile first if using it. The demo prints European/American comparisons, a CPU
PSOR check and independent Bermudan-policy diagnostics. CUDA builds also report
a warmed, reused-workspace GPU batch. See [PDE pricing](pde.md) for refinement
commands and the meaning of device versus total time. Run/test do not rebuild.
''',
        'docs/validation.md':'''## Phase 7 PDE checks

The preceding shared-clock follow-up passed all target tests, both grid probes
and price/SE repeatability. Corrected totals accommodated every measured kernel
interval. The separate steady-clock rate discrepancy remains observable.

New PDE tests cover Black-Scholes refinement, American trees, grid obstacles,
PSOR residuals and nonconvergence, separate time/domain refinement, negative
rates, deterministic cases, malformed inputs and independent policy comparisons.
GPU differential tests cover mixed batches, non-power-of-two systems, tiny
systems and workspace grow/shrink reuse. Target GPU execution is still pending.

```bash
./build.sh test -R Pde
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool initcheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
compute-sanitizer --tool synccheck --error-exitcode 1 ./build-cuda126/test_pde_gpu
```

The existing validation runner does not yet select the PDE suite for its focused
sanitizer passes; use these explicit commands. PDE residuals are numerical
consistency diagnostics, not MC standard errors or certified price error bounds.
See [PDE pricing](pde.md) for scopes, tolerances and convergence limitations.
''',
        'docs/early_exercise.md':'''## American PDE reference

Phase 7 adds a separate American obstacle solver and CPU PSOR cross-check.
It prices continuous exercise in the limiting PDE problem, with finite space,
time, domain and splitting errors. The fitted Bermudan policy still acts on its
specified dates. A PDE/policy difference therefore combines exercise-schedule,
policy and numerical effects. See [PDE pricing](pde.md).
The martingale dual upper bound remains a separate future extension.
''',
        'docs/convergence.md':'''## Phase 7 reference is available

The [American obstacle PDE](pde.md) adds an independent solver, with explicit
space/time/domain refinement and a CPU PSOR cross-check. Phase 6 remains the
Bermudan policy study; its finest tree is still an approximation. A Bermudan
reference and an American PDE target different exercise sets. Dual bounds and
early-exercise Greeks remain future work.
''',
    }

    for name,section in sections.items():
        edit(
            name,
            lambda s,section=section:append(s,section)
        )

    replacements={
        'README.md':[
            (
                '7. American obstacle-PDE reference. Planned: Crank-Nicolson with cuSPARSE\n'
                '   tridiagonal solves or cyclic reduction, obstacle treatment and convergence\n'
                '   checks against trees and independent policy valuation.',
                '7. American obstacle-PDE reference. Implemented: Crank-Nicolson with\n'
                '   Rannacher startup, IT splitting, CPU PSOR and batched cuSPARSE solves.\n'
                '   Target GPU execution and sanitizer checks remain pending.'
            ),
            (
                'diagnostic probe, pending target execution.',
                'diagnostic probe. The shared-clock follow-up passed target checks.'
            ),
            (
                'Target validation of this timer\n'
                'change is pending; earlier validation results refer to the preceding revision.',
                'The shared-clock follow-up passed the target CUDA 12.6 tests and both probe grids.'
            )
        ],
        'docs/architecture.md':[
            (
                'The American obstacle-PDE reference is reserved for Phase 7.',
                'The American obstacle-PDE reference is documented in [PDE pricing](pde.md).'
            ),
            (
                'future obstacle-PDE validation',
                'separate obstacle-PDE validation'
            )
        ],
        'docs/quick_start.md':[
            (
                'The American obstacle-PDE implementation is reserved for Phase 7.',
                'The Phase 7 American obstacle-PDE demo is documented below.'
            )
        ],
        'docs/validation.md':[
            (
                'The Phase 7 obstacle-PDE implementation has not started.',
                'Phase 7 adds the separate obstacle-PDE suite documented below.'
            ),
            (
                'Its target GPU execution remains to be checked.',
                'The original timing probe passed target execution checks.'
            ),
            (
                "The timer migration's GPU execution remains pending.",
                'The shared-clock migration passed the target execution checks.'
            )
        ],
        'docs/early_exercise.md':[
            (
                'Phase 7 will add the independent American obstacle-PDE reference.',
                'Phase 7 adds the independent American obstacle-PDE reference.'
            )
        ],
        'docs/convergence.md':[
            (
                'reserved for Phase 7.',
                'implemented separately in Phase 7; see [PDE pricing](pde.md).'
            ),
            (
                'The American obstacle-PDE reference, dual bounds, GPU regression and early-exercise\n'
                'Greeks remain future work. Phase 7 will add the planned independent obstacle-PDE\n'
                'reference rather than treating the finest tree here as an exact solution.',
                'Dual bounds, GPU regression and early-exercise Greeks remain future work.\n'
                'Phase 7 adds the independent obstacle-PDE reference; the finest tree here remains\n'
                'a numerical approximation.'
            )
        ],
        'docs/timing.md':[
            (
                'The PDE implementation remains reserved for Phase 7.',
                'The PDE implementation is documented separately in [PDE pricing](pde.md).'
            ),
            (
                'The shared-clock migration still needs the target CUDA 12.6 run. Return all five\n'
                'files from both new probe directories. Check reported total against the selected\n'
                'wrapper, kernel against raw and outer events, and fixed-policy repeatability.\n'
                'A fresh full study can then investigate the earlier temporal slowdown.',
                'The shared-clock follow-up passed the target CUDA 12.6 test suite. Both new\n'
                'probe grids retained exact price/SE repeatability, and every measured kernel\n'
                'interval fit inside its corrected host total. Selected-wrapper discrepancy\n'
                'counters were zero. The steady-clock rate disagreement remains visible by design.\n'
                'A fresh full study can separately investigate the earlier temporal slowdown.'
            )
        ],
    }

    replacements['README.md'].append((
        "arithmetic with double statistics, its serial `std::mt19937_64` baseline,\n"
        "and CUB/Thrust benchmarks.",
        "arithmetic with double statistics and CUB/Thrust benchmarks.\n"
        "See [Financial mathematics](docs/financial_math.md) for RNG choices."
    ))

    replacements['docs/compute_model.md']=[
        (
            "The Phase 2 benchmark retains its serial Mersenne Twister baseline.\n",
            ""
        ),
        (
            "CPU path/risk and Bermudan simulation use Random123 Philox with the seed as key and observation/draw\n"
            "indices in the counter. Box-Muller transforms open-interval uniforms into normals.",
            "CPU path/risk and Bermudan simulation use Random123 Philox with the seed as\n"
            "key and observation/draw indices in the counter. Box-Muller transforms\n"
            "open-interval uniforms into normals."
        ),
        (
            "E[X squared] minus\nE[X] squared",
            "$E[X^2]-(E[X])^2$"
        )
    ]

    replacements['docs/financial_math.md']=[
        (
            "E[X^2] minus E[X]^2",
            "$E[X^2]-(E[X])^2$"
        )
    ]

    replacements['docs/quick_start.md'].append((
        "`gpu-reference` forces the generic portfolio kernel. `gpu-batch` uses the\n"
        "optimized European kernel, including a portfolio observation row.\n"
        "`gpu-batch-marginals` and `gpu-individual` compare the same marginal\n"
        "workload. Their portfolio fields are NaN because covariance is not\n"
        "recovered from marginal SEs.\n\n"
        "Compare those two rows for launch batching rather than comparing\n"
        "unequal aggregate workloads.",
        "Compare `gpu-reference` with `gpu-batch`, and `gpu-batch-marginals` with\n"
        "`gpu-individual`, for matched workloads. See [Validation](validation.md#performance-comparison)\n"
        "for the canonical benchmark-label and intentional-NaN explanation."
    ))

    replacements['docs/validation.md'].append((
        "marginal-only rows are intentionally NaN.",
        "marginal-only rows are intentionally NaN: marginal standard errors do not\n"
        "recover the cross-contract covariance needed for portfolio uncertainty."
    ))

    replacements['docs/greeks.md']=[(
        "Compare matched marginal workloads when measuring launch batching alone.",
        "Compare matched marginal workloads when measuring launch batching alone.\n"
        "See [Validation](validation.md#performance-comparison) for benchmark labels and\n"
        "the intentionally unavailable portfolio fields in marginal-only rows."
    )]

    for name,pairs in replacements.items():
        p=ROOT/name
        s=changes.get(p,p.read_text())

        for old,new in pairs:
            if not new or new not in s:
                s=s.replace(old,new)

        if s!=p.read_text():
            changes[p]=s

    for p,s in changes.items():
        print(
            ('Would update ' if args.check else 'Updating ')
            +str(p.relative_to(ROOT))
        )

    if not args.check:
        for p,s in changes.items():
            p.write_text(s)

    print(
        'Phase 7 integration '
        +('checked.' if args.check else 'applied.')
    )


if __name__=='__main__':
    main()
