#!/usr/bin/env python3
"""Attach the pasted Phase 8 source files to this checkout and update its docs."""
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    required=['include/qmc/dual.hpp','include/qmc/detail/dual_sample.hpp','src/dual.cpp',
              'src/dual.cu','benchmarks/dual_demo.cpp','tests/test_dual_cpu.cpp',
              'tests/test_dual_gpu.cpp','tests/check_dual_demo.py','cmake/Phase8.cmake',
              'docs/14-primal_dual.md','scripts/plot_dual.py']
    for name in required:
        if not (ROOT/name).is_file():raise SystemExit('Copy this file first: '+name)
    changes={}
    def edit(name,fn):
        path=ROOT/name;old=path.read_text();new=fn(changes.get(path,old)).rstrip()+'\n'
        if new!=old:changes[path]=new
    def once(s,old,new):
        if new in s:return s
        if s.count(old)!=1:raise RuntimeError('Expected one occurrence: '+old)
        return s.replace(old,new,1)
    def append(s,text):
        return s if text.strip() in s else s.rstrip()+'\n\n'+text.strip()+'\n'
    def section(s,old_heading,new_heading,body):
        if old_heading not in s and new_heading in s:old_heading=new_heading
        pattern=r'^'+re.escape(old_heading)+r'\n.*?(?=^## |\Z)'
        text,count=re.subn(pattern,lambda _:new_heading+'\n\n'+body.strip()+'\n\n',s,flags=re.M|re.S)
        if count!=1:raise RuntimeError('Missing documentation section: '+old_heading)
        return text
    edit('CMakeLists.txt',lambda s:append(s.replace('VERSION 0.7.0','VERSION 0.8.0'),
                                         'include(cmake/Phase8.cmake)'))
    def build(s):
        if 'bounds [ARGS...]' not in s:
            s,count=re.subn(r'(^  pde \[ARGS\.\.\.\].*$)',
                lambda m:m[0]+'\n  bounds [ARGS...]           Run Bermudan primal-dual bounds; does not build',s,flags=re.M)
            if count!=1:raise RuntimeError('Missing pde help entry')
        s=once(s,'  pde          pde_demo (CPU and CUDA)',
               '  pde          pde_demo (CPU and CUDA)\n  bounds       dual_demo (CPU and CUDA)')
        s=once(s,'        pde) executable=pde_demo ;;',
               '        pde) executable=pde_demo ;;\n        bounds) executable=dual_demo ;;')
        s=once(s,'          "$target" != pde ]]; then',
               '          "$target" != pde &&\n          "$target" != bounds ]]; then')
        s=s.replace('study, and pde targets.','study, pde, and bounds targets.')
        s=once(s,'    test)\n        run_tests',
               '    bounds)\n        run_target bounds "$@"\n        ;;\n    test)\n        run_tests')
        s=once(s,'        risk)\n            executables=',
               '        dual)\n            executables=(test_dual_gpu)\n            ;;\n        risk)\n            executables=')
        s=once(s,'                test_pde_gpu\n','                test_pde_gpu\n                test_dual_gpu\n')
        s=once(s,'            sanitize pde\n','            sanitize pde\n            sanitize dual\n')
        s=s.replace('pde, risk, bermudan, paths, european, all.','pde, dual, risk, bermudan, paths, european, all.')
        s=s.replace('then sanitize PDE in CUDA builds','then sanitize PDE and dual in CUDA builds')
        s=s.replace('plus all four tools on the PDE GPU tests.','plus all four tools on the PDE and dual GPU tests.')
        return s
    edit('build.sh',build)
    edit('.gitignore',lambda s:append(s,'# Generated primal-dual charts and studies\ndual-study-*/'))
    edit('README.md',lambda s:section(s,'## What comes next','## What comes next',
        'Phase 8 adds Bermudan primal-dual estimates with nested conditional sampling,\n'
        'a stopped-martingale lower control and covariance-aware gap uncertainty.\n'
        'Read [Primal-dual bounds](docs/14-primal_dual.md) for the construction and\n'
        'target validation status. C ABI/ferrumquant integration is next; forward\n'
        'pricing foundations and SABR follow. See [Next steps](docs/13-next_steps.md).'))
    edit('docs/13-next_steps.md',lambda s:section(s,'## Phase 8: Bermudan primal-dual bounds',
        '## Phase 8: Bermudan primal-dual bounds',
        'CPU and CUDA implementations now use a frozen policy and a sampled\n'
        'martingale dual on the same exercise schedule, with paired endpoint/gap\n'
        'statistics and a stopped-martingale lower control. Tests and local numerical\n'
        'studies accompany the implementation. Target CUDA 12.6 execution and device\n'
        'sanitizers remain pending. See [Primal-dual bounds](14-primal_dual.md).\n\n'
        'Keep training/outer/inner streams separated. Finite endpoints need uncertainty;\n'
        'a Bermudan upper bound does not bound continuous American exercise.'))
    edit('docs/08-early_exercise.md',lambda s:section(s,'## Optional future primal-dual bounds',
        '## Primal-dual bounds',
        'Phase 8 adds a Rogers-type martingale dual with fresh one-step conditional\n'
        'samples and an analytical terminal conditional payoff. The raw fitted-policy\n'
        'estimate is retained; a stopped-martingale control supplies the primary\n'
        'lower estimate. Its expectation equals the policy value. Upper expectations\n'
        'bound the optimal value for exactly the same Bermudan dates.\n\n'
        'Finite MC endpoints need statistical uncertainty. The paired gap includes\n'
        'covariance and combines policy loss, dual slack and finite-inner noise.\n'
        'It does not certify the American exercise-grid limit. See\n'
        '[Primal-dual bounds](14-primal_dual.md) for the proof and validation status.'))
    edit('docs/09-convergence.md',lambda s:section(s,'## Optional dual-bound extension',
        '## Primal-dual extension',
        'Policy/tree differences remain numerical diagnostics. Phase 8 separately\n'
        'implements martingale dual estimates on a specified Bermudan schedule, with\n'
        'endpoint and gap uncertainty. Inner-budget studies are distinct from policy\n'
        'training and exercise-date studies. See [Primal-dual bounds](14-primal_dual.md).'))
    edit('docs/11-validation.md',lambda s:section(s,'## Bound terminology','## Bound terminology',
        'A fixed admissible policy has expected discounted payoff below the optimal\n'
        'Bermudan value. A valid martingale dual expectation supplies an upper bound.\n'
        'Phase 8 estimates both with a stopped-martingale lower control and paired\n'
        'gap statistics. Its confidence envelope is an approximate conditional CLT\n'
        'statement, not a deterministic finite-sample guarantee. See\n'
        '[Primal-dual bounds](14-primal_dual.md).'))
    additions={
        'docs/01-quick_start.md':'''## Bermudan bounds

```bash
./build.sh build -DBUILD_TESTING=ON
./build.sh test -R Dual
./build.sh bounds 8192 64 4 3 both > bounds.csv 2> bounds-notes.txt
./build.sh sanitize dual
```

Arguments are outer observations, even inner evaluations, workers, replicas,
backend and optional seed base. CPU-only builds use cpu as the backend.
See [Primal-dual bounds](14-primal_dual.md) for estimates, seeds and confidence.
''',
        'docs/06-architecture.md':'''## Phase 8 bounds engine

qmc/dual.hpp exposes CPU valuation and a retained CUDA DualWorkspace.
detail/dual_sample.hpp shares the policy surrogate and centered increments.
CPU uses fixed 64-observation chunks; CUDA uses 128-thread blocks, independent
per-observation/date streams and ordered host merging. Five statistics records
track raw payoff, controlled lower, upper, paired gap and terminal martingale.
See [Primal-dual bounds](14-primal_dual.md) for filtration and uncertainty details.
''',
        'docs/11-validation.md':'''## Phase 8 validation

Tests cover analytical terminal bounds, raw policy replay, conditional centering,
deterministic bad policies, aligned references, negative rates, worker invariance,
paired covariance and invalid budgets/seeds. GPU tests cover statistical backend
comparison, geometry, partial blocks and workspace reuse. An optional Python CLI
check independently parses metadata and checks output relationships.

```bash
./build.sh test -R Dual
./build.sh sanitize dual
./build.sh check
```

check now sanitizes both PDE and dual suites after the full CTest run.
Target execution of the new dual suite remains pending. Local compile/link or
host sanitizer passes do not substitute for those device checks. See
[Primal-dual bounds](14-primal_dual.md) for the model and statistical limitations.
''',
    }
    for name,text in additions.items():edit(name,lambda s,text=text:append(s,text))
    for path in (ROOT/'docs').glob('*.md'):
        s=changes.get(path,path.read_text())
        s=s.replace('#optional-future-primal-dual-bounds','#primal-dual-bounds')
        s=s.replace('Bermudan Greeks, dual bounds and GPU policy training are not implemented.',
                    'Bermudan Greeks and GPU policy training are not implemented. Phase 8 adds dual bounds.')
        s=s.replace('The martingale dual upper bound remains a separate future extension.',
                    'The martingale dual is implemented separately in [Phase 8](14-primal_dual.md).')
        s=s.replace('features, dual bounds and GPU training remain future work;',
                    'features and GPU training remain future work;')
        s=s.replace('Dual bounds, GPU regression and early-exercise Greeks remain future work.',
                    'GPU regression and early-exercise Greeks remain future work. Phase 8 adds dual bounds.')
        s=s.replace('Dual bounds and\nearly-exercise Greeks remain future work.',
                    'Phase 8 adds dual bounds; early-exercise Greeks remain future work.')
        s=s.replace('Phase 8 can add valid martingale dual bounds.',
                    'Phase 8 adds [martingale dual bounds](14-primal_dual.md).')
        s=s.replace('The first command builds, runs the full test suite and applies all four device\ntools to the PDE GPU tests.',
                    'The first command builds, runs the full test suite and applies four device\ntools to the PDE and dual GPU tests.')
        if s!=path.read_text():changes[path]=s.rstrip()+'\n'
    for path,text in changes.items():
        path.write_text(text);print('Updated',path.relative_to(ROOT))
    print('Phase 8 integrated. No commit or push performed. Run ./build.sh check.')


if __name__=='__main__':
    main()
