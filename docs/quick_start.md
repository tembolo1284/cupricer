# Quick start

## Default CUDA build

The root `build.sh` defaults to CUDA 12.6, GCC 11, and architecture `89-real`.
It reuses `build-cuda126`, matching the validated WSL setup.

```bash
chmod +x build.sh

./build.sh build
./build.sh test
./build.sh run
./build.sh run pricer
```

The commands have separate responsibilities:

| Command | Behavior |
| --- | --- |
| `configure` | Configure CMake without compiling |
| `build` | Configure and compile |
| `run` | Run an existing executable |
| `test` | Run existing tests through CTest |
| `benchmark` | Run the existing path benchmark |
| `clean` | Remove compiled outputs while retaining configuration |
| `help` | Show commands, profiles, and environment overrides |

Run, test, and benchmark do not rebuild automatically.

Run defaults to `path_demo` for CUDA and `path_benchmark` for CPU-only mode.
The script also works when invoked from outside the repository.

To build, test, and launch in sequence:

```bash
./build.sh build &&
./build.sh test &&
./build.sh run
```

A failure stops the sequence.

## Build profiles

```bash
./build.sh --cuda126 build
./build.sh --cpu build
./build.sh --system build
```

| Profile | Directory | Toolchain |
| --- | --- | --- |
| `--cuda126` | `build-cuda126` | CUDA 12.6, GCC 11, architecture 89 |
| `--cpu` | `build-cpu` | Default C++ compiler, no CUDA |
| `--system` | `build-system` | Default CUDA toolkit and compilers |

`--cuda126` is the default.

The system profile can reproduce a driver/runtime mismatch if the selected
toolkit is too new for the installed driver. The pinned profile remains
appropriate for the current WSL machine.

Options such as `--cpu` and `--debug` go before the command.

## Debug builds

```bash
./build.sh --debug build
./build.sh --debug test
./build.sh --debug run

./build.sh --cpu --debug build
./build.sh --cpu --debug test
```

Debug builds add `-debug` to the selected build directory.

Supply the same profile and debug options when running, testing, or
cleaning that build. Use Release builds for performance measurements.

## Executables

```bash
./build.sh run demo
./build.sh run pricer
./build.sh run benchmark 100000 32 4 5
./build.sh run reductions 1000000 5
```

| Target | Executable | Purpose |
| --- | --- | --- |
| `demo` | `path_demo` | Product examples and analytical references |
| `pricer` | `mc_pricer` | European antithetic pricing example |
| `benchmark` | `path_benchmark` | CPU and GPU path-pricing comparisons |
| `reductions` | `mc_benchmark` | Phase 2 pricing and reduction comparisons |

CPU-only mode provides the path benchmark.

## Configuration and cleanup

```bash
./build.sh configure
QMC_JOBS=8 ./build.sh build

./build.sh clean
./build.sh --cpu clean

./build.sh help
```

Clean uses the CMake clean target. It retains the cache, downloaded
dependencies, and configuration. Rebuild with the build command afterward.

Additional CMake options can follow configure or build:

```bash
./build.sh --cpu configure -DBUILD_TESTING=OFF
./build.sh --cpu build -DBUILD_TESTING=ON
```

The script prefers Ninja for new directories and honors an existing
generator. If Ninja is unavailable, CMake selects its default generator.

Compiler/toolkit changes require a fresh build directory. Use CMake
directly with a new directory for custom toolchain changes. Environment
overrides are listed by `./build.sh help`.

The first configure fetches Random123 and GoogleTest at pinned commits.
Existing local checkouts can be supplied through
`FETCHCONTENT_SOURCE_DIR_RANDOM123` and
`FETCHCONTENT_SOURCE_DIR_GOOGLETEST`.

## Benchmarks

```bash
./build.sh benchmark 100000 32 4 5 > paths-100k.csv
./build.sh benchmark 1000000 64 0 5 > paths-1m.csv

./build.sh --cpu benchmark 1000000 64 8 5 > paths-cpu.csv

./build.sh run reductions 1000000 5 > reductions-1m.csv
```

Path benchmark arguments are:

1. Payoff count.
2. Number of time steps.
3. CPU worker count, with zero selecting automatically.
4. Timing repetitions.

The benchmark uses calls, double precision, antithetic pairs, and a fixed
seed. Payoff count must be even and at least four.

One warm-up precedes each row. Repeated fixed-seed timings are not
independent statistical experiments.

`gpu-fresh` includes workspace construction, pricing, and destruction.
`gpu-reused` excludes construction and reuses buffers and events.

CPU timing includes allocation, RNG work, worker startup/join, and merging.
Small workloads may be slower with multiple workers.

Phase 2 `mc_benchmark` retains its original serial mt19937 baseline.
Use `path_benchmark` for multicore comparisons.

For monitoring studies, use steps 1, 16, 64, and 256. Changing steps changes
the Asian or discrete-lookback contract. Continuous GBM barriers target
the same contract at every step count.

Compare estimates using standard errors. Reusing a seed across different
step counts does not necessarily create a nested set of Brownian paths.

## Test selection

```bash
./build.sh test
./build.sh test -R PathGPU

./build.sh --cpu test
./build.sh --cpu test -R PathCPU
```

CTest arguments are forwarded unchanged.

With testing enabled, a CUDA build registers 28 tests. A CPU-only build
registers the nine CPU path tests.

## GPU diagnostics

```bash
compute-sanitizer --tool memcheck ./build-cuda126/test_paths_gpu
compute-sanitizer --tool racecheck ./build-cuda126/test_paths_gpu
compute-sanitizer --tool synccheck ./build-cuda126/test_paths_gpu

nsys profile --trace=cuda --output=paths ./build-cuda126/path_demo
ncu --set full --launch-count 1 ./build-cuda126/path_demo
```

Use ordinary runs for timing because profiling changes execution costs.

Runtime error 35 indicates a driver/runtime mismatch. In WSL, the GPU
driver comes from Windows. Install toolkit packages rather than Linux
display drivers.

The kernels retain `__launch_bounds__(1024)` to accommodate the supported
maximum block size. This influences register allocation and may introduce
spills, so it is also a performance consideration.
