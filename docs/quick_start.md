# Quick start

## CUDA 12.6 on the current WSL machine

```bash
cmake -S . -B build-cuda126 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_ARCHITECTURES=89-real

cmake --build build-cuda126 -j
ctest --test-dir build-cuda126 --output-on-failure
./build-cuda126/path_demo
```

Toolkit/compiler settings are cached per build directory.
Use a new directory when changing compilers.

Architecture 89 targets Ada.
Choose the appropriate architecture and a supported toolkit/host compiler
on other machines.

## CPU-only build

```bash
cmake -S . -B build-cpu -G Ninja \
  -DQMC_ENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
./build-cpu/path_benchmark 100000 32 4 5
```

Random123 and GoogleTest are fetched at pinned commits.
To use local checkouts, set `FETCHCONTENT_SOURCE_DIR_RANDOM123` and
`FETCHCONTENT_SOURCE_DIR_GOOGLETEST`.

## Benchmarks

```bash
./build-cuda126/path_benchmark 100000 32 4 5 > paths-100k.csv
./build-cuda126/path_benchmark 1000000 64 0 5 > paths-1m.csv
./build-cuda126/mc_benchmark 1000000 5 > reductions-1m.csv
```

`path_benchmark` arguments are:

1. Payoff count.
2. Number of steps.
3. CPU workers, with zero selecting automatically.
4. Repetitions.

It uses calls, double precision, antithetic pairs, and a fixed seed.
Payoff count must be even and at least four.

One warm-up precedes each row.
Repeated fixed-seed timings are not independent statistical experiments.
Use odd repeat counts such as five or seven.

`gpu-fresh` includes workspace construction, pricing, and destruction.
`gpu-reused` excludes construction and reuses buffers and events.

CPU timing includes allocation, RNG work, worker startup/join, and merging.
Small workloads may be slower with multiple workers.

Phase 2 `mc_benchmark` keeps its original serial mt19937 baseline.
Use `path_benchmark` for multicore comparisons.

For monitoring studies, rerun with steps 1, 16, 64, and 256.
For Asians and discrete lookbacks, changing steps changes the contractual
monitoring schedule.

For continuous GBM barriers, the bridge estimator targets the same
contract at every step count.
Compare estimates using standard errors, not identical-seed price
differences alone.

## GPU diagnostics

```bash
compute-sanitizer --tool memcheck ./build-cuda126/test_paths_gpu
compute-sanitizer --tool racecheck ./build-cuda126/test_paths_gpu
compute-sanitizer --tool synccheck ./build-cuda126/test_paths_gpu

nsys profile --trace=cuda --output=paths ./build-cuda126/path_demo
ncu --set full --launch-count 1 ./build-cuda126/path_demo
```

Use ordinary runs for timing; profiling changes execution costs.

Runtime error 35 indicates a driver/runtime mismatch.
In WSL, the GPU driver comes from Windows.
Install toolkit packages, not Linux display drivers.

The 1024-thread launch bounds are retained to prevent the Phase 2
register-resource failure from recurring.
