# Quick start

## Build and test

```bash
nvcc --version
cmake --version
nvidia-smi

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

ctest --test-dir build --output-on-failure
./build/mc_pricer
```

Use a C++20 host compiler supported by your CUDA Toolkit.
Select compilers on a fresh build directory if necessary:

```bash
cmake -S . -B build-gcc -G Ninja \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CUDA_HOST_COMPILER=g++
```

The default architecture is `native`.
Override it explicitly when cross-compiling, for example:

```bash
cmake -S . -B build-ada -G Ninja \
  -DCMAKE_CUDA_ARCHITECTURES=89
```

Architecture 89 targets Ada GPUs.
The target GPU must be supported by the installed toolkit.

## Benchmarks

```bash
./build/mc_benchmark 1000000 5 > benchmark.csv
./build/mc_benchmark 4000000 5 > benchmark-4m.csv
```

Arguments are:

1. An even payoff count from 4 through 16000000.
2. A repetition count from 1 through 100.

Defaults are 1000000 and 5.
Start with a small run to catch build or runtime problems:

```bash
./build/mc_benchmark 10000 1
```

The first CSV table covers pricing.
The second covers standalone reductions.

Compare total time at similar accuracy.
Examine price, standard error, z score, and the efficiency proxy alongside
throughput.

The same fixed seed is reused for timing, so repetitions are not independent
statistical experiments. Do not treat float results as validated merely
because they are fast.

The CPU baseline is currently serial.
A multicore CPU version is planned as a Phase 2 follow-up.

## Memory and synchronization checks

```bash
compute-sanitizer --tool memcheck \
  ./build/test_european --gtest_filter='Phase2.*'

compute-sanitizer --tool racecheck \
  ./build/test_european --gtest_filter='Phase2.SmallAndPartialBlocks'

compute-sanitizer --tool synccheck \
  ./build/test_european --gtest_filter='Phase2.SmallAndPartialBlocks'

compute-sanitizer --tool memcheck \
  ./build/mc_benchmark 10000 1
```

## Profiling

```bash
nsys profile --trace=cuda --output=cupricer \
  ./build/mc_benchmark 1000000 1

ncu --set full --launch-count 1 ./build/mc_pricer
```

Profiler overhead changes timings.
Use ordinary benchmark runs for reported times.

Inspect register usage, achieved occupancy, memory traffic, and compute
utilization before changing block sizes or adding buffers.
Pricing keeps per-path values in registers, so a path array is not needed
merely to demonstrate coalescing.

If `nvcc` or GPU discovery fails, fix the toolkit/driver configuration first.
GoogleTest needs network access on the first configure.
Use `-DBUILD_TESTING=OFF` only when deliberately building without tests.
