# Your first NVIDIA CUDA program

This tutorial introduces the CUDA Runtime API through vector addition. Learn the
execution and memory steps first; the pricer replaces the addition with Monte
Carlo work and adds reductions.

The complete program is [examples/cuda_basics.cu](../examples/cuda_basics.cu).
It is a standalone example, not a new CMake target or `build.sh` run target.

## What CUDA adds to C++

The CPU, called the host, runs `main`, prepares inputs and submits work. The NVIDIA
GPU, called the device, executes a kernel across many CUDA threads. In this
example, each thread adds selected elements of two arrays.

A `.cu` file can contain host C++ and device functions. NVIDIA's `nvcc` compiler
handles the CUDA portions and uses a host C++ compiler for host code. The Runtime
API uses `cuda...` names; the lower-level Driver API uses `cu...` names and is not
needed here.

## Check the machine

```bash
nvidia-smi
/usr/local/cuda-12.6/bin/nvcc --version
```

The first checks driver-visible GPU information. Its displayed CUDA version is a
driver capability indicator, not a list of installed toolkits. The second checks
the selected compiler/toolkit. A successful compilation does not prove a compatible
GPU runtime is available. This project's pinned setup uses CUDA 12.6 with GCC 11.

## The basic API calls

| Operation | API | Purpose in the example |
| --- | --- | --- |
| Discover devices | `cudaGetDeviceCount` | Count devices visible to this process |
| Inspect a device | `cudaGetDeviceProperties` | Print name, SM count, memory and compute capability |
| Select a device | `cudaSetDevice` | Set device zero for this host thread |
| Allocate GPU storage | `cudaMalloc` | Allocate three device arrays |
| Upload inputs | `cudaMemcpy` with `cudaMemcpyHostToDevice` | Copy CPU inputs into device storage |
| Launch work | `kernel<<<blocks, threads>>>(...)` | Submit the GPU function |
| Inspect launch status | `cudaGetLastError` | Detect launch/configuration errors |
| Wait for a recorded event | `cudaEventSynchronize` | Wait for the example's stop event |
| Download output | `cudaMemcpy` with `cudaMemcpyDeviceToHost` | Make the result available to the CPU |
| Release storage | `cudaFree` | Free the device arrays |

Check every return code. The example's `CUDA_CHECK` helper prints the operation,
source location and CUDA error string, then exits on failure. This simple policy
keeps the lesson readable; production ownership is handled by project workspaces.

## Host memory and device memory

`std::vector<float>` owns CPU storage. `cudaMalloc` allocates device storage and
writes its address into a pointer variable held by the host. For these explicit
allocations, do not dereference that device pointer in CPU code or pass an ordinary
host vector's data pointer to the kernel as if it were device storage.

The size argument is bytes: `count * sizeof(float)`. Allocation does not initialize
those bytes. Our kernel writes every output before it is copied back. All copies
and the kernel use the default stream, preserving their required order. The
blocking device-to-host copy completes before the CPU checks the output.

Managed memory is another allocation model, but this example uses explicit copies
so data movement is visible.

## Reading the kernel

```cpp
__global__ void add_vectors(const float* a, const float* b,
                            float* output, std::size_t count);
```

`__global__` marks a kernel. Its body runs on the GPU. In this example the CPU
launches it with 128 blocks and 256 threads per block: 32,768 logical threads.
They need not all be resident simultaneously.

Each thread calculates a starting index and stride:

```cpp
std::size_t first = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
```

`blockIdx.x` identifies its block; `threadIdx.x` identifies its position inside
that block. `blockDim.x` is threads per block; `gridDim.x` is blocks in the grid.
The thread processes `first`, `first + stride`, and later indices while in range.

The count is intentionally not a multiple of the launch size. The bounds check
handles that tail. Adjacent threads access adjacent elements, a pattern that can
combine global-memory accesses efficiently. Each output has one writer, so no
barrier or atomic update is required here.

Do not generalize that last point to reductions: threads exchanging intermediate
results need explicit coordination. `__syncthreads()` is a block-wide barrier, not
a way to synchronize an ordinary grid. All participating block threads must reach
it consistently.

## Launching is different from finishing

The kernel launch normally returns control to the CPU before GPU execution
finishes. `cudaGetLastError` checks launch status; a successful result does not
establish that all kernel memory accesses succeeded.

The example records a stop event after the kernel and checks
`cudaEventSynchronize(stop)`. Waiting at that point also provides a place to
observe execution failures. For a simple program without events,
`CUDA_CHECK(cudaDeviceSynchronize())` after the launch is an alternative that
waits for preceding device work. It is broader than waiting for one event.

The event interval excludes the explicit input and output copies in this example.
It is one instructional measurement, not a warmed performance benchmark. For
useful comparisons, also measure the full host operation and repeat appropriately.

## Build and run on the pinned setup

From the repository root:

```bash
mkdir -p build-cuda126

/usr/local/cuda-12.6/bin/nvcc \
  -ccbin /usr/bin/g++-11 \
  -std=c++20 -O2 -lineinfo -arch=sm_89 \
  examples/cuda_basics.cu \
  -o build-cuda126/cuda_basics

./build-cuda126/cuda_basics
```

`sm_89` targets the project's Ada GPU. It is not a universal architecture flag.
Use an appropriate target if building for different hardware. `-lineinfo` helps
CUDA diagnostic tools map device instructions back to source.

The program prints device information, an event interval, and:

```text
PASS: checked 1000123 output elements
```

Then check device memory accesses:

```bash
/usr/local/cuda-12.6/bin/compute-sanitizer \
  --tool memcheck --error-exitcode 1 \
  ./build-cuda126/cuda_basics
```

A valid sanitizer run needs successful tool initialization and a clean tool
summary, not just the program's PASS line. For the earlier WSL debugger-interface
issue, see [Validation](11-validation.md).

## Connecting this to the pricer

Vector addition uploads arrays, calculates independent results and downloads the
output. The pricer instead generates random shocks on the GPU, simulates payoffs,
accumulates per-thread statistics, reduces them into block partials, and downloads
those smaller records. Retaining buffers in a workspace avoids repeated allocation.

`__device__` marks device functions. `__host__ __device__` compiles a helper for
both processors; it does not move a running function between them. Project macros
apply those annotations to shared simulation helpers.

Next read [Compute model](04-compute_model.md), then [Tutorial](05-tutorial.md).
Try changing the example's block count or array size and confirm the output still
passes before experimenting with a reduction or a Monte Carlo kernel.

## NVIDIA references

- [CUDA 12.6 programming guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html)
- [Runtime memory API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__MEMORY.html)
- [Runtime event API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__EVENT.html)
- [Grid-stride loops](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)
- [CUDA best practices](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html)
