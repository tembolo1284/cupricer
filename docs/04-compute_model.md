# GPU and CPU execution in cuPricer

cuPricer evaluates pricing and risk estimators on multicore CPUs and NVIDIA GPUs.
The hardware schedules the work differently, while supported comparisons target
the same mathematical quantity. Random draws, floating-point arithmetic and
reduction order can differ.

Start with [CUDA basics](02-cuda_basics.md) if threads, kernels and device memory
are new. This document explains how those ideas appear in this project.

## Why keep both backends?

The CPU provides a portable implementation, a useful cross-check, and a baseline
for measuring GPU benefit. It can also avoid device launch and transfer overhead
for small jobs. The break-even point depends on the product, sample count,
worker count, allocation reuse and machine.

The GPU exposes much more parallel work across observations and portfolio items.
It is especially useful when enough work is batched into each call to amortize
setup. It is not automatically faster for every request.

The CPU is not an independent mathematical oracle when it shares payoff code
with the GPU. Both can agree on the same mistake. Analytical prices, known-path
checks, tree references and statistical experiments provide additional evidence.
Correctness is a requirement of both backends. CPU-only builds are supported;
a failed CUDA request does not automatically retry on the CPU.

Phase 5 separates CPU policy training from CPU or GPU forward valuation. An
independent valuation of a fitted exercise policy targets that policy's value,
which need not equal the optimal Bermudan value.

## Work units and CPU scheduling

The main reduction unit is an observation:

- A discounted payoff under ordinary sampling.
- An average of two discounted payoffs under antithetic sampling.
- A Greek contribution or common-random-number finite-difference stencil.
- A quantity-weighted portfolio observation when aggregation is enabled.

CPU path/risk valuation and Bermudan forward valuation use fixed chunks of 2048
observations. Workers claim chunk indices through a relaxed atomic counter.
Each chunk has one owner and its own Welford statistics. After joining workers,
the host merges chunks in index order.

This preserves CPU random-number assignment and merge order across worker counts
for a fixed build and request. It does not make every project algorithm parallel:
Bermudan training and the tree reference currently run serially.

## GPU scheduling

A kernel is a function launched across a grid of CUDA threads. Threads belong to
blocks; each block executes on one streaming multiprocessor, or SM. Resources
limit how many blocks and warps can be resident at once. Additional blocks wait
for execution capacity.

A warp contains 32 threads. Instructions issue to participating lanes in a SIMT
model. Branches can leave some lanes inactive. Modern NVIDIA scheduling does not
justify assuming that neighboring lanes synchronize implicitly; cooperative work
needs the appropriate synchronization operations.

A CUDA thread is not an operating-system thread or a dedicated physical core.
Launching more blocks than can be resident is normal and supported. Many paths
can also be handled by a smaller grid using a grid-stride loop.

## Grid-stride loops and occupancy

A one-dimensional thread starts at

```cpp
std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
```

It processes i, i+stride, i+2*stride, and so on while i is in range. In the pricing
kernels those indices represent observations, which can contain two path legs.

The automatic launch configuration uses occupancy calculations and SM count to
choose a bounded grid. Explicit configurations are also supported where exposed
by the API. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` estimates residency
limits for a particular kernel and block size; it does not promise maximum speed.

Registers, shared memory, instruction cost and workload size affect performance.
Use occupancy as a starting point, then measure.

## Shared mathematics and separate references

`include/qmc/detail/path_sample.hpp` contains shared CPU/device path and payoff
logic. `risk_sample.hpp` supplies generic Greek observations. The optimized
European risk path uses `european_risk.hpp` to prepare shared terminal and bumped
scenarios. Bermudan forward decisions live in `bermudan_sample.hpp`.

Host/device annotations let relevant helpers compile for both processors.
Identical source does not guarantee identical floating-point instructions or bits.

For products without a closed form, CPU/GPU comparison checks execution and
statistical consistency. Known-path tests check conventions. The independent CRR
tree adds a different algorithm for vanilla early exercise. No single comparison
establishes correctness on its own.

## Random numbers

CPU path/risk and Bermudan simulation use Random123 Philox with the seed as
key and observation/draw indices in the counter. Box-Muller transforms
open-interval uniforms into normals.

Earlier GPU pricing/risk kernels use cuRAND Philox subsequences indexed by thread.
A thread consumes its stream across its grid-stride observations. Changing launch
geometry can therefore change those samples.

The Phase 5 Bermudan GPU kernel initializes cuRAND by observation index instead.
Its random samples remain assigned to the same observations when geometry changes,
although floating-point reduction order can still change low-order bits.

Philox's counter-based construction makes explicit parallel assignment convenient.
The cuRAND interface still exposes mutable state for counters and cached draws.
Other generator families can also support parallel simulation with suitable stream
management; Philox is the choice used here, not the only possible design.

A seed provides repeatability under the stated conditions. It does not certify
accuracy, independence or freedom from implementation mistakes. CPU and GPU normal
streams differ, so comparisons use statistical uncertainty rather than bit equality.

## Reductions and reproducibility

Welford statistics track count, mean and the sum of squared deviations. Pairwise
merges avoid the particularly cancellation-prone raw formula $E[X^2]-(E[X])^2$, although all floating-point methods still have rounding limits.

The selectable reductions in the price/risk engines are:

- Shared-memory trees, with synchronization between merge stages.
- Warp shuffles, followed by shared storage for warp partials and a block merge.

The shuffles exchange components of a statistics record. They do not merely sum
payoffs, and the complete block reduction still uses shared memory and a barrier.
The Phase 5 policy kernel currently uses the warp-based helper directly.

Block partials return to the host and merge in a fixed order. Together with fixed
random-number assignment and deterministic per-block operations, this supports
repeatable results for a fixed build, device and launch configuration. It does
not promise bit equality across compilers, toolkit versions, devices or geometry.

A single global floating-point atomic accumulator would generally allow execution
order to affect rounding. The host merge avoids that source of variation. Transfer
and merge overhead still exists and is included in total timing.

If two reductions have similar timings, record that result. Similarity alone does
not prove the workload is RNG-bound, compute-bound or memory-bound. Profiling is
needed to attribute the bottleneck.

## Workspaces and timing

`GpuWorkspace`, `RiskWorkspace` and `BermudanWorkspace` retain buffers and events.
They grow capacity as needed, run synchronously through the default stream, and
must not receive concurrent calls. Use each on its construction device.
`GpuWorkspace` and `RiskWorkspace` switch to their owning device for cleanup
if needed; `BermudanWorkspace` expects that device to remain current at cleanup.

Retained buffers avoid repeated allocation, but the kernels currently initialize
RNG state during calls. Custom streams, pinned-transfer pipelines, persistent RNG
buffers and CUDA graphs are not implemented.

CUDA event timing measures a device execution interval around the kernel,
including RNG initialization and device reductions. Host total time also covers
request preparation, applicable allocation growth, transfers and host merging.
It excludes workspace construction/destruction where documented. Bermudan policy
training is a separate operation with its own timing.

The total-minus-kernel gap is an aggregate overhead measure, not a precise
attribution of launch, transfer and host costs. Use a profiler for that breakdown.
CPU valuation timing includes worker startup/join and its host work.

## Precision and performance claims

Phase 2 European pricing supports float or double payoff arithmetic with double
statistics. The later path/risk engines and Bermudan implementation currently use
double precision; they do not expose a general FP32 path-simulation mode.

FP32 can improve throughput on this hardware, but a particular speed ratio must
come from the matching benchmark. Instruction mix, RNG, memory traffic and FP64
capability all matter. Datacenter GPUs also vary in their FP64 capabilities.

Rounding error is not simply extra Monte Carlo noise. Precision changes can cause
bias, cancellation or different stopping decisions. The reported sampling SE does
not account for those effects. Compare values, SEs, references and sensitive edge
cases before adopting lower precision.

The Phase 4 benchmark showed large improvements for selected finite-difference
portfolio metrics when shared scenarios replaced repeated work. Those ratios
compare the optimized kernel with its reference on that workload. They are not
universal CPU/GPU speedup factors or guarantees for exotic/early-exercise products.

## Choosing a backend

Measure serial CPU, multicore CPU and reused GPU workspaces on the intended job.
Use matched products, dates, estimators, precision and useful accuracy. Report
both kernel time and total time where available.

The CPU is useful for portability, independent execution checks and smaller jobs.
The GPU is useful for large or batched parallel workloads. Neither owns correctness,
and neither wins every latency comparison.

## See also

- [CUDA basics](02-cuda_basics.md): a first NVIDIA Runtime API program.
- [Architecture](06-architecture.md): APIs, ownership and implementation files.
- [Tutorial](05-tutorial.md): project simulation and reduction concepts.
- [Financial mathematics](03-financial_math.md): products, uncertainty and controls.
- [Early exercise](08-early_exercise.md): training and independent policy valuation.
- [Validation](11-validation.md): tests, sanitizers and benchmark interpretation.

## Host clock selection update

Host elapsed times now use the shared timer in `detail/host_clock.hpp`, selecting
Linux `CLOCK_MONOTONIC_RAW` when available with a steady-clock fallback.
CUDA kernel intervals remain event-based. The timing probe still reads all its
diagnostic clocks separately; it does not conceal the observed discrepancy.
The earlier generic description of host timing should be read with this clock
selection in mind. See [Timing diagnostics](12-timing.md) for the measurements.
