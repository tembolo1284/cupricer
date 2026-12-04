// src/pricer.cu
#include "qmc/detail/mc_launch.hpp"
#include "qmc/cuda_check.hpp"

#include <cmath>     // std::exp, std::sqrt (host reduction)
#include <cstddef>
#include <vector>

#include <curand_kernel.h>   // device-side Philox RNG

namespace qmc {

// ── Warp primitive ───────────────────────────────────────────────────────────
// Sum 32 lane values down to lane 0 using register shuffles. Each step folds the
// upper half of the active range into the lower half, so after 5 steps lane 0
// holds the full warp total. No shared memory, no __syncthreads, and the full
// 0xffffffff mask is valid because every warp we call this on is full (blockDim
// is a multiple of 32).
__device__ __forceinline__ double warp_reduce_sum(double v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// ── Kernel ───────────────────────────────────────────────────────────────────
// One thread walks a grid-stride slice of the paths, accumulating the payoff sum
// and the sum of squared payoffs in registers. A two-level warp-shuffle reduction
// collapses each block to a single (sum, sum_sq) pair, written to global memory.
// The final cross-block reduction happens on the host (see launcher) so the
// result is deterministic for a fixed launch geometry + seed.
//
// PRECONDITION: blockDim.x is a multiple of 32 and <= 1024 (so <= 32 warps,
// which the single-warp second stage finishes in one pass). The validation
// layer in pricer.hpp guarantees this.
__global__ void mc_european_kernel(OptionSpec opt,
                                    std::size_t n_paths,
                                    unsigned long long seed,
                                    double* __restrict__ block_sums,
                                    double* __restrict__ block_sum_sqs) {
    const unsigned    tid    = threadIdx.x;
    const std::size_t gid    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x)  * blockDim.x;

    // Counter-based Philox: cheap to init, tiny state, distinct stream per thread
    // (subsequence = global thread id). Sequential draws within a thread advance
    // the same stream, so the whole simulation is reproducible for a fixed seed.
    curandStatePhilox4_32_10_t state;
    curand_init(seed, gid, 0, &state);

    // GBM terminal value: S_T = S0 * exp(drift + diffusion * Z),  Z ~ N(0,1).
    const double drift     = (opt.rate - 0.5 * opt.vol * opt.vol) * opt.maturity;
    const double diffusion = opt.vol * sqrt(opt.maturity);
    const int    phi       = (opt.type == OptionType::Call) ? 1 : -1;

    double local_sum    = 0.0;
    double local_sum_sq = 0.0;

    for (std::size_t i = gid; i < n_paths; i += stride) {
        const double z   = curand_normal_double(&state);
        const double sT  = opt.spot * exp(drift + diffusion * z);
        const double pay = fmax(static_cast<double>(phi) * (sT - opt.strike), 0.0);
        local_sum    += pay;
        local_sum_sq += pay * pay;
    }

    // ── Stage 1: reduce within each warp with register shuffles ──
    // After this, lane 0 of every warp holds that warp's partial.
    local_sum    = warp_reduce_sum(local_sum);
    local_sum_sq = warp_reduce_sum(local_sum_sq);

    // ── Stage 2: one partial per warp into a tiny static buffer, then warp 0
    // reduces the per-warp partials to the block total. At most 32 warps per
    // block, so a fixed 32-slot buffer covers any legal block size, no dynamic
    // shared memory required.
    __shared__ double s_sum[32];
    __shared__ double s_sum_sq[32];

    const unsigned lane    = tid & 31u;              // tid % 32
    const unsigned warp    = tid >> 5;               // tid / 32
    const unsigned n_warps = (blockDim.x + 31u) >> 5;

    if (lane == 0) {
        s_sum[warp]    = local_sum;
        s_sum_sq[warp] = local_sum_sq;
    }
    __syncthreads();

    // Lanes past the warp count read 0 so they don't touch uninitialized slots.
    if (warp == 0) {
        double bsum = (lane < n_warps) ? s_sum[lane]    : 0.0;
        double bsq  = (lane < n_warps) ? s_sum_sq[lane] : 0.0;
        bsum = warp_reduce_sum(bsum);
        bsq  = warp_reduce_sum(bsq);
        if (lane == 0) {
            block_sums[blockIdx.x]    = bsum;
            block_sum_sqs[blockIdx.x] = bsq;
        }
    }
}

// ── Host launch wrapper ──────────────────────────────────────────────────────
namespace detail {

MCResult launch_european_mc(const OptionSpec& opt, const MCConfig& cfg) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    const unsigned threads = cfg.threads_per_block;

    // Grid sizing. blocks == 0 means "fill the device": ask the occupancy API how
    // many blocks of this kernel fit per SM at this block size, times the SM
    // count. The kernel now uses only static shared memory, so the dynamic
    // shared-memory request is 0. The grid-stride loop decouples grid from paths.
    unsigned blocks = cfg.blocks;
    if (blocks == 0) {
        int sm_count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(
            &sm_count, cudaDevAttrMultiProcessorCount, device));

        int blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, mc_european_kernel,
            static_cast<int>(threads), 0));

        blocks = static_cast<unsigned>(sm_count) *
                 static_cast<unsigned>(blocks_per_sm);
        if (blocks == 0) {
            blocks = static_cast<unsigned>(sm_count > 0 ? sm_count : 1);
        }
    }

    // For small runs, don't launch more threads than there are paths.
    if (cfg.n_paths > 0) {
        const std::size_t total = static_cast<std::size_t>(blocks) * threads;
        if (total > cfg.n_paths) {
            const std::size_t needed = (cfg.n_paths + threads - 1) / threads;
            blocks = static_cast<unsigned>(needed == 0 ? 1 : needed);
        }
    }

    // Per-block partials live on the device; one (sum, sum_sq) pair per block.
    double* d_block_sums    = nullptr;
    double* d_block_sum_sqs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_block_sums,    blocks * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_block_sum_sqs, blocks * sizeof(double)));

    // Time just the kernel with CUDA events. The events bracket the async launch.
    // Synchronizing on the stop event both reads the elapsed time and serves as
    // the wait-for-completion that surfaces any in-kernel fault.
    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    mc_european_kernel<<<blocks, threads>>>(
        opt, cfg.n_paths, static_cast<unsigned long long>(cfg.seed),
        d_block_sums, d_block_sum_sqs);
    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaGetLastError());          // a bad launch config surfaces here
    CUDA_CHECK(cudaEventSynchronize(stop));  // wait + catch in-kernel faults

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::vector<double> h_sums(blocks);
    std::vector<double> h_sum_sqs(blocks);
    CUDA_CHECK(cudaMemcpy(h_sums.data(), d_block_sums,
                          blocks * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sum_sqs.data(), d_block_sum_sqs,
                          blocks * sizeof(double), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_block_sums));
    CUDA_CHECK(cudaFree(d_block_sum_sqs));

    // Final cross-block reduction, in fixed array order ⇒ deterministic.
    double sum    = 0.0;
    double sum_sq = 0.0;
    for (unsigned i = 0; i < blocks; ++i) {
        sum    += h_sums[i];
        sum_sq += h_sum_sqs[i];
    }

    const double n           = static_cast<double>(cfg.n_paths);
    const double mean_payoff = sum / n;
    const double mean_sq     = sum_sq / n;

    // Population variance of the payoff, then Bessel-corrected to sample variance.
    // The clamp guards the rare case where round-off drives E[X^2]-E[X]^2 slightly
    // negative (deep ITM, tiny variance).
    double var_payoff = mean_sq - mean_payoff * mean_payoff;
    if (var_payoff < 0.0) var_payoff = 0.0;
    const double sample_var = (n > 1.0) ? var_payoff * (n / (n - 1.0)) : 0.0;

    const double disc      = std::exp(-opt.rate * opt.maturity);
    const double price     = disc * mean_payoff;
    const double std_error = disc * std::sqrt(sample_var / n);

    return MCResult{
        .price     = price,
        .std_error = std_error,
        .n_paths   = cfg.n_paths,
        .kernel_ms = static_cast<double>(kernel_ms),
    };
}

}  // namespace detail
}  // namespace qmc
