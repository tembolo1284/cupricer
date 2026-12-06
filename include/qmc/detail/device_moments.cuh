#ifndef QMC_DETAIL_DEVICE_MOMENTS_CUH
#define QMC_DETAIL_DEVICE_MOMENTS_CUH

#include "qmc/detail/moments.hpp"

#include <cstddef>

namespace qmc::detail {

__device__ inline Moments warp_moments(Moments x) {
    const unsigned lane = threadIdx.x & 31u;

    for (unsigned d = 16; d; d >>= 1) {
        Moments b;

        b.count = __shfl_down_sync(0xffffffffu, x.count, d);
        b.mean = __shfl_down_sync(0xffffffffu, x.mean, d);
        b.m2 = __shfl_down_sync(0xffffffffu, x.m2, d);

        if (lane + d < 32) {
            x.merge(b);
        }
    }

    return x;
}

// Called by every thread in a block.
// Supports block sizes of 32, 64, 128, and 256.
template<bool Warp>
__device__ void write_moments(
    Moments x,
    Moments* output,
    std::size_t out
) {
    const unsigned tid = threadIdx.x;

    __shared__ unsigned long long counts[Warp ? 32 : 256];
    __shared__ double means[Warp ? 32 : 256];
    __shared__ double m2s[Warp ? 32 : 256];

    if constexpr (Warp) {
        x = warp_moments(x);

        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5;

        if (lane == 0) {
            counts[warp] = x.count;
            means[warp] = x.mean;
            m2s[warp] = x.m2;
        }

        __syncthreads();

        if (warp == 0) {
            Moments y;

            if (lane < blockDim.x / 32) {
                y = {
                    counts[lane],
                    means[lane],
                    m2s[lane]
                };
            }

            y = warp_moments(y);

            if (lane == 0) {
                output[out] = y;
            }
        }
    } else {
        counts[tid] = x.count;
        means[tid] = x.mean;
        m2s[tid] = x.m2;

        __syncthreads();

        for (unsigned d = blockDim.x / 2; d; d >>= 1) {
            if (tid < d) {
                Moments y{
                    counts[tid],
                    means[tid],
                    m2s[tid]
                };

                y.merge({
                    counts[tid + d],
                    means[tid + d],
                    m2s[tid + d]
                });

                counts[tid] = y.count;
                means[tid] = y.mean;
                m2s[tid] = y.m2;
            }

            __syncthreads();
        }

        if (tid == 0) {
            output[out] = {
                counts[0],
                means[0],
                m2s[0]
            };
        }
    }
}

} // namespace qmc::detail

#endif
