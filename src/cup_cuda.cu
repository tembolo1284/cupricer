#include "qmc/detail/cup_engine.hpp"
#include "qmc/detail/device_moments.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <memory>
#include <vector>

namespace qmc::cup_detail {
namespace {

struct Gpu {
    int device;
    cup_european_v1* options{};
    qmc::detail::Moments* partials{};
};

int32_t check(cudaError_t s,cup_error* e) noexcept {
    return s==cudaSuccess
        ?CUP_OK:error(e,CUP_CUDA_FAILURE,cudaGetErrorString(s));
}

__global__ __launch_bounds__(128) void kernel(
    const cup_european_v1* options,
    cup_mc_config_v1 cfg,
    qmc::detail::Moments* partials
) {
    const auto o=options[blockIdx.y];
    const uint64_t n=cfg.payoff_paths/(cfg.antithetic?2:1);
    qmc::detail::Moments stats;

    for (uint64_t i=static_cast<uint64_t>(blockIdx.x)*128+threadIdx.x;
         i<n;i+=static_cast<uint64_t>(gridDim.x)*128) {
        double z=0;
        if (o.volatility>0&&o.expiry>0) {
            curandStatePhilox4_32_10_t rng;
            curand_init(cfg.seed,i,0,&rng);
            z=curand_normal_double(&rng);
        }
        stats.add(sample(o,z,cfg.antithetic!=0));
    }

    qmc::detail::write_moments<false>(
        stats,partials,blockIdx.y*gridDim.x+blockIdx.x
    );
}
}

int32_t gpu_create(int device,void** output,cup_error* e) noexcept {
    *output=nullptr;
    int count{};
    auto status=cudaGetDeviceCount(&count);
    if (status!=cudaSuccess) return check(status,e);
    if (count==0) return error(e,CUP_CUDA_FAILURE,"no CUDA devices");
    if (device>=count)
        return error(e,CUP_INVALID_ARGUMENT,"CUDA device index is out of range");

    status=cudaSetDevice(device);
    if (status!=cudaSuccess) return check(status,e);

    auto* g=new(std::nothrow) Gpu{device};
    if (!g)
        return error(e,CUP_OUT_OF_MEMORY,"GPU context host allocation failed");

    status=cudaMalloc(
        reinterpret_cast<void**>(&g->options),
        CUP_MAX_BATCH*sizeof(cup_european_v1)
    );
    if (status==cudaSuccess) {
        status=cudaMalloc(
            reinterpret_cast<void**>(&g->partials),
            CUP_MAX_BATCH*64*sizeof(qmc::detail::Moments)
        );
    }

    if (status!=cudaSuccess) {
        const auto result=check(status,e);
        gpu_destroy(g);
        return result;
    }

    *output=g;
    return CUP_OK;
}

int32_t gpu_destroy(void* opaque) noexcept {
    if (!opaque) return CUP_OK;
    auto* g=static_cast<Gpu*>(opaque);
    auto status=cudaSetDevice(g->device);

    if (status==cudaSuccess) {
        const auto a=cudaFree(g->options),b=cudaFree(g->partials);
        status=a!=cudaSuccess?a:b;
    }

    delete g;
    return status==cudaSuccess?CUP_OK:CUP_CUDA_FAILURE;
}

int32_t gpu_price(
    void* opaque,
    const cup_european_v1* options,
    uint32_t count,
    const cup_mc_config_v1& cfg,
    qmc::detail::Moments* output,
    cup_error* e
) {
    auto& g=*static_cast<Gpu*>(opaque);
    const uint64_t n=cfg.payoff_paths/(cfg.antithetic?2:1);
    const auto blocks=static_cast<unsigned>(
        std::min<uint64_t>(64,(n+127)/128)
    );
    std::vector<qmc::detail::Moments> host(count*blocks);

    auto status=cudaSetDevice(g.device);
    if (status!=cudaSuccess) return check(status,e);

    status=cudaMemcpy(
        g.options,options,count*sizeof(*options),cudaMemcpyHostToDevice
    );
    if (status!=cudaSuccess) return check(status,e);

    kernel<<<dim3(blocks,count),128>>>(g.options,cfg,g.partials);

    status=cudaGetLastError();
    if (status!=cudaSuccess) return check(status,e);

    status=cudaDeviceSynchronize();
    if (status!=cudaSuccess) return check(status,e);

    status=cudaMemcpy(
        host.data(),g.partials,host.size()*sizeof(host[0]),cudaMemcpyDeviceToHost
    );
    if (status!=cudaSuccess) return check(status,e);

    for (uint32_t k=0;k<count;++k)
        for (unsigned b=0;b<blocks;++b)
            output[k].merge(host[k*blocks+b]);

    return CUP_OK;
}
}
