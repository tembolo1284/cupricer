#include "qmc/dual.hpp"
#include "qmc/cuda_check.hpp"
#include "qmc/detail/dual_sample.hpp"
#include "qmc/detail/device_moments.cuh"
#include "qmc/detail/host_clock.hpp"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <exception>
#include <vector>

namespace qmc {
namespace {
struct GpuNormal {
    curandStatePhilox4_32_10_t state;
    __device__ double operator()() { return curand_normal_double(&state); }
};
struct GpuInner {
    std::uint64_t seed,observation,dates;
    __device__ GpuNormal operator()(std::size_t date) const {
        GpuNormal normal;curand_init(seed,observation*dates+date,0,&normal.state);return normal;
    }
};
__global__ __launch_bounds__(128) void dual_kernel(detail::BermudanView view,DualConfig cfg,
                                                 detail::Moments* partials) {
    detail::DualMoments stats;
    const std::size_t stride=static_cast<std::size_t>(gridDim.x)*blockDim.x;
    for (std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i<cfg.outer_paths;i+=stride) {
        GpuNormal outer;curand_init(cfg.outer_seed,i,0,&outer.state);
        GpuInner inner{cfg.inner_seed,i,view.rule_count+1};
        stats.add(detail::dual_sample(view,cfg.inner_paths,outer,inner));
    }
    // The shared helper's scratch is reused. All warps must finish each
    // reduction before any warp enters the next one.
    detail::write_moments<true>(stats.lower,partials,5*blockIdx.x); __syncthreads();
    detail::write_moments<true>(stats.upper,partials,5*blockIdx.x+1); __syncthreads();
    detail::write_moments<true>(stats.gap,partials,5*blockIdx.x+2); __syncthreads();
    detail::write_moments<true>(stats.martingale,partials,5*blockIdx.x+3); __syncthreads();
    detail::write_moments<true>(stats.raw_policy,partials,5*blockIdx.x+4);
}
}
struct DualWorkspace::Impl {
    int device{};
    ExerciseRule* rules{};
    detail::Moments* partials{};
    std::size_t rule_capacity{},partial_capacity{};
    std::vector<detail::Moments> host;
    cudaEvent_t begin{},end{};
    Impl() {
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaEventCreate(&begin));CUDA_CHECK(cudaEventCreate(&end));
    }
    ~Impl() {
        int current{};CUDA_CHECK(cudaGetDevice(&current));
        if (current!=device) std::terminate();
        CUDA_CHECK(cudaFree(rules));CUDA_CHECK(cudaFree(partials));
        CUDA_CHECK(cudaEventDestroy(begin));CUDA_CHECK(cudaEventDestroy(end));
    }
};
DualWorkspace::DualWorkspace():impl_(std::make_unique<Impl>()) {}
DualWorkspace::~DualWorkspace()=default;
DualResult DualWorkspace::price(const BermudanPolicy& p,const DualConfig& cfg) {
    const auto start=detail::HostClock::now();DualResult out;
    auto finish=[&] {
        out.total_ms=detail::host_elapsed_ms(start,detail::HostClock::now());return out;
    };
    if (auto e=detail::validate_dual(p,cfg);e!=DualError::None) { out.error=e;return finish(); }
    auto& w=*impl_;int device{};CUDA_CHECK(cudaGetDevice(&device));
    if (device!=w.device) { out.error=DualError::WrongDevice;return finish(); }
    cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
    const std::size_t useful=1+(cfg.outer_paths-1)/128;
    unsigned blocks=cfg.blocks;
    if (!blocks) {
        int active{};CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,dual_kernel,128,0));
        blocks=static_cast<unsigned>(std::min<std::size_t>(useful,
            static_cast<std::size_t>(std::max(1,active))*prop.multiProcessorCount));
    }
    blocks=static_cast<unsigned>(std::min<std::size_t>(blocks,useful));
    if (!blocks||blocks>static_cast<unsigned>(prop.maxGridSize[0])) {
        out.error=DualError::InvalidConfig;return finish();
    }
    if (p.rules.size()>w.rule_capacity) {
        CUDA_CHECK(cudaFree(w.rules));w.rules=nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&w.rules),p.rules.size()*sizeof(ExerciseRule)));
        w.rule_capacity=p.rules.size();
    }
    const std::size_t count=5*static_cast<std::size_t>(blocks);
    if (count>w.partial_capacity) {
        CUDA_CHECK(cudaFree(w.partials));w.partials=nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&w.partials),count*sizeof(detail::Moments)));
        w.partial_capacity=count;
    }
    w.host.resize(count);
    if (!p.rules.empty()) CUDA_CHECK(cudaMemcpy(w.rules,p.rules.data(),p.rules.size()*sizeof(ExerciseRule),cudaMemcpyHostToDevice));
    const detail::BermudanView view{p.contract.option,p.contract.steps,w.rules,p.rules.size()};
    CUDA_CHECK(cudaEventRecord(w.begin));
    dual_kernel<<<blocks,128>>>(view,cfg,w.partials);CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(w.end));CUDA_CHECK(cudaEventSynchronize(w.end));
    float ms{};CUDA_CHECK(cudaEventElapsedTime(&ms,w.begin,w.end));
    CUDA_CHECK(cudaMemcpy(w.host.data(),w.partials,count*sizeof(detail::Moments),cudaMemcpyDeviceToHost));
    detail::DualMoments total;
    for (unsigned b=0;b<blocks;++b) {
        total.lower.merge(w.host[5*b]);total.upper.merge(w.host[5*b+1]);
        total.gap.merge(w.host[5*b+2]);total.martingale.merge(w.host[5*b+3]);total.raw_policy.merge(w.host[5*b+4]);
    }
    out=detail::summarize_dual(total,cfg.outer_paths);out.blocks=blocks;out.kernel_ms=ms;
    return finish();
}
} // namespace qmc

