#include "qmc/detail/host_clock.hpp"
#include "qmc/bermudan.hpp"
#include "qmc/cuda_check.hpp"
#include "qmc/detail/bermudan_sample.hpp"
#include "qmc/detail/device_moments.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace qmc {
namespace {
struct GpuNormal {
    curandStatePhilox4_32_10_t state;
    __device__ double operator()() { return curand_normal_double(&state); }
};

__global__ __launch_bounds__(256) void value_policy(
    detail::BermudanView view, std::size_t observations, std::uint64_t seed,
    bool antithetic, detail::Moments* partials) {
    detail::Moments stats;
    const std::size_t stride=static_cast<std::size_t>(gridDim.x)*blockDim.x;
    for (std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i<observations;) {
        GpuNormal normal;
        // Observation-indexed streams make this engine's sampling invariant
        // to launch geometry. Other project engines retain their own mapping.
        curand_init(seed,i,0,&normal.state);
        stats.add(detail::bermudan_sample(view,antithetic,normal));
        if (observations-i<=stride) break;
        i+=stride;
    }
    detail::write_moments<true>(stats,partials,blockIdx.x);
}
} // namespace

struct BermudanWorkspace::Impl {
    int device{};
    ExerciseRule* rules{};
    detail::Moments* partials{};
    std::size_t rule_capacity{}, partial_capacity{};
    std::vector<detail::Moments> host;
    cudaEvent_t begin{}, end{};
    Impl() {
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }
    ~Impl() {
        CUDA_CHECK(cudaFree(rules));
        CUDA_CHECK(cudaFree(partials));
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
    }
};

BermudanWorkspace::BermudanWorkspace() : impl_(std::make_unique<Impl>()) {}
BermudanWorkspace::~BermudanWorkspace() = default;

BermudanResult BermudanWorkspace::price(const BermudanPolicy& p, const BermudanValuationConfig& cfg) {
    using Clock=qmc::detail::HostClock;
    const auto start=Clock::now();
    BermudanResult out;
    auto finish=[&] { out.total_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count(); return out; };
    if (auto e=detail::validate_bermudan_policy(p,cfg); e!=BermudanError::None) {
        out.error=e; return finish();
    }
    auto& s=*impl_;
    int device=0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device!=s.device) { out.error=BermudanError::InvalidValuationConfig; return finish(); }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
    unsigned blocks=cfg.blocks;
    const std::size_t observations=cfg.antithetic ? cfg.n_paths/2 : cfg.n_paths;
    if (!blocks) {
        int active=0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,value_policy,cfg.threads_per_block,0));
        const auto useful=1+(observations-1)/cfg.threads_per_block;
        blocks=static_cast<unsigned>(std::min<std::size_t>(useful,
            static_cast<std::size_t>(std::max(1,active))*prop.multiProcessorCount));
    }
    if (!blocks || blocks>static_cast<unsigned>(prop.maxGridSize[0])) {
        out.error=BermudanError::InvalidValuationConfig; return finish();
    }
    if (p.rules.size()>s.rule_capacity) {
        CUDA_CHECK(cudaFree(s.rules)); s.rules=nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.rules),p.rules.size()*sizeof(ExerciseRule)));
        s.rule_capacity=p.rules.size();
    }
    if (blocks>s.partial_capacity) {
        CUDA_CHECK(cudaFree(s.partials)); s.partials=nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.partials),static_cast<std::size_t>(blocks)*sizeof(detail::Moments)));
        s.partial_capacity=blocks;
    }
    s.host.resize(blocks);
    if (!p.rules.empty()) CUDA_CHECK(cudaMemcpy(s.rules,p.rules.data(),p.rules.size()*sizeof(ExerciseRule),cudaMemcpyHostToDevice));
    const detail::BermudanView view{p.contract.option,p.contract.steps,s.rules,p.rules.size()};
    CUDA_CHECK(cudaEventRecord(s.begin));
    value_policy<<<blocks,cfg.threads_per_block>>>(view,observations,cfg.seed,cfg.antithetic,s.partials);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s.end));
    CUDA_CHECK(cudaEventSynchronize(s.end));
    float ms=0;
    CUDA_CHECK(cudaEventElapsedTime(&ms,s.begin,s.end));
    out.kernel_ms=ms;
    CUDA_CHECK(cudaMemcpy(s.host.data(),s.partials,static_cast<std::size_t>(blocks)*sizeof(detail::Moments),cudaMemcpyDeviceToHost));
    detail::Moments stats;
    for (const auto& part:s.host) stats.merge(part);
    out.price=stats.mean;
    out.std_error=stats.standard_error();
    out.n_observations=observations;
    out.ok=stats.count==observations && std::isfinite(out.price) && std::isfinite(stats.m2) && std::isfinite(out.std_error);
    if (!out.ok) out.error=BermudanError::NumericalFailure;
    return finish();
}
} // namespace qmc
