#include "qmc/pde.hpp"
#include "qmc/cuda_check.hpp"
#include "qmc/detail/pde_math.hpp"
#include "qmc/detail/host_clock.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <utility>
#include <stdexcept>
#include <string>

namespace qmc {
namespace {

void sparse_check(cusparseStatus_t s) {
    if (s!=CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(
            "cuSPARSE PDE status "+
            std::to_string(static_cast<int>(s)));
}

template<class T>
struct Buffer {
    T* p{};
    std::size_t capacity{};

    ~Buffer() {
        CUDA_CHECK(cudaFree(p));
    }

    void grow(std::size_t n) {
        if (n<=capacity)
            return;

        CUDA_CHECK(cudaFree(p));
        p=nullptr;
        capacity=0;

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&p),
            n*sizeof(T)));
        capacity=n;
    }
};

__global__ void initialize(
    const PdeRequest* p,
    PdeConfig cfg,
    std::size_t count,
    double* u,
    double* lambda)
{
    const auto j=
        static_cast<std::size_t>(blockIdx.x)*blockDim.x+
        threadIdx.x;

    if (j>=count)
        return;

    const unsigned n=cfg.space_steps+1;
    const unsigned i=j%n;
    const auto r=p[j/n];
    const double spot=
        detail::domain(r,cfg)*i/cfg.space_steps;

    u[j]=(r.option.maturity==0||r.option.vol==0)
        ?detail::deterministic(r,spot)
        :detail::intrinsic(r.option,spot);
    lambda[j]=0;
}

__global__ void assemble(
    const PdeRequest* p,
    PdeConfig cfg,
    unsigned k,
    std::size_t count,
    const double* u,
    const double* lambda,
    double* a,
    double* b,
    double* c,
    double* rhs,
    double* base,
    int* bad)
{
    const auto j=
        static_cast<std::size_t>(blockIdx.x)*blockDim.x+
        threadIdx.x;

    if (j>=count)
        return;

    const unsigned n=cfg.space_steps+1;
    const unsigned i=j%n;
    const auto r=p[j/n];
    const auto t=detail::step(r.option,cfg,k);

    a[j]=c[j]=0;
    b[j]=1;

    if (r.option.maturity==0||r.option.vol==0) {
        rhs[j]=u[j];
    } else if (i==0||i==cfg.space_steps) {
        rhs[j]=detail::boundary(
            r,
            i==0?0:detail::domain(r,cfg),
            t.tau);
    } else {
        const auto l=detail::coefficients(r.option,i);
        a[j]=-t.theta*t.dt*l.a;
        b[j]=1-t.theta*t.dt*l.b;
        c[j]=-t.theta*t.dt*l.c;

        rhs[j]=u[j]+(1-t.theta)*t.dt*(
            l.a*u[j-1]+l.b*u[j]+l.c*u[j+1]);
    }

    base[j]=rhs[j];

    if (i && i<cfg.space_steps &&
        r.exercise==PdeExercise::American)
        rhs[j]+=t.dt*lambda[j];

    if (!isfinite(a[j])||!isfinite(b[j])||
        !isfinite(c[j])||!isfinite(rhs[j]))
        atomicExch(bad,1);
}

__global__ void update(
    const PdeRequest* p,
    PdeConfig cfg,
    unsigned k,
    std::size_t count,
    const double* x,
    double* u,
    double* lambda,
    int* bad)
{
    const auto j=
        static_cast<std::size_t>(blockIdx.x)*blockDim.x+
        threadIdx.x;

    if (j>=count)
        return;

    if (!isfinite(x[j])||!isfinite(lambda[j])) {
        atomicExch(bad,1);
        return;
    }

    const unsigned n=cfg.space_steps+1;
    const unsigned i=j%n;
    const auto r=p[j/n];
    u[j]=x[j];

    if (!i||i==cfg.space_steps||
        r.exercise==PdeExercise::European ||
        r.option.maturity==0||r.option.vol==0)
        return;

    const auto t=detail::step(r.option,cfg,k);
    const double g=detail::intrinsic(
        r.option,
        detail::domain(r,cfg)*i/cfg.space_steps);
    const double candidate=x[j]-t.dt*lambda[j];

    if (!isfinite(candidate)) {
        atomicExch(bad,1);
        return;
    }

    u[j]=detail::pmax(candidate,g);
    lambda[j]=detail::pmax(
        0.0,lambda[j]+(g-x[j])/t.dt);

    if (!isfinite(u[j])||!isfinite(lambda[j]))
        atomicExch(bad,1);
}

} // namespace

struct PdeWorkspace::Impl {
    int device{};
    cusparseHandle_t handle{};
    cudaEvent_t begin{},end{};

    Buffer<PdeRequest> requests;
    Buffer<double> u,lambda,a,b,c,rhs,base;
    Buffer<int> bad;
    Buffer<unsigned char> scratch;

    Impl() {
        CUDA_CHECK(cudaGetDevice(&device));
        sparse_check(cusparseCreate(&handle));
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }

    ~Impl() {
        int current{};
        CUDA_CHECK(cudaGetDevice(&current));

        if (current!=device)
            std::terminate();

        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));

        // Destructors cannot report a recoverable cuSPARSE teardown error.
        if (cusparseDestroy(handle)!=CUSPARSE_STATUS_SUCCESS)
            std::terminate();
    }
};

PdeWorkspace::PdeWorkspace()
    :impl_(std::make_unique<Impl>()) {}

PdeWorkspace::~PdeWorkspace()=default;

PdeBatchResult PdeWorkspace::price(
    std::span<const PdeRequest> requests,
    const PdeConfig& cfg)
{
    const auto start=detail::HostClock::now();
    PdeBatchResult out;

    auto finish=[&](PdeError e) {
        out.error=e;
        out.ok=e==PdeError::None;
        out.total_ms=detail::host_elapsed_ms(
            start,detail::HostClock::now());
        return std::move(out);
    };

    if (auto e=detail::validate_batch(requests,cfg);
        e!=PdeError::None)
        return finish(e);

    if (cfg.solver!=PdeSolver::Splitting)
        return finish(PdeError::UnsupportedSolver);

    auto& w=*impl_;
    int device{};
    CUDA_CHECK(cudaGetDevice(&device));

    if (device!=w.device)
        return finish(PdeError::InvalidConfig);

    const int n=static_cast<int>(cfg.space_steps)+1;
    const int batches=static_cast<int>(requests.size());
    const std::size_t count=requests.size()*n;

    w.requests.grow(requests.size());
    w.u.grow(count);
    w.lambda.grow(count);
    w.a.grow(count);
    w.b.grow(count);
    w.c.grow(count);
    w.rhs.grow(count);
    w.base.grow(count);
    w.bad.grow(1);

    CUDA_CHECK(cudaMemcpy(
        w.requests.p,
        requests.data(),
        requests.size_bytes(),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(w.bad.p,0,sizeof(int)));

    std::size_t bytes{};
    sparse_check(cusparseDgtsv2StridedBatch_bufferSizeExt(
        w.handle,n,w.a.p,w.b.p,w.c.p,w.rhs.p,
        batches,n,&bytes));

    w.scratch.grow(std::max<std::size_t>(bytes,1));
    const unsigned blocks=
        static_cast<unsigned>((count+255)/256);

    CUDA_CHECK(cudaEventRecord(w.begin));

    initialize<<<blocks,256>>>(
        w.requests.p,cfg,count,w.u.p,w.lambda.p);
    CUDA_CHECK(cudaGetLastError());

    for (unsigned k=0;k<detail::step_count(cfg);++k) {
        assemble<<<blocks,256>>>(
            w.requests.p,cfg,k,count,w.u.p,w.lambda.p,
            w.a.p,w.b.p,w.c.p,w.rhs.p,w.base.p,w.bad.p);
        CUDA_CHECK(cudaGetLastError());

        sparse_check(cusparseDgtsv2StridedBatch(
            w.handle,n,w.a.p,w.b.p,w.c.p,w.rhs.p,
            batches,n,w.scratch.p));

        update<<<blocks,256>>>(
            w.requests.p,cfg,k,count,w.rhs.p,
            w.u.p,w.lambda.p,w.bad.p);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(w.end));
    CUDA_CHECK(cudaEventSynchronize(w.end));

    float elapsed{};
    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed,w.begin,w.end));
    out.device_ms=elapsed;

    int bad{};
    CUDA_CHECK(cudaMemcpy(
        &bad,w.bad.p,sizeof(int),cudaMemcpyDeviceToHost));

    if (bad)
        return finish(PdeError::NumericalFailure);

    std::vector<double> values(count),base(count);

    CUDA_CHECK(cudaMemcpy(
        values.data(),w.u.p,count*sizeof(double),
        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        base.data(),w.base.p,count*sizeof(double),
        cudaMemcpyDeviceToHost));

    for (std::size_t j=0;j<requests.size();++j) {
        const auto& p=requests[j];
        PdeResult r;
        r.s_max=detail::domain(p,cfg);
        r.grid.assign(
            values.begin()+j*n,
            values.begin()+(j+1)*n);

        std::vector<double> a(n),b(n,1),c(n);
        std::vector<double> rhs(
            base.begin()+j*n,
            base.begin()+(j+1)*n);

        if (p.option.maturity!=0 && p.option.vol!=0) {
            const auto t=detail::step(
                p.option,cfg,detail::step_count(cfg)-1);

            for (unsigned i=1;i<cfg.space_steps;++i) {
                const auto l=detail::coefficients(p.option,i);
                a[i]=-t.theta*t.dt*l.a;
                b[i]=1-t.theta*t.dt*l.b;
                c[i]=-t.theta*t.dt*l.c;
            }

            r.price=detail::interpolate(
                r.grid,p.option.spot,r.s_max);
            r.residual=detail::lcp_residual(
                r.grid,a,b,c,rhs,p,r.s_max);
        } else {
            r.price=detail::deterministic(p,p.option.spot);
        }

        r.ok=
            std::isfinite(r.price)&&
            std::isfinite(r.residual)&&
            std::all_of(
                r.grid.begin(),r.grid.end(),
                [](double v){return std::isfinite(v);});

        if (!r.ok)
            r.error=PdeError::NumericalFailure;

        out.values.push_back(std::move(r));

        if (!out.values.back().ok)
            return finish(PdeError::NumericalFailure);
    }

    return finish(PdeError::None);
}

} // namespace qmc
