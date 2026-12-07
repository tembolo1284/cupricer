#ifndef QMC_DETAIL_CUP_ENGINE_HPP
#define QMC_DETAIL_CUP_ENGINE_HPP
#include "cupricer/cup.h"
#include "qmc/detail/moments.hpp"
#include <cmath>
#include <cstdio>
#include <limits>

#ifdef __CUDACC__
#define CUP_HD __host__ __device__
#else
#define CUP_HD
#endif

namespace qmc::cup_detail {

inline int32_t error(cup_error* e,int32_t status,const char* text) noexcept {
    if (e) {
        e->status=status;
        std::snprintf(e->message,sizeof(e->message),"%s",text);
    }
    return status;
}

CUP_HD inline bool finite(double x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

CUP_HD inline double sample(const cup_european_v1& o,double z,bool paired) {
    const double v=o.volatility*sqrt(o.expiry);
    if (v==0) {
        const double x=o.option_type==CUP_CALL
            ?o.forward-o.strike:o.strike-o.forward;
        return o.discount*(x>0?x:0);
    }

    const double drift=-.5*v*v;
    if (!finite(v)||!finite(drift))
        return std::numeric_limits<double>::quiet_NaN();

    const double a=o.forward*exp(drift+v*z);
    const double b=paired?o.forward*exp(drift-v*z):a;

    if (!finite(a)||!finite(b))
        return std::numeric_limits<double>::quiet_NaN();

    const double x=o.option_type==CUP_CALL?a-o.strike:o.strike-a;
    const double y=o.option_type==CUP_CALL?b-o.strike:o.strike-b;
    return o.discount*(.5*(x>0?x:0)+.5*(y>0?y:0));
}

#ifdef CUP_WITH_CUDA
int32_t gpu_create(int,void**,cup_error*) noexcept;
int32_t gpu_destroy(void*) noexcept;
int32_t gpu_price(
    void*,
    const cup_european_v1*,
    uint32_t,
    const cup_mc_config_v1&,
    qmc::detail::Moments*,
    cup_error*
);
#endif

}
#undef CUP_HD
#endif
