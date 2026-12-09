#ifndef QMC_DETAIL_CUP_STENCIL_HPP
#define QMC_DETAIL_CUP_STENCIL_HPP

#include "cupricer/cup_stencils.h"
#include "qmc/detail/cup_engine.hpp"

#ifdef __CUDACC__
#define CUP_S_HD __host__ __device__
#else
#define CUP_S_HD
#endif

namespace qmc::cup_detail {

CUP_S_HD inline bool stochastic(const cup_stencil_v1& s) {
    for (unsigned j = 0; j < s.leg_count; ++j) {
        if (s.legs[j].volatility > 0 && s.legs[j].expiry > 0)
            return true;
    }
    return false;
}

CUP_S_HD inline double stencil_sample(
    const cup_stencil_v1& s,
    double z,
    bool paired
) {
    const double anchor = sample(s.legs[0], z, paired);
    if (!finite(anchor))
        return anchor;

    double weights = s.coefficients[0];
    double difference = 0;

    for (unsigned j = 1; j < s.leg_count; ++j) {
        const double value = sample(s.legs[j], z, paired);
        if (!finite(value))
            return value;

        weights += s.coefficients[j];
        difference += s.coefficients[j] * (value - anchor);
    }

    return weights * anchor + difference;
}

#ifdef CUP_WITH_CUDA
int32_t stencil_gpu_create(int, void**, cup_error*) noexcept;
int32_t stencil_gpu_destroy(void*) noexcept;

int32_t stencil_gpu_evaluate(
    void*,
    const cup_stencil_v1*,
    uint32_t,
    const cup_mc_config_v1&,
    qmc::detail::Moments*,
    cup_error*
);
#endif

} // namespace qmc::cup_detail

#undef CUP_S_HD
#endif
