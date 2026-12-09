#ifndef CUPRICER_STENCILS_H
#define CUPRICER_STENCILS_H

#include "cupricer/cup.h"

#define CUP_STENCIL_API_VERSION 1u
#define CUP_STENCIL_LEGS 3u

/*
 * One observation is a weighted sum of coupled European payoff observations.
 * payoff_paths in cup_mc_config_v1 is PER LEG.
 */
typedef struct cup_stencil_v1 {
    uint32_t struct_size, abi_version, leg_count, reserved;
    cup_european_v1 legs[CUP_STENCIL_LEGS];
    double coefficients[CUP_STENCIL_LEGS];
} cup_stencil_v1;

#ifdef __cplusplus
extern "C" {
#define CUP_RISK_NOEXCEPT noexcept
#else
#define CUP_RISK_NOEXCEPT
#endif

CUP_API uint32_t cup_stencil_api_version(void) CUP_RISK_NOEXCEPT;

/*
 * Signed estimate is returned in result.price; SE is nonnegative.
 * Same ownership, capacity, device and all-or-nothing rules as price_european.
 * Only leg_count slots are read.
 * All active legs share one normal observation.
 */
CUP_API int32_t cup_evaluate_stencils_v1(
    cup_context *,
    const cup_stencil_v1 *,
    uint64_t,
    const cup_mc_config_v1 *,
    cup_result_v1 *,
    uint64_t,
    uint32_t,
    cup_error *
) CUP_RISK_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#undef CUP_RISK_NOEXCEPT
#endif
