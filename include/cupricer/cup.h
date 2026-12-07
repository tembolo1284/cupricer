#ifndef CUPRICER_CUP_H
#define CUPRICER_CUP_H
#include <stdint.h>
#if defined(_WIN32)
# if defined(CUP_BUILD)
#  define CUP_API __declspec(dllexport)
# else
#  define CUP_API __declspec(dllimport)
# endif
#else
# define CUP_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
#define CUP_NOEXCEPT noexcept
extern "C" {
#else
#define CUP_NOEXCEPT
#endif
#define CUP_ABI_VERSION 1u
#define CUP_MAX_BATCH 256u
#define CUP_CPU 0u
#define CUP_CUDA 1u
#define CUP_AUTO 2u
#define CUP_CALL 0u
#define CUP_PUT 1u
#define CUP_OK 0
#define CUP_INVALID_ARGUMENT 1
#define CUP_ABI_MISMATCH 2
#define CUP_NOT_BUILT 3
#define CUP_CUDA_FAILURE 4
#define CUP_OUT_OF_MEMORY 5
#define CUP_NUMERICAL_FAILURE 6
#define CUP_BUSY 7
#define CUP_INTERNAL_ERROR 8

/* Status constants use int32_t; backend/type constants use uint32_t. */
typedef struct cup_context cup_context;

typedef struct cup_error {
    int32_t status;
    char message[256];
} cup_error;

typedef struct cup_context_config_v1 {
    uint32_t struct_size, abi_version;
    uint32_t backend, workers;
    int32_t device_index;
    uint32_t reserved;
} cup_context_config_v1;

typedef struct cup_mc_config_v1 {
    uint32_t struct_size, abi_version;
    uint64_t payoff_paths, seed;
    uint32_t antithetic, reserved;
} cup_mc_config_v1;

/* E[discount * max(sign * (F_T - strike), 0)], per unit quantity. */
typedef struct cup_european_v1 {
    uint32_t struct_size, abi_version;
    double forward, strike, discount, volatility, expiry;
    uint32_t option_type, reserved;
} cup_european_v1;

typedef struct cup_result_v1 {
    uint32_t struct_size, abi_version;
    double price, standard_error;
    uint64_t observations, payoff_paths;
    uint32_t requested_backend, actual_backend;
    int32_t fallback_status;
    uint32_t reserved;
} cup_result_v1;

CUP_API uint32_t cup_abi_version(void) CUP_NOEXCEPT;

CUP_API int32_t cup_context_create_v1(
    const cup_context_config_v1*,
    cup_context**,
    cup_error*
) CUP_NOEXCEPT;

/* Always consumes a valid handle, including on a CUDA cleanup error.
   Destroy(NULL) succeeds. No simultaneous destroy/use is permitted. */
CUP_API int32_t cup_context_destroy(cup_context*) CUP_NOEXCEPT;

/* Outputs remain unchanged on failure. result_size must equal sizeof(*results).
   All pointers and arrays must refer to valid, non-overlapping storage.
   Error storage may be NULL. A context permits one in-flight call. */
CUP_API int32_t cup_price_european_v1(
    cup_context*,
    const cup_european_v1*,
    uint64_t count,
    const cup_mc_config_v1*,
    cup_result_v1*,
    uint64_t capacity,
    uint32_t result_size,
    cup_error*
) CUP_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef CUP_NOEXCEPT
#endif
