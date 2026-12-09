#ifndef QMC_DETAIL_CUP_CONTEXT_HPP
#define QMC_DETAIL_CUP_CONTEXT_HPP

#include "cupricer/cup.h"
#include <mutex>

struct cup_context {
    uint32_t requested{}, actual{}, workers{};
    int32_t fallback{}, device{};
    void* gpu{};
    void* stencil_gpu{};
    std::mutex mutex;
};

#endif
