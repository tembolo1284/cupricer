#include "cupricer/cup.h"
#include "qmc/black_scholes.hpp"
#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace {
cup_context_config_v1 config(uint32_t backend=CUP_CPU,uint32_t workers=1) {
    return {
        sizeof(cup_context_config_v1),CUP_ABI_VERSION,
        backend,workers,0,0
    };
}

cup_mc_config_v1 mc() {
    return {sizeof(cup_mc_config_v1),CUP_ABI_VERSION,131072,43,1,0};
}

cup_european_v1 option(uint32_t kind=CUP_CALL) {
    return {
        sizeof(cup_european_v1),CUP_ABI_VERSION,
        100,100,.95,.2,1,kind,0
    };
}

struct Delete {
    void operator()(cup_context* p) const {
        EXPECT_EQ(cup_context_destroy(p),CUP_OK);
    }
};

using Context=std::unique_ptr<cup_context,Delete>;

Context create(uint32_t backend=CUP_CPU,uint32_t workers=1) {
    auto c=config(backend,workers);
    cup_context* p=nullptr;
    cup_error e{};
    EXPECT_EQ(cup_context_create_v1(&c,&p,&e),CUP_OK)<<e.message;
    return Context(p);
}

int32_t price(
    cup_context* c,
    const cup_european_v1& o,
    const cup_mc_config_v1& m,
    cup_result_v1& r
) {
    return cup_price_european_v1(c,&o,1,&m,&r,1,sizeof(r),nullptr);
}

double oracle(const cup_european_v1& o) {
    return o.discount*qmc::black_scholes_price({
        o.forward,o.strike,0,o.volatility,o.expiry,
        o.option_type==CUP_CALL?qmc::OptionType::Call:qmc::OptionType::Put
    });
}
}

TEST(CupCPU, DiscountedForwardCallsPutsAndNegativeRates) {
    auto c=create();
    ASSERT_TRUE(c);
    auto m=mc();

    for (double df:{.8,1.05}) for (auto kind:{CUP_CALL,CUP_PUT}) {
        auto o=option(kind);
        o.discount=df;
        cup_result_v1 r{};
        ASSERT_EQ(price(c.get(),o,m,r),CUP_OK);
        EXPECT_NEAR(r.price,oracle(o),6*r.standard_error+1e-10);
        EXPECT_EQ(r.observations,m.payoff_paths/2);
        EXPECT_EQ(r.actual_backend,CUP_CPU);
        EXPECT_EQ(r.abi_version,CUP_ABI_VERSION);
        EXPECT_EQ(r.fallback_status,CUP_OK);
    }
}

TEST(CupCPU, ExpiryZeroVolAndScaling) {
    auto c=create();
    ASSERT_TRUE(c);
    auto m=mc();

    for (bool expiry:{false,true}) {
        auto o=option();
        o.forward=110;
        if (expiry) o.expiry=0;
        else o.volatility=0;

        cup_result_v1 r{};
        ASSERT_EQ(price(c.get(),o,m,r),CUP_OK);
        EXPECT_DOUBLE_EQ(r.price,9.5);
        EXPECT_DOUBLE_EQ(r.standard_error,0);
    }

    auto o=option();
    cup_result_v1 a{},b{};
    ASSERT_EQ(price(c.get(),o,m,a),CUP_OK);
    o.discount*=2;
    ASSERT_EQ(price(c.get(),o,m,b),CUP_OK);
    EXPECT_DOUBLE_EQ(b.price,2*a.price);
    EXPECT_DOUBLE_EQ(b.standard_error,2*a.standard_error);
}

TEST(CupCPU, WorkerRepeatAndIndependentObservationCounts) {
    auto a=create(CUP_CPU,1),b=create(CUP_CPU,4);
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);

    auto o=option();
    auto m=mc();
    cup_result_v1 x{},y{},again{};
    ASSERT_EQ(price(a.get(),o,m,x),CUP_OK);
    ASSERT_EQ(price(b.get(),o,m,y),CUP_OK);
    ASSERT_EQ(price(a.get(),o,m,again),CUP_OK);

    EXPECT_DOUBLE_EQ(x.price,y.price);
    EXPECT_DOUBLE_EQ(x.standard_error,y.standard_error);
    EXPECT_DOUBLE_EQ(x.price,again.price);

    m.antithetic=0;
    ASSERT_EQ(price(a.get(),o,m,x),CUP_OK);
    EXPECT_EQ(x.observations,m.payoff_paths);
    EXPECT_NEAR(x.price,oracle(o),6*x.standard_error);
}

TEST(CupCPU, InvalidRequestsLeaveEveryOutputUntouched) {
    auto c=create();
    ASSERT_TRUE(c);
    auto m=mc();
    std::array<cup_european_v1,2> o{option(),option(CUP_PUT)};
    std::array<cup_result_v1,2> r{},before{};

    std::memset(r.data(),0x5a,sizeof(r));
    before=r;

    auto call=[&](uint64_t capacity,uint32_t size) {
        return cup_price_european_v1(
            c.get(),o.data(),2,&m,r.data(),capacity,size,nullptr
        );
    };

    o[1].forward=-1;
    EXPECT_EQ(call(2,sizeof(r[0])),CUP_INVALID_ARGUMENT);
    EXPECT_EQ(std::memcmp(r.data(),before.data(),sizeof(r)),0);

    o[1]=option();
    EXPECT_EQ(call(1,sizeof(r[0])),CUP_INVALID_ARGUMENT);
    EXPECT_EQ(call(2,1),CUP_ABI_MISMATCH);

    o[1].abi_version=999;
    EXPECT_EQ(call(2,sizeof(r[0])),CUP_ABI_MISMATCH);

    o[1]=option();
    m.payoff_paths=3;
    EXPECT_EQ(call(2,sizeof(r[0])),CUP_INVALID_ARGUMENT);

    m=mc();
    m.reserved=1;
    EXPECT_EQ(call(2,sizeof(r[0])),CUP_INVALID_ARGUMENT);
    EXPECT_EQ(std::memcmp(r.data(),before.data(),sizeof(r)),0);
}

TEST(CupCPU, ContextValidationAndErrorMessages) {
    cup_error e{};
    cup_context* p=nullptr;
    auto c=config();

    EXPECT_EQ(cup_abi_version(),1u);
    EXPECT_EQ(cup_context_destroy(nullptr),CUP_OK);

    c.abi_version=9;
    EXPECT_EQ(cup_context_create_v1(&c,&p,&e),CUP_ABI_MISMATCH);
    EXPECT_EQ(p,nullptr);
    EXPECT_NE(e.message[0],'\0');

    c=config();
    c.device_index=-1;
    EXPECT_EQ(cup_context_create_v1(&c,&p,&e),CUP_INVALID_ARGUMENT);

    c=config();
    c.backend=9;
    EXPECT_EQ(cup_context_create_v1(&c,&p,&e),CUP_INVALID_ARGUMENT);
    EXPECT_EQ(cup_context_create_v1(nullptr,&p,&e),CUP_INVALID_ARGUMENT);
    EXPECT_EQ(cup_context_create_v1(&c,nullptr,&e),CUP_INVALID_ARGUMENT);
}

TEST(CupCPU, MaximumBatchAndNumericalFailure) {
    auto c=create();
    ASSERT_TRUE(c);
    auto m=mc();
    m.payoff_paths=4;

    std::array<cup_european_v1,CUP_MAX_BATCH> o;
    std::array<cup_result_v1,CUP_MAX_BATCH> r{};
    o.fill(option());

    EXPECT_EQ(
        cup_price_european_v1(
            c.get(),o.data(),o.size(),&m,r.data(),r.size(),
            sizeof(r[0]),nullptr
        ),
        CUP_OK
    );

    auto bad=option();
    bad.volatility=std::numeric_limits<double>::max();
    cup_result_v1 result{};
    EXPECT_EQ(price(c.get(),bad,m,result),CUP_NUMERICAL_FAILURE);

    bad.forward=std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(price(c.get(),bad,m,result),CUP_INVALID_ARGUMENT);
}

#ifndef CUP_TEST_CUDA

TEST(CupCPU, ExplicitCudaFailsAndAutoReportsCpuFallback) {
    auto c=config(CUP_CUDA);
    cup_context* p=nullptr;
    cup_error e{};

    EXPECT_EQ(cup_context_create_v1(&c,&p,&e),CUP_NOT_BUILT);
    EXPECT_EQ(p,nullptr);

    auto automatic=create(CUP_AUTO);
    ASSERT_TRUE(automatic);
    auto m=mc();
    auto o=option();
    cup_result_v1 r{};
    ASSERT_EQ(price(automatic.get(),o,m,r),CUP_OK);
    EXPECT_EQ(r.requested_backend,CUP_AUTO);
    EXPECT_EQ(r.actual_backend,CUP_CPU);
    EXPECT_EQ(r.fallback_status,CUP_NOT_BUILT);
}

#else

TEST(CupGPU, StatisticalAgreementReuseAndTinyBatches) {
    auto cpu=create(),gpu=create(CUP_CUDA);
    ASSERT_TRUE(cpu);
    ASSERT_TRUE(gpu);

    for (bool paired:{false,true}) for (auto kind:{CUP_CALL,CUP_PUT}) {
        auto m=mc();
        m.antithetic=paired;
        auto o=option(kind);
        cup_result_v1 a{},b{},repeat{};

        ASSERT_EQ(price(cpu.get(),o,m,a),CUP_OK);
        ASSERT_EQ(price(gpu.get(),o,m,b),CUP_OK);
        ASSERT_EQ(price(gpu.get(),o,m,repeat),CUP_OK);

        EXPECT_EQ(b.actual_backend,CUP_CUDA);
        EXPECT_DOUBLE_EQ(b.price,repeat.price);
        EXPECT_NEAR(b.price,oracle(o),6*b.standard_error+1e-10);
        EXPECT_NEAR(
            a.price,b.price,
            6*std::hypot(a.standard_error,b.standard_error)+1e-10
        );
    }

    for (uint64_t paths:{4,258,1024}) {
        auto m=mc();
        m.payoff_paths=paths;
        auto o=option();
        o.volatility=0;
        cup_result_v1 r{};
        ASSERT_EQ(price(gpu.get(),o,m,r),CUP_OK);
        EXPECT_DOUBLE_EQ(r.price,0);
        EXPECT_DOUBLE_EQ(r.standard_error,0);
    }

    std::array<cup_european_v1,CUP_MAX_BATCH> options;
    std::array<cup_result_v1,CUP_MAX_BATCH> results{};
    options.fill(option());
    auto m=mc();
    m.payoff_paths=4;

    EXPECT_EQ(
        cup_price_european_v1(
            gpu.get(),options.data(),options.size(),&m,
            results.data(),results.size(),sizeof(results[0]),nullptr
        ),
        CUP_OK
    );
}
#endif
