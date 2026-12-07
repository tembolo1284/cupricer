#include "qmc/dual.hpp"
#include "qmc/black_scholes.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>

namespace {
qmc::BermudanPolicy fit(bool european=false) {
    qmc::BermudanContract c;c.steps=64;c.exercise_steps=european?std::vector<std::uint32_t>{}:
        std::vector<std::uint32_t>{0,8,16,24,32,40,48,56};
    qmc::BermudanTrainingConfig t;t.n_paths=8192;
    auto f=qmc::train_bermudan(c,t);if (!f.ok) throw std::runtime_error("fit failed");return f.policy;
}
}
TEST(DualGPU, MaturityOnlyHasExactConditionalBounds) {
    const auto p=fit(true);qmc::DualConfig c;c.outer_paths=1024;c.inner_paths=8;
    qmc::DualWorkspace w;const auto r=w.price(p,c);ASSERT_TRUE(r.ok);
    EXPECT_NEAR(r.lower.value,qmc::black_scholes_price(p.contract.option),1e-10);
    EXPECT_NEAR(r.upper.value,r.lower.value,1e-10);EXPECT_DOUBLE_EQ(r.gap.value,0);
}
TEST(DualGPU, StatisticalAgreementAndGeometryAndReuse) {
    const auto p=fit();qmc::DualWorkspace w;qmc::DualConfig c;c.outer_paths=1024;c.inner_paths=16;
    for (unsigned repeat=0;repeat<2;++repeat) {
        c.outer_seed=43+2*repeat;c.inner_seed=44+2*repeat;
        const auto cpu=qmc::bermudan_bounds_cpu(p,c);c.blocks=1;const auto a=w.price(p,c);
        c.blocks=17;const auto b=w.price(p,c),again=w.price(p,c);
        ASSERT_TRUE(cpu.ok);ASSERT_TRUE(a.ok);ASSERT_TRUE(b.ok);ASSERT_TRUE(again.ok);
        EXPECT_NEAR(cpu.lower.value,b.lower.value,6*std::hypot(cpu.lower.std_error,b.lower.std_error)+1e-8);
        EXPECT_NEAR(cpu.upper.value,b.upper.value,6*std::hypot(cpu.upper.std_error,b.upper.std_error)+1e-8);
        EXPECT_NEAR(a.lower.value,b.lower.value,1e-10);EXPECT_NEAR(a.upper.value,b.upper.value,1e-10);
        EXPECT_DOUBLE_EQ(b.upper.value,again.upper.value);EXPECT_DOUBLE_EQ(b.gap.std_error,again.gap.std_error);
        EXPECT_GE(b.gap.value,0);
    }
    const auto maturity=fit(true);
    for (std::size_t n:{2u,129u,512u}) {
        c.outer_paths=n;EXPECT_TRUE(w.price(maturity,c).ok);EXPECT_TRUE(w.price(p,c).ok);
    }
}
TEST(DualGPU, DeterministicPolicyAndValidation) {
    auto p=fit();p.contract.option.vol=0;
    qmc::DualWorkspace w;qmc::DualConfig c;c.outer_paths=129;c.inner_paths=8;
    const auto cpu=qmc::bermudan_bounds_cpu(p,c),gpu=w.price(p,c);ASSERT_TRUE(cpu.ok);ASSERT_TRUE(gpu.ok);
    EXPECT_NEAR(cpu.lower.value,gpu.lower.value,1e-10);EXPECT_NEAR(cpu.upper.value,gpu.upper.value,1e-10);
    c.inner_paths=3;EXPECT_EQ(w.price(p,c).error,qmc::DualError::InvalidConfig);
    c={};c.inner_seed=c.outer_seed;EXPECT_EQ(w.price(p,c).error,qmc::DualError::ReusedSeed);
}
