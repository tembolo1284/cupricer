#include "qmc/dual.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/tree.hpp"
#include "qmc/detail/dual_sample.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>

namespace {
qmc::BermudanPolicy fitted(bool european=false) {
    qmc::BermudanContract c;c.steps=64;
    c.exercise_steps=european?std::vector<std::uint32_t>{}:
        std::vector<std::uint32_t>{0,8,16,24,32,40,48,56};
    qmc::BermudanTrainingConfig t;t.n_paths=8192;
    auto f=qmc::train_bermudan(c,t);
    if (!f.ok) throw std::runtime_error("test policy training failed");
    return f.policy;
}
struct Inner {
    std::uint64_t seed,id,dates;
    qmc::detail::CpuNormal operator()(std::size_t date) const { return {seed,id*dates+date}; }
};
}
TEST(DualCPU, MaturityOnlyBoundsAreAnalyticAndGapIsZero) {
    auto p=fitted(true);qmc::DualConfig c;c.outer_paths=1024;c.inner_paths=8;
    const auto r=qmc::bermudan_bounds_cpu(p,c);ASSERT_TRUE(r.ok);
    const double exact=qmc::black_scholes_price(p.contract.option);
    EXPECT_NEAR(r.lower.value,exact,1e-12);EXPECT_NEAR(r.upper.value,exact,1e-12);
    EXPECT_LT(r.lower.std_error,1e-12);EXPECT_LT(r.upper.std_error,1e-12);
    EXPECT_DOUBLE_EQ(r.gap.value,0);EXPECT_DOUBLE_EQ(r.gap.std_error,0);
    EXPECT_GT(r.raw_policy.std_error,0);
}
TEST(DualCPU, TerminalUsesAnalyticConditionalExpectationWithoutInnerDraws) {
    auto p=fitted(true);
    struct ForbiddenInner {
        qmc::detail::CpuNormal operator()(std::size_t) { throw std::runtime_error("unexpected inner draw"); }
    } inner;
    qmc::detail::CpuNormal outer{43,7};
    const qmc::detail::BermudanView v{p.contract.option,p.contract.steps,nullptr,0};
    const auto x=qmc::detail::dual_sample(v,8,outer,inner);
    EXPECT_NEAR(x.upper,qmc::black_scholes_price(p.contract.option),1e-12);
}
TEST(DualCPU, RawPolicyMatchesStandaloneAndInnerBudgetPreservesOuterPaths) {
    const auto p=fitted();qmc::DualConfig c;c.outer_paths=2048;c.inner_paths=8;
    const auto a=qmc::bermudan_bounds_cpu(p,c);ASSERT_TRUE(a.ok);
    qmc::BermudanValuationConfig v;v.n_paths=c.outer_paths;v.seed=c.outer_seed;v.antithetic=false;
    const auto raw=qmc::price_bermudan_cpu(p,v);ASSERT_TRUE(raw.ok);
    EXPECT_NEAR(a.raw_policy.value,raw.price,1e-12);
    EXPECT_NEAR(a.raw_policy.std_error,raw.std_error,1e-12);
    c.inner_paths=32;const auto b=qmc::bermudan_bounds_cpu(p,c);ASSERT_TRUE(b.ok);
    EXPECT_DOUBLE_EQ(a.raw_policy.value,b.raw_policy.value);
    EXPECT_DOUBLE_EQ(a.raw_policy.std_error,b.raw_policy.std_error);
    // Check exact pathwise policy replay, not just agreement in expectation.
    qmc::detail::BermudanView view{p.contract.option,p.contract.steps,p.rules.data(),p.rules.size()};
    for (std::uint64_t id=0;id<16;++id) {
        qmc::detail::CpuNormal x{43,id},y{43,id};Inner inner{44,id,p.rules.size()+1};
        const auto d=qmc::detail::dual_sample(view,8,x,inner);
        EXPECT_DOUBLE_EQ(d.raw_policy,qmc::detail::bermudan_sample(view,false,y));
        EXPECT_GE(d.upper,d.lower);
    }
}
TEST(DualCPU, IndependentBoundsSurroundAlignedTreeWithSamplingAllowance) {
    const auto p=fitted();qmc::DualConfig c;c.outer_paths=16384;c.inner_paths=64;c.workers=4;
    const auto r=qmc::bermudan_bounds_cpu(p,c);ASSERT_TRUE(r.ok);
    qmc::TreeConfig t;t.steps=2048;t.exercise=qmc::ExerciseStyle::Bermudan;
    for (auto i:p.contract.exercise_steps) t.exercise_steps.push_back(i*32);
    const auto reference=qmc::price_binomial(p.contract.option,t);ASSERT_TRUE(reference.ok);
    EXPECT_LE(r.lower.value,reference.price+6*r.lower.std_error+.002);
    EXPECT_GE(r.upper.value,reference.price-6*r.upper.std_error-.002);
    EXPECT_GE(r.gap.value,0);
    EXPECT_LT(r.gap.value,.25);
    EXPECT_NEAR(r.terminal_martingale.value,0,6*r.terminal_martingale.std_error+1e-12);
    EXPECT_LT(r.lower.std_error,r.raw_policy.std_error);
}
TEST(DualCPU, ConditionalCenteringAtSeveralStartingStates) {
    const auto p=fitted();qmc::detail::BermudanView v{p.contract.option,p.contract.steps,p.rules.data(),p.rules.size()};
    const unsigned date=3;const double dt=.125,drift=(.05-.5*.2*.2)*dt,vol=.2*std::sqrt(dt);
    for (double spot:{80.,100.,120.}) {
        qmc::detail::Moments increments;
        for (std::uint64_t id=0;id<16384;++id) {
            qmc::detail::CpuNormal outer{123,id},inner{456,id};
            const double target=qmc::detail::dual_surrogate(v,date,spot*std::exp(drift+vol*outer()));
            double conditional=0;
            for (unsigned k=0;k<4;++k) {
                const double z=inner();
                conditional+=(.5*qmc::detail::dual_surrogate(v,date,spot*std::exp(drift+vol*z))+
                              .5*qmc::detail::dual_surrogate(v,date,spot*std::exp(drift-vol*z)))/4;
            }
            increments.add(target-conditional);
        }
        EXPECT_NEAR(increments.mean,0,6*increments.standard_error()+1e-12);
    }
}
TEST(DualCPU, DeterministicPoorPolicyProducesARealPositiveGap) {
    qmc::BermudanPolicy p;
    p.contract={{120,100,.05,0,1,qmc::OptionType::Call},4,{0,2}};
    p.training_paths=2;p.training_seed=42;
    for (unsigned step:{0u,2u}) {
        qmc::ExerciseRule r;r.step=step;r.enabled=true;r.regression_paths=2;p.rules.push_back(r);
    }
    qmc::DualConfig c;c.outer_paths=32;c.inner_paths=8;
    const auto r=qmc::bermudan_bounds_cpu(p,c);ASSERT_TRUE(r.ok);
    EXPECT_NEAR(r.lower.value,20,1e-12);
    EXPECT_NEAR(r.upper.value,qmc::black_scholes_price(p.contract.option),1e-12);
    EXPECT_GT(r.gap.value,4);
    EXPECT_LT(r.gap.std_error,1e-12);
}
TEST(DualCPU, WorkerCountAndRepeatAreBitwiseStable) {
    const auto p=fitted();qmc::DualConfig c;c.outer_paths=512;c.inner_paths=8;
    const auto a=qmc::bermudan_bounds_cpu(p,c);c.workers=4;
    const auto b=qmc::bermudan_bounds_cpu(p,c),d=qmc::bermudan_bounds_cpu(p,c);
    ASSERT_TRUE(a.ok);ASSERT_TRUE(b.ok);ASSERT_TRUE(d.ok);
    EXPECT_DOUBLE_EQ(a.lower.value,b.lower.value);EXPECT_DOUBLE_EQ(a.upper.value,b.upper.value);
    EXPECT_DOUBLE_EQ(a.gap.std_error,b.gap.std_error);EXPECT_DOUBLE_EQ(b.upper.value,d.upper.value);
}
TEST(DualStatistics, PairedGapIncludesCovarianceAndIsNotClamped) {
    qmc::detail::DualMoments x;
    x.add({1,2,0,1});x.add({2,3,0,2});x.add({3,4,0,3});
    const auto r=qmc::detail::summarize_dual(x,3);ASSERT_TRUE(r.ok);
    EXPECT_GT(r.lower.std_error,0);EXPECT_GT(r.upper.std_error,0);
    EXPECT_DOUBLE_EQ(r.gap.value,1);EXPECT_DOUBLE_EQ(r.gap.std_error,0);
    qmc::detail::DualMoments negative;negative.add({2,1,0,2});negative.add({2,1,0,2});
    EXPECT_DOUBLE_EQ(qmc::detail::summarize_dual(negative,2).gap.value,-1);
}
TEST(DualCPU, RejectsSeedReuseMalformedPolicyAndBadBudgets) {
    auto p=fitted();qmc::DualConfig c;
    c.inner_seed=c.outer_seed;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::ReusedSeed);
    c={};c.outer_seed=p.training_seed;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::ReusedSeed);
    c={};c.inner_seed=p.training_seed;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::ReusedSeed);
    c={};c.inner_paths=3;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::InvalidConfig);
    c={};c.outer_paths=1;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::InvalidConfig);
    c={};p.rules[0].scale=0;EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::InvalidPolicy);
    p=fitted();p.contract.option.vol=1e308;c.outer_paths=2;c.inner_paths=2;
    EXPECT_EQ(qmc::bermudan_bounds_cpu(p,c).error,qmc::DualError::NumericalFailure);
}

TEST(DualMath, EuropeanConditionalMatchesIndependentOracle) {
    for (double spot:{70.,100.,150.}) for (double rate:{-.05,.05})
        for (double vol:{0.,.2}) for (auto type:{qmc::OptionType::Call,qmc::OptionType::Put}) {
            qmc::OptionSpec o{spot,100,rate,vol,.25,type};
            EXPECT_NEAR(qmc::detail::euro_value(o,spot,o.maturity),
                        qmc::black_scholes_price(o),1e-11);
        }
}
TEST(DualCPU, NegativeRateCallAndNoTimeZeroMatchTheSchedule) {
    qmc::BermudanContract c;
    c.option={110,100,-.05,.2,1,qmc::OptionType::Call};
    c.steps=64;c.exercise_steps={8,16,24,32,40,48,56};
    qmc::BermudanTrainingConfig training;training.n_paths=16384;
    const auto f=qmc::train_bermudan(c,training);ASSERT_TRUE(f.ok);
    qmc::DualConfig cfg;cfg.outer_paths=8192;cfg.inner_paths=32;cfg.workers=4;
    const auto r=qmc::bermudan_bounds_cpu(f.policy,cfg);ASSERT_TRUE(r.ok);
    qmc::TreeConfig t;t.steps=2048;t.exercise=qmc::ExerciseStyle::Bermudan;
    for (auto i:c.exercise_steps)t.exercise_steps.push_back(i*32);
    const auto ref=qmc::price_binomial(c.option,t);ASSERT_TRUE(ref.ok);
    EXPECT_LE(r.lower.value,ref.price+6*r.lower.std_error+.004);
    EXPECT_GE(r.upper.value,ref.price-6*r.upper.std_error-.004);
    EXPECT_GE(r.gap.value,0);
}
