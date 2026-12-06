#include "qmc/bermudan.hpp"
#include "qmc/black_scholes.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {
qmc::BermudanTrainingResult trained(bool european=false, qmc::OptionType type=qmc::OptionType::Put) {
    qmc::BermudanContract c;
    c.option.type=type;
    if (european) c.exercise_steps.clear();
    qmc::BermudanTrainingConfig t; t.n_paths=16384;
    return qmc::train_bermudan(c,t);
}
}

TEST(BermudanGPU, FixedPolicyAgreesStatisticallyWithCPU) {
    qmc::BermudanWorkspace gpu;
    for (auto type:{qmc::OptionType::Call,qmc::OptionType::Put}) {
        const auto t=trained(false,type); ASSERT_TRUE(t.ok);
        for (bool paired:{false,true}) {
            qmc::BermudanValuationConfig v; v.n_paths=65536; v.antithetic=paired;
            const auto a=qmc::price_bermudan_cpu(t.policy,v), b=gpu.price(t.policy,v);
            ASSERT_TRUE(a.ok && b.ok);
            EXPECT_NEAR(a.price,b.price,6*std::hypot(a.std_error,b.std_error));
            EXPECT_EQ(b.n_observations,paired ? v.n_paths/2 : v.n_paths);
        }
    }
}

TEST(BermudanGPU, GeometryAndPartialBlocksPreserveSampling) {
    const auto t=trained(); ASSERT_TRUE(t.ok);
    qmc::BermudanWorkspace gpu;
    qmc::BermudanValuationConfig v; v.n_paths=8194; v.blocks=3;
    const auto ref=gpu.price(t.policy,v); ASSERT_TRUE(ref.ok);
    for (unsigned threads:{32u,64u,128u,256u}) {
        for (unsigned blocks:{1u,7u,0u}) {
            v.threads_per_block=threads; v.blocks=blocks;
            const auto r=gpu.price(t.policy,v); ASSERT_TRUE(r.ok);
            EXPECT_NEAR(ref.price,r.price,1e-10);
            EXPECT_NEAR(ref.std_error,r.std_error,1e-11);
        }
    }
    v.n_paths=4; const auto small=gpu.price(t.policy,v);
    ASSERT_TRUE(small.ok); EXPECT_EQ(small.n_observations,2u);
}

TEST(BermudanGPU, WorkspaceGrowthAndDeterministicExercise) {
    qmc::BermudanContract c; c.option.spot=80; c.option.vol=0; c.exercise_steps={0};
    qmc::BermudanTrainingConfig cfg; cfg.n_paths=16;
    auto t=qmc::train_bermudan(c,cfg); ASSERT_TRUE(t.ok);
    qmc::BermudanWorkspace gpu; qmc::BermudanValuationConfig v; v.n_paths=258;
    auto a=gpu.price(t.policy,v); ASSERT_TRUE(a.ok);
    EXPECT_DOUBLE_EQ(a.price,20); EXPECT_DOUBLE_EQ(a.std_error,0);
    c.exercise_steps={0,5,10,15,20,25,30,35,40,45};
    t=qmc::train_bermudan(c,cfg); ASSERT_TRUE(t.ok);
    v.blocks=11; auto b=gpu.price(t.policy,v); ASSERT_TRUE(b.ok);
    EXPECT_DOUBLE_EQ(b.price,20); EXPECT_DOUBLE_EQ(b.std_error,0);
    c.exercise_steps.clear(); t=qmc::train_bermudan(c,cfg); ASSERT_TRUE(t.ok);
    v.blocks=1; auto d=gpu.price(t.policy,v); ASSERT_TRUE(d.ok);
    EXPECT_NEAR(d.price,100*std::exp(-.05)-80,1e-11);
}

TEST(BermudanGPU, EuropeanReferenceAcrossSeeds) {
    const auto t=trained(true); ASSERT_TRUE(t.ok);
    qmc::BermudanWorkspace gpu;
    for (std::uint64_t seed:{100u,101u,102u}) {
        qmc::BermudanValuationConfig v; v.n_paths=65536; v.seed=seed;
        const auto r=gpu.price(t.policy,v); ASSERT_TRUE(r.ok);
        EXPECT_NEAR(r.price,qmc::black_scholes_price(t.policy.contract.option),6*r.std_error);
    }
}

TEST(BermudanGPU, RejectsBadRequestsBeforeLaunch) {
    auto t=trained(); ASSERT_TRUE(t.ok);
    qmc::BermudanWorkspace gpu;
    qmc::BermudanValuationConfig v; v.seed=t.policy.training_seed;
    EXPECT_EQ(gpu.price(t.policy,v).error,qmc::BermudanError::ReusedTrainingSeed);
    v={}; v.threads_per_block=512;
    EXPECT_EQ(gpu.price(t.policy,v).error,qmc::BermudanError::InvalidValuationConfig);
    v={}; t.policy.rules[0].coefficients[0]=std::numeric_limits<double>::infinity();
    EXPECT_EQ(gpu.price(t.policy,v).error,qmc::BermudanError::InvalidPolicy);
}
