#include "qmc/pde.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/tree.hpp"
#include "qmc/bermudan.hpp"
#include "qmc/detail/pde_math.hpp"

#include <gtest/gtest.h>
#include <limits>

namespace {

qmc::PdeRequest put() {
    return {{100,100,.05,.2,1,qmc::OptionType::Put}};
}

qmc::PdeConfig grid(unsigned n) {
    qmc::PdeConfig c;
    c.space_steps=n;
    c.time_steps=n;
    return c;
}

} // namespace

TEST(PdeCPU, EuropeanSpatialRefinementAndCalls) {
    for (auto type:{
        qmc::OptionType::Call,
        qmc::OptionType::Put})
    {
        auto p=put();
        p.option.type=type;
        p.exercise=qmc::PdeExercise::European;

        const auto a=qmc::price_pde_cpu(p,grid(100));
        const auto b=qmc::price_pde_cpu(p,grid(400));
        ASSERT_TRUE(a.ok);
        ASSERT_TRUE(b.ok);

        const double exact=
            qmc::black_scholes_price(p.option);

        EXPECT_LT(
            std::abs(b.price-exact),
            std::abs(a.price-exact));
        EXPECT_NEAR(b.price,exact,.012);
        EXPECT_LT(b.residual,1e-11);
    }
}

TEST(PdeCPU, AmericanPutTreeAndObstacle) {
    const auto p=put();
    const auto r=qmc::price_pde_cpu(p,grid(800));
    ASSERT_TRUE(r.ok);

    qmc::TreeConfig t;
    t.steps=4096;
    t.exercise=qmc::ExerciseStyle::American;

    const auto tree=qmc::price_binomial(p.option,t);
    ASSERT_TRUE(tree.ok);
    EXPECT_NEAR(r.price,tree.price,.004);

    for (std::size_t i=0;i<r.grid.size();++i) {
        EXPECT_GE(
            r.grid[i],
            qmc::detail::intrinsic(
                p.option,
                r.s_max*i/(r.grid.size()-1)));

        if (i) {
            EXPECT_LE(r.grid[i],r.grid[i-1]+1e-9);
        }
    }
}

TEST(PdeCPU, PsorCrossCheckAndFailureIsReported) {
    const auto p=put();
    auto c=grid(200);

    const auto split=qmc::price_pde_cpu(p,c);
    ASSERT_TRUE(split.ok);

    c.solver=qmc::PdeSolver::Psor;
    const auto psor=qmc::price_pde_cpu(p,c);
    ASSERT_TRUE(psor.ok);

    EXPECT_LE(psor.residual,c.tolerance);
    EXPECT_GT(psor.max_iterations_used,0u);
    EXPECT_NEAR(split.price,psor.price,.001);

    c.max_iterations=1;
    c.tolerance=1e-15;

    EXPECT_EQ(
        qmc::price_pde_cpu(p,c).error,
        qmc::PdeError::NoConvergence);
}

TEST(PdeCPU, DomainAndTimeRefinementAreSeparate) {
    auto p=put();
    auto c=grid(400);
    c.time_steps=100;

    const auto a=qmc::price_pde_cpu(p,c);
    c.time_steps=800;
    const auto b=qmc::price_pde_cpu(p,c);

    ASSERT_TRUE(a.ok);
    ASSERT_TRUE(b.ok);
    EXPECT_NEAR(a.price,b.price,.003);

    c.s_max=600;
    c.space_steps=600;

    const auto bigger=qmc::price_pde_cpu(p,c);
    ASSERT_TRUE(bigger.ok);
    EXPECT_NEAR(b.price,bigger.price,.0005);

    c.rannacher=false;
    EXPECT_TRUE(qmc::price_pde_cpu(p,c).ok);
}

TEST(PdeCPU, CallLimitNegativeRatesAndDeterministicCases) {
    auto p=put();
    p.option.type=qmc::OptionType::Call;
    auto c=grid(400);

    const auto call=qmc::price_pde_cpu(p,c);
    ASSERT_TRUE(call.ok);
    EXPECT_NEAR(
        call.price,
        qmc::black_scholes_price(p.option),
        .012);

    p.option={130,100,-.1,.2,1,qmc::OptionType::Call};
    const auto negative=qmc::price_pde_cpu(p,c);
    ASSERT_TRUE(negative.ok);

    qmc::TreeConfig t;
    t.steps=2048;
    t.exercise=qmc::ExerciseStyle::American;
    const auto tree=qmc::price_binomial(p.option,t);
    ASSERT_TRUE(tree.ok);
    EXPECT_NEAR(negative.price,tree.price,.015);

    for (double rate:{-.1,.05}) {
        for (auto type:{
            qmc::OptionType::Call,
            qmc::OptionType::Put})
        {
            p.option={103,100,rate,0,1,type};
            const auto r=qmc::price_pde_cpu(p,c);
            ASSERT_TRUE(r.ok);

            EXPECT_DOUBLE_EQ(
                r.price,
                qmc::detail::deterministic(
                    p,p.option.spot));

            p.option.vol=.2;
            p.option.maturity=0;

            EXPECT_DOUBLE_EQ(
                qmc::price_pde_cpu(p,c).price,
                qmc::detail::intrinsic(p.option,103));
        }
    }
}

TEST(PdeCPU, RejectsMalformedAndNonfiniteRequests) {
    auto p=put();
    auto c=grid(100);

    p.option.vol=-1;
    EXPECT_EQ(
        qmc::price_pde_cpu(p,c).error,
        qmc::PdeError::InvalidContract);

    p=put();
    p.option.type=static_cast<qmc::OptionType>(9);
    EXPECT_FALSE(qmc::price_pde_cpu(p,c).ok);

    p=put();
    c.space_steps=3;
    EXPECT_EQ(
        qmc::price_pde_cpu(p,c).error,
        qmc::PdeError::InvalidConfig);

    c=grid(100);
    c.s_max=100;
    EXPECT_FALSE(qmc::price_pde_cpu(p,c).ok);

    c=grid(100);
    c.omega=2;
    EXPECT_FALSE(qmc::price_pde_cpu(p,c).ok);

    c=grid(100);
    c.tolerance=std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(qmc::price_pde_cpu(p,c).ok);

    c=grid(100);
    p.option.rate=-100;
    EXPECT_EQ(
        qmc::price_pde_cpu(p,c).error,
        qmc::PdeError::NumericalFailure);

    EXPECT_EQ(
        qmc::price_pde_cpu_batch({},c).error,
        qmc::PdeError::InvalidBatch);
}

TEST(PdeCPU, BatchAndScaleAndLowVolatilityStencil) {
    std::vector<qmc::PdeRequest> requests{put(),put()};
    requests[1].option.spot*=10;
    requests[1].option.strike*=10;

    const auto r=
        qmc::price_pde_cpu_batch(requests,grid(100));
    ASSERT_TRUE(r.ok);

    EXPECT_NEAR(
        r.values[0].price*10,
        r.values[1].price,
        1e-10);

    const auto scalar=
        qmc::price_pde_cpu(requests[0],grid(100));
    EXPECT_DOUBLE_EQ(scalar.price,r.values[0].price);

    auto p=put();
    p.option.vol=.001;
    const auto coeff=
        qmc::detail::coefficients(p.option,1);

    EXPECT_GE(coeff.a,0);
    EXPECT_GE(coeff.c,0);

    const auto low=qmc::price_pde_cpu(p,grid(100));
    ASSERT_TRUE(low.ok);
    EXPECT_GE(low.price,0);
}

TEST(PdeCPU, FrozenBermudanPolicyBelowAmericanWithinSamplingAllowance) {
    qmc::BermudanContract c;
    c.steps=64;
    c.exercise_steps={0,8,16,24,32,40,48,56};

    qmc::BermudanTrainingConfig train;
    train.n_paths=16384;
    const auto fit=qmc::train_bermudan(c,train);
    ASSERT_TRUE(fit.ok);

    qmc::BermudanValuationConfig v;
    v.n_paths=65536;
    v.workers=2;
    const auto lower=
        qmc::price_bermudan_cpu(fit.policy,v);
    ASSERT_TRUE(lower.ok);

    const auto american=
        qmc::price_pde_cpu({c.option},grid(400));
    ASSERT_TRUE(american.ok);

    EXPECT_LE(
        lower.price,
        american.price+5*lower.std_error+.015);
}
