#include "qmc/bermudan.hpp"
#include "qmc/tree.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/detail/bermudan_sample.hpp"
#include "qmc/detail/least_squares.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>

namespace {
qmc::OptionSpec put() { return {100,100,.05,.2,1,qmc::OptionType::Put}; }
qmc::TreeConfig grid(qmc::ExerciseStyle s, unsigned n=500) {
    qmc::TreeConfig c; c.steps=n; c.exercise=s; return c;
}
qmc::BermudanTrainingResult fit(qmc::BermudanContract c={}) {
    qmc::BermudanTrainingConfig t; t.n_paths=32768;
    return qmc::train_bermudan(c,t);
}
struct ZeroNormal {
    unsigned calls{};
    double operator()() { ++calls; return 0; }
};
}

TEST(Tree, EuropeanConvergesToBlackScholes) {
    for (auto type:{qmc::OptionType::Call,qmc::OptionType::Put}) {
        auto o=put(); o.type=type;
        const auto a=qmc::price_binomial(o,grid(qmc::ExerciseStyle::European,2000));
        ASSERT_TRUE(a.ok);
        EXPECT_NEAR(a.price,qmc::black_scholes_price(o),.002);
    }
}

TEST(Tree, ExerciseOrderingOnCommonGrid) {
    const auto o=put();
    auto c=grid(qmc::ExerciseStyle::European);
    const auto e=qmc::price_binomial(o,c);
    c.exercise=qmc::ExerciseStyle::Bermudan; c.exercise_steps={100,200,300,400};
    const auto b=qmc::price_binomial(o,c);
    const auto a=qmc::price_binomial(o,grid(qmc::ExerciseStyle::American));
    ASSERT_TRUE(e.ok && b.ok && a.ok);
    EXPECT_LE(e.price,b.price); EXPECT_LE(b.price,a.price);
    EXPECT_GT(b.price,e.price+.1);
}

TEST(Tree, AmericanPutBenchmarkAndRefinement) {
    const auto a=qmc::price_binomial(put(),grid(qmc::ExerciseStyle::American,1000));
    const auto b=qmc::price_binomial(put(),grid(qmc::ExerciseStyle::American,2000));
    ASSERT_TRUE(a.ok && b.ok);
    EXPECT_NEAR(b.price,6.090,.003); EXPECT_NEAR(a.price,b.price,.003);
}

TEST(Tree, NonDividendCallHasNoEarlyExercisePremium) {
    auto o=put(); o.type=qmc::OptionType::Call;
    auto e=qmc::price_binomial(o,grid(qmc::ExerciseStyle::European));
    auto a=qmc::price_binomial(o,grid(qmc::ExerciseStyle::American));
    ASSERT_TRUE(e.ok && a.ok); EXPECT_NEAR(e.price,a.price,1e-11);
}

TEST(Tree, DeterministicAndExpiryCases) {
    auto o=put(); o.vol=0; o.spot=80;
    auto a=qmc::price_binomial(o,grid(qmc::ExerciseStyle::American));
    ASSERT_TRUE(a.ok); EXPECT_DOUBLE_EQ(a.price,20);
    auto c=grid(qmc::ExerciseStyle::Bermudan); c.exercise_steps={250};
    auto b=qmc::price_binomial(o,c);
    ASSERT_TRUE(b.ok); EXPECT_NEAR(b.price,100*std::exp(-.05*.5)-80,1e-12);
    o.maturity=0;
    auto e=qmc::price_binomial(o,c);
    ASSERT_TRUE(e.ok); EXPECT_DOUBLE_EQ(e.price,20);
}

TEST(Tree, RejectsInvalidRequestsAndProbability) {
    auto o=put(); auto c=grid(qmc::ExerciseStyle::Bermudan);
    for (auto dates:{std::vector<std::uint32_t>{10,10}, {20,10}, {500}}) {
        c.exercise_steps=dates;
        EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidExerciseSchedule);
    }
    c=grid(qmc::ExerciseStyle::European); c.exercise_steps={0};
    EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidExerciseSchedule);
    c=grid(qmc::ExerciseStyle::European,0);
    EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidSteps);
    c=grid(qmc::ExerciseStyle::European,1); o.rate=2;
    EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidProbability);
    o=put(); o.vol=-.1;
    EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidContract);
    o=put(); c.exercise=static_cast<qmc::ExerciseStyle>(255);
    EXPECT_EQ(qmc::price_binomial(o,c).error,qmc::TreeError::InvalidExerciseStyle);
}

TEST(BermudanQR, RecoversKnownPolynomial) {
    std::vector<double> x,y;
    for (int i=-20; i<=20; ++i) {
        const double v=i/10.0;
        x.push_back(v); y.push_back(3-2*v+.5*v*v+.125*v*v*v);
    }
    std::array<double,4> b{};
    ASSERT_TRUE(qmc::detail::qr_fit(x,y,3,b));
    EXPECT_NEAR(b[0],3,1e-12); EXPECT_NEAR(b[1],-2,1e-12);
    EXPECT_NEAR(b[2],.5,1e-12); EXPECT_NEAR(b[3],.125,1e-12);
}

TEST(BermudanQR, DetectsDeficientDesign) {
    std::vector<double> x(8,0),y(8,7);
    std::array<double,4> b{};
    EXPECT_FALSE(qmc::detail::qr_fit(x,y,2,b));
    ASSERT_TRUE(qmc::detail::qr_fit(x,y,0,b)); EXPECT_NEAR(b[0],7,1e-12);
}

TEST(BermudanCPU, EuropeanScheduleMatchesAnalytic) {
    qmc::BermudanContract c; c.exercise_steps.clear();
    const auto trained=fit(c); ASSERT_TRUE(trained.ok);
    qmc::BermudanValuationConfig v; v.n_paths=131072;
    const auto r=qmc::price_bermudan_cpu(trained.policy,v); ASSERT_TRUE(r.ok);
    EXPECT_NEAR(r.price,qmc::black_scholes_price(c.option),6*r.std_error);
    EXPECT_EQ(r.n_observations,v.n_paths/2);
}

TEST(BermudanCPU, IndependentPolicyNearAlignedTree) {
    qmc::BermudanContract c;
    const auto trained=fit(c); ASSERT_TRUE(trained.ok);
    qmc::BermudanValuationConfig v; v.n_paths=131072; v.workers=4;
    const auto r=qmc::price_bermudan_cpu(trained.policy,v); ASSERT_TRUE(r.ok);
    auto tc=grid(qmc::ExerciseStyle::Bermudan,1000);
    for (auto d:c.exercise_steps) tc.exercise_steps.push_back(d*20);
    const auto ref=qmc::price_binomial(c.option,tc); ASSERT_TRUE(ref.ok);
    // Policy approximation and tree error are separate from sampling error.
    EXPECT_NEAR(r.price,ref.price,.10+6*r.std_error);
    EXPECT_GT(r.price,qmc::black_scholes_price(c.option)+.15);
}

TEST(BermudanCPU, WorkerCountsAndRepeatsAreDeterministic) {
    const auto trained=fit(); ASSERT_TRUE(trained.ok);
    qmc::BermudanValuationConfig v; v.n_paths=32770;
    const auto a=qmc::price_bermudan_cpu(trained.policy,v);
    v.workers=4; const auto b=qmc::price_bermudan_cpu(trained.policy,v);
    ASSERT_TRUE(a.ok && b.ok);
    EXPECT_DOUBLE_EQ(a.price,b.price); EXPECT_DOUBLE_EQ(a.std_error,b.std_error);
    v.workers=0; const auto d=qmc::price_bermudan_cpu(trained.policy,v);
    EXPECT_DOUBLE_EQ(a.price,d.price); EXPECT_DOUBLE_EQ(a.std_error,d.std_error);
}

TEST(BermudanCPU, TrainingRepeatAndDegreeFallback) {
    qmc::BermudanContract c; c.option.spot=80; c.option.vol=0; c.exercise_steps={0,25};
    qmc::BermudanTrainingConfig t; t.n_paths=64; t.degree=3;
    const auto a=qmc::train_bermudan(c,t), b=qmc::train_bermudan(c,t);
    ASSERT_TRUE(a.ok && b.ok);
    EXPECT_EQ(a.degree_reductions,2u);
    EXPECT_EQ(a.policy.rules[0].degree,0u);
    EXPECT_EQ(a.policy.rules[0].coefficients,b.policy.rules[0].coefficients);
    qmc::BermudanValuationConfig v; v.n_paths=64;
    const auto r=qmc::price_bermudan_cpu(a.policy,v); ASSERT_TRUE(r.ok);
    EXPECT_DOUBLE_EQ(r.price,20); EXPECT_DOUBLE_EQ(r.std_error,0);
}

TEST(BermudanCPU, EmptyITMSetContinues) {
    qmc::BermudanContract c; c.option.spot=1000; c.option.vol=0;
    qmc::BermudanTrainingConfig t; t.n_paths=16;
    auto a=qmc::train_bermudan(c,t); ASSERT_TRUE(a.ok);
    for (const auto& r:a.policy.rules) EXPECT_FALSE(r.enabled);
    auto b=qmc::price_bermudan_cpu(a.policy); ASSERT_TRUE(b.ok);
    EXPECT_DOUBLE_EQ(b.price,0); EXPECT_DOUBLE_EQ(b.std_error,0);
}

TEST(BermudanCPU, RejectsSeedReuseAndMalformedPolicy) {
    auto a=fit(); ASSERT_TRUE(a.ok);
    qmc::BermudanValuationConfig v; v.seed=a.policy.training_seed;
    EXPECT_EQ(qmc::price_bermudan_cpu(a.policy,v).error,qmc::BermudanError::ReusedTrainingSeed);
    v.seed=43; a.policy.rules[0].scale=0;
    EXPECT_EQ(qmc::price_bermudan_cpu(a.policy,v).error,qmc::BermudanError::InvalidPolicy);
    a.policy.rules[0].scale=1; a.policy.rules.pop_back();
    EXPECT_EQ(qmc::price_bermudan_cpu(a.policy,v).error,qmc::BermudanError::InvalidPolicy);
}

TEST(BermudanCPU, RejectsConfigurationAndMatrixOverflow) {
    qmc::BermudanContract c; qmc::BermudanTrainingConfig t;
    c.exercise_steps={10,5};
    EXPECT_EQ(qmc::train_bermudan(c,t).error,qmc::BermudanError::InvalidSchedule);
    c={}; t.degree=4;
    EXPECT_EQ(qmc::train_bermudan(c,t).error,qmc::BermudanError::InvalidTrainingConfig);
    t={}; t.max_matrix_bytes=8;
    EXPECT_EQ(qmc::train_bermudan(c,t).error,qmc::BermudanError::MatrixBudgetExceeded);
    t={}; t.n_paths=std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(qmc::train_bermudan(c,t).error,qmc::BermudanError::MatrixBudgetExceeded);
    t={}; c.option.spot=std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(qmc::train_bermudan(c,t).error,qmc::BermudanError::InvalidContract);
}

TEST(BermudanCPU, RejectsInvalidValuationCounts) {
    auto a=fit(); ASSERT_TRUE(a.ok);
    qmc::BermudanValuationConfig v; v.n_paths=3;
    EXPECT_EQ(qmc::price_bermudan_cpu(a.policy,v).error,qmc::BermudanError::InvalidValuationConfig);
    v={}; v.workers=1025;
    EXPECT_EQ(qmc::price_bermudan_cpu(a.policy,v).error,qmc::BermudanError::InvalidValuationConfig);
}

TEST(BermudanSample, ImmediateExerciseConsumesNoRandomness) {
    auto o=put(); o.spot=80;
    qmc::ExerciseRule r; r.step=0; r.enabled=true; r.coefficients[0]=1;
    ZeroNormal n;
    const qmc::detail::BermudanView v{o,50,&r,1};
    EXPECT_DOUBLE_EQ(qmc::detail::bermudan_sample(v,true,n),20);
    EXPECT_EQ(n.calls,0u);
}

TEST(BermudanSample, DiscountedKnownCashflowAndNoDoubleExercise) {
    auto o=put(); o.spot=80; o.vol=0;
    qmc::ExerciseRule r; r.step=25; r.enabled=true; r.coefficients[0]=1;
    ZeroNormal n;
    const qmc::detail::BermudanView v{o,50,&r,1};
    EXPECT_NEAR(qmc::detail::bermudan_sample(v,false,n),100*std::exp(-.025)-80,1e-12);
    EXPECT_EQ(n.calls,1u);
}

TEST(BermudanCPU, EuropeanIndependentSeedDispersion) {
    qmc::BermudanContract c; c.exercise_steps.clear();
    const auto trained=fit(c); ASSERT_TRUE(trained.ok);
    double sum=0, squares=0;
    for (std::uint64_t seed=100; seed<108; ++seed) {
        qmc::BermudanValuationConfig v; v.seed=seed; v.n_paths=32768;
        const auto r=qmc::price_bermudan_cpu(trained.policy,v); ASSERT_TRUE(r.ok);
        const double z=(r.price-qmc::black_scholes_price(c.option))/r.std_error;
        sum+=z; squares+=z*z; EXPECT_LT(std::abs(z),6);
    }
    EXPECT_LT(std::abs(sum/8),1.5); EXPECT_GT(squares/8,.05); EXPECT_LT(squares/8,4);
}

TEST(BermudanSample, AntitheticLegsStopOnDifferentDates) {
    auto o=put(); o.rate=0;
    qmc::ExerciseRule rule; rule.step=25; rule.enabled=true;
    struct Normal {
        unsigned calls{};
        double operator()() { return calls++==0 ? 1 : 0; }
    } normal;
    const qmc::detail::BermudanView view{o,50,&rule,1};
    const double early_spot=100*std::exp(-.01-.2*std::sqrt(.5));
    EXPECT_NEAR(qmc::detail::bermudan_sample(view,true,normal),.5*(100-early_spot),1e-12);
    EXPECT_EQ(normal.calls,2u);
}

TEST(BermudanCPU, NegativeRateCallCanExerciseImmediately) {
    qmc::BermudanContract c; c.option={120,100,-.05,0,1,qmc::OptionType::Call};
    c.exercise_steps={0,25};
    qmc::BermudanTrainingConfig cfg; cfg.n_paths=32;
    const auto t=qmc::train_bermudan(c,cfg); ASSERT_TRUE(t.ok);
    const auto r=qmc::price_bermudan_cpu(t.policy); ASSERT_TRUE(r.ok);
    EXPECT_DOUBLE_EQ(r.price,20); EXPECT_DOUBLE_EQ(r.std_error,0);
    const auto ref=qmc::price_binomial(c.option,grid(qmc::ExerciseStyle::American));
    ASSERT_TRUE(ref.ok); EXPECT_DOUBLE_EQ(ref.price,20);
}

TEST(BermudanCPU, PolynomialPoliciesPreserveNotionalScaling) {
    qmc::BermudanContract c;
    auto a=fit(c); ASSERT_TRUE(a.ok);
    c.option.spot*=10; c.option.strike*=10;
    auto b=fit(c); ASSERT_TRUE(b.ok);
    qmc::BermudanValuationConfig v; v.n_paths=32768;
    const auto x=qmc::price_bermudan_cpu(a.policy,v), y=qmc::price_bermudan_cpu(b.policy,v);
    ASSERT_TRUE(x.ok && y.ok);
    EXPECT_NEAR(y.price,10*x.price,1e-10);
    EXPECT_NEAR(y.std_error,10*x.std_error,1e-11);
}

TEST(BermudanSample, NonFiniteContinuationFailsObservation) {
    auto o=put(); o.spot=80;
    qmc::ExerciseRule rule; rule.enabled=true; rule.degree=3;
    rule.scale=std::numeric_limits<double>::min(); rule.coefficients[3]=1;
    const qmc::detail::BermudanView view{o,50,&rule,1};
    ZeroNormal normal;
    EXPECT_TRUE(std::isnan(qmc::detail::bermudan_sample(view,false,normal)));
}

TEST(BermudanCPU, NegativeRateCallPolicyMatchesAlignedTree) {
    qmc::BermudanContract c; c.option={110,100,-.03,.2,1,qmc::OptionType::Call};
    const auto trained=fit(c); ASSERT_TRUE(trained.ok);
    qmc::BermudanValuationConfig v; v.n_paths=131072;
    const auto r=qmc::price_bermudan_cpu(trained.policy,v); ASSERT_TRUE(r.ok);
    auto tc=grid(qmc::ExerciseStyle::Bermudan,1000);
    for (auto d:c.exercise_steps) tc.exercise_steps.push_back(d*20);
    const auto ref=qmc::price_binomial(c.option,tc); ASSERT_TRUE(ref.ok);
    EXPECT_NEAR(r.price,ref.price,.15+6*r.std_error);
}
