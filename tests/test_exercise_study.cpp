#include "qmc/detail/exercise_study.hpp"
#include <gtest/gtest.h>
#include <limits>

namespace {
qmc::BermudanResult estimate(double price,double se) {
    qmc::BermudanResult r; r.ok=true; r.price=price; r.std_error=se; return r;
}
}

TEST(StudyStatistics, SeparatesAcrossRunAndConditionalVariation) {
    const std::vector values{estimate(10,1),estimate(12,1),estimate(14,1)};
    const auto s=qmc::detail::summarize_study(values);
    EXPECT_DOUBLE_EQ(s.mean_price,12);
    EXPECT_DOUBLE_EQ(s.between_run_sd,2);
    EXPECT_NEAR(s.mean_price_se,2/std::sqrt(3.0),1e-14);
    EXPECT_DOUBLE_EQ(s.rms_conditional_se,1);
    EXPECT_NEAR(s.noise_adjusted_policy_sd,std::sqrt(3.0),1e-14);
}

TEST(StudyStatistics, AveragesVariancesAndClipsNegativeResidual) {
    const std::vector values{estimate(3,1),estimate(3,3)};
    const auto s=qmc::detail::summarize_study(values);
    EXPECT_DOUBLE_EQ(s.between_run_sd,0);
    EXPECT_DOUBLE_EQ(s.noise_adjusted_policy_sd,0);
    EXPECT_NEAR(s.rms_conditional_se,std::sqrt(5.0),1e-14);
}

TEST(StudyStatistics, RejectsInsufficientOrInvalidResults) {
    const std::vector one{estimate(3,1)};
    EXPECT_THROW(qmc::detail::summarize_study(one),std::invalid_argument);
    std::vector values{estimate(3,1),estimate(3,-1)};
    EXPECT_THROW(qmc::detail::summarize_study(values),std::invalid_argument);
    values[1]=estimate(std::numeric_limits<double>::quiet_NaN(),1);
    EXPECT_THROW(qmc::detail::summarize_study(values),std::invalid_argument);
    values[1]=estimate(3,1); values[1].ok=false;
    EXPECT_THROW(qmc::detail::summarize_study(values),std::invalid_argument);
}

TEST(StudySchedules, RefinementPreservesPhysicalExerciseDates) {
    const qmc::OptionSpec option{100,100,.05,.2,1,qmc::OptionType::Put};
    const auto c=qmc::detail::study_contract(option,4);
    const auto a=qmc::detail::aligned_study_tree(c,256);
    const auto b=qmc::detail::aligned_study_tree(c,512);
    EXPECT_EQ(c.exercise_steps,(std::vector<std::uint32_t>{0,16,32,48}));
    EXPECT_EQ(a.exercise_steps,(std::vector<std::uint32_t>{0,64,128,192}));
    EXPECT_EQ(b.exercise_steps,(std::vector<std::uint32_t>{0,128,256,384}));
    for (std::size_t i=0; i<a.exercise_steps.size(); ++i)
        EXPECT_DOUBLE_EQ(double(a.exercise_steps[i])/a.steps,double(b.exercise_steps[i])/b.steps);
}

TEST(StudySchedules, NestedDatesAndMaturityOnlyReference) {
    const qmc::OptionSpec option{100,100,.05,.2,1,qmc::OptionType::Put};
    const auto european=qmc::detail::study_contract(option,0);
    EXPECT_TRUE(european.exercise_steps.empty());
    auto previous=european.exercise_steps;
    for (unsigned n:{1u,2u,4u,8u,16u,32u,64u}) {
        const auto c=qmc::detail::study_contract(option,n);
        EXPECT_TRUE(std::includes(c.exercise_steps.begin(),c.exercise_steps.end(),previous.begin(),previous.end()));
        previous=c.exercise_steps;
    }
    const auto c=qmc::detail::study_contract(option,8);
    EXPECT_THROW(qmc::detail::study_contract(option,3),std::invalid_argument);
    EXPECT_THROW(qmc::detail::aligned_study_tree(c,100),std::invalid_argument);
    EXPECT_THROW(qmc::detail::aligned_study_tree(c,0),std::invalid_argument);
    const auto a=qmc::price_binomial(option,qmc::detail::aligned_study_tree(european,512));
    const auto b=qmc::price_binomial(option,{512,qmc::ExerciseStyle::European,{}});
    ASSERT_TRUE(a.ok && b.ok); EXPECT_DOUBLE_EQ(a.price,b.price);
}
