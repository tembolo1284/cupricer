#ifndef QMC_DETAIL_EXERCISE_STUDY_HPP
#define QMC_DETAIL_EXERCISE_STUDY_HPP

#include "qmc/bermudan.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/tree.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace qmc::detail {

struct StudyProfile {
    std::size_t baseline_training, valuation_paths;
    unsigned replicates;
    std::vector<std::size_t> training_sizes;
    std::vector<unsigned> degrees, intervals, tree_steps;
};

inline StudyProfile study_profile(std::string_view name) {
    if (name=="quick") return {8192,16384,3,{2048,8192},{1,2},{0,2,8,32},{256,512,1024}};
    if (name=="full") return {65536,262144,8,{4096,16384,65536},{0,1,2,3},
        {0,1,2,4,8,16,32,64},{512,1024,2048}};
    throw std::invalid_argument("profile must be quick or full");
}

// Zero means maturity-only exercise. Positive counts include time zero.
inline BermudanContract study_contract(OptionSpec option, unsigned intervals) {
    BermudanContract c;
    c.option=option;
    c.steps=64;
    c.exercise_steps.clear();
    if (intervals) {
        if (intervals>c.steps || c.steps%intervals)
            throw std::invalid_argument("exercise intervals must divide 64");
        for (unsigned i=0; i<c.steps; i+=c.steps/intervals)
            c.exercise_steps.push_back(i);
    }
    return c;
}

inline TreeConfig aligned_study_tree(const BermudanContract& c, unsigned steps) {
    if (!c.steps || !steps || steps%c.steps)
        throw std::invalid_argument("tree grid must be a positive multiple of the contract grid");
    TreeConfig result;
    result.steps=steps;
    result.exercise=ExerciseStyle::Bermudan;
    for (std::size_t i=0; i<c.exercise_steps.size(); ++i) {
        const auto date=c.exercise_steps[i];
        if (date>=c.steps || (i && date<=c.exercise_steps[i-1]))
            throw std::invalid_argument("invalid study exercise schedule");
        result.exercise_steps.push_back(static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(date)*steps/c.steps));
    }
    return result;
}

struct StudySummary {
    double mean_price{}, between_run_sd{}, mean_price_se{};
    double rms_conditional_se{}, noise_adjusted_policy_sd{};
};

// Replicas must use independently fitted policies and fresh valuation streams.
// The clipped variance subtraction is a diagnostic, not a confidence bound.
inline StudySummary summarize_study(std::span<const BermudanResult> values) {
    if (values.size()<2) throw std::invalid_argument("at least two replicas are required");
    Moments prices, variances;
    for (const auto& r:values) {
        const double variance=r.std_error*r.std_error;
        if (!r.ok || !std::isfinite(r.price) || !std::isfinite(r.std_error) ||
            r.std_error<0 || !std::isfinite(variance))
            throw std::invalid_argument("invalid study valuation result");
        prices.add(r.price);
        variances.add(variance);
    }
    const double n=static_cast<double>(values.size());
    const double between=std::max(0.0,prices.m2/(n-1));
    StudySummary s{prices.mean,std::sqrt(between),std::sqrt(between/n),
        std::sqrt(variances.mean),std::sqrt(std::max(0.0,between-variances.mean))};
    if (!std::isfinite(s.mean_price) || !std::isfinite(s.between_run_sd) ||
        !std::isfinite(s.mean_price_se) || !std::isfinite(s.rms_conditional_se) ||
        !std::isfinite(s.noise_adjusted_policy_sd))
        throw std::runtime_error("non-finite study summary");
    return s;
}

} // namespace qmc::detail
#endif
