#include "qmc/tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qmc {
namespace {
TreeResult fail(TreeError error) { return {false, 0, error}; }
double payoff(const OptionSpec& o, double spot) {
    return std::max(o.type == OptionType::Call ? spot-o.strike : o.strike-spot, 0.0);
}
}

TreeResult price_binomial(const OptionSpec& o, const TreeConfig& c) {
    if (!std::isfinite(o.spot) || o.spot <= 0 ||
        !std::isfinite(o.strike) || o.strike <= 0 ||
        !std::isfinite(o.rate) || !std::isfinite(o.vol) || o.vol < 0 ||
        !std::isfinite(o.maturity) || o.maturity < 0 ||
        (o.type != OptionType::Call && o.type != OptionType::Put))
        return fail(TreeError::InvalidContract);
    if (!c.steps) return fail(TreeError::InvalidSteps);
    if (c.exercise != ExerciseStyle::European && c.exercise != ExerciseStyle::Bermudan &&
        c.exercise != ExerciseStyle::American) return fail(TreeError::InvalidExerciseStyle);
    if (c.exercise != ExerciseStyle::Bermudan && !c.exercise_steps.empty())
        return fail(TreeError::InvalidExerciseSchedule);
    for (std::size_t i=0; i<c.exercise_steps.size(); ++i)
        if (c.exercise_steps[i] >= c.steps ||
            (i && c.exercise_steps[i] <= c.exercise_steps[i-1]))
            return fail(TreeError::InvalidExerciseSchedule);
    if (o.maturity == 0) return {true, payoff(o, o.spot), TreeError::None};
    const double dt=o.maturity/c.steps;
    auto exercise = [&](std::uint32_t i) {
        return c.exercise == ExerciseStyle::American ||
            (c.exercise == ExerciseStyle::Bermudan &&
             std::binary_search(c.exercise_steps.begin(), c.exercise_steps.end(), i));
    };
    if (o.vol == 0) {
        double result=0;
        for (std::uint64_t i=0; i<=c.steps; ++i) {
            if (i != c.steps && !exercise(static_cast<std::uint32_t>(i))) continue;
            const double t=dt*static_cast<double>(i);
            const double spot=o.spot*std::exp(o.rate*t);
            const double value=std::exp(-o.rate*t)*payoff(o, spot);
            if (!std::isfinite(spot) || !std::isfinite(value)) return fail(TreeError::NumericalFailure);
            result=std::max(result, value);
        }
        return {true, result, TreeError::None};
    }
    const double h=o.vol*std::sqrt(dt);
    const double numerator=std::expm1(o.rate*dt+h);
    const double denominator=std::expm1(2*h);
    const double discount=std::exp(-o.rate*dt);
    if (!(h>0) || !std::isfinite(numerator) || !std::isfinite(denominator) ||
        denominator == 0 || !std::isfinite(discount)) return fail(TreeError::NumericalFailure);
    const double p=numerator/denominator;
    if (p<0 || p>1) return fail(TreeError::InvalidProbability);
    std::vector<double> values(static_cast<std::size_t>(c.steps)+1);
    const double log_spot=std::log(o.spot);
    for (std::uint64_t j=0; j<=c.steps; ++j) {
        const double spot=std::exp(log_spot+(2*static_cast<double>(j)-c.steps)*h);
        if (!std::isfinite(spot)) return fail(TreeError::NumericalFailure);
        values[j]=payoff(o, spot);
    }
    for (std::uint32_t i=c.steps; i-- > 0;) {
        const bool allowed=exercise(i);
        for (std::uint64_t j=0; j<=i; ++j) {
            double value=discount*((1-p)*values[j]+p*values[j+1]);
            if (allowed) {
                const double spot=std::exp(log_spot+(2*static_cast<double>(j)-i)*h);
                if (!std::isfinite(spot)) return fail(TreeError::NumericalFailure);
                value=std::max(value, payoff(o, spot));
            }
            if (!std::isfinite(value)) return fail(TreeError::NumericalFailure);
            values[j]=value;
        }
    }
    return {true, values[0], TreeError::None};
}
} // namespace qmc
