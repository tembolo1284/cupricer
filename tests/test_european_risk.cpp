#include "qmc/detail/european_risk.hpp"
#include "qmc/detail/risk_sample.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include "qmc/detail/moments.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

template<class F>
void metrics(F f) {
    f.template operator()<qmc::Metric::Price>();
    f.template operator()<qmc::Metric::FDDelta>();
    f.template operator()<qmc::Metric::FDGamma>();
    f.template operator()<qmc::Metric::FDVega>();
    f.template operator()<qmc::Metric::PathwiseDelta>();
    f.template operator()<qmc::Metric::PathwiseVega>();
    f.template operator()<qmc::Metric::LRDelta>();
}

qmc::Contract contract() {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    return c;
}

} // namespace

TEST(EuropeanFast, ObservationEquivalenceAndRNGConsumption) {
    metrics([&]<qmc::Metric M>() {
        for (double spot : {.001, 100., 1'000'000.}) {
            for (double vol : {.1, .8}) {
                for (double maturity : {.1, 3.}) {
                    for (double rate : {-.02, .05}) {
                        for (auto type : {
                            qmc::OptionType::Call,
                            qmc::OptionType::Put
                        }) {
                            for (bool antithetic : {false, true}) {
                                auto c = contract();

                                c.option.spot = spot;
                                c.option.strike = 1.05 * spot;
                                c.option.vol = vol;
                                c.option.maturity = maturity;
                                c.option.rate = rate;
                                c.option.type = type;

                                const qmc::Evaluation e{
                                    M,
                                    .005 * spot,
                                    .001
                                };

                                const auto model =
                                    qmc::detail::european_model(
                                        c.option,
                                        e
                                    );

                                const auto prepared =
                                    qmc::detail::prepare_risk(c, e);

                                for (unsigned i = 0; i < 16; ++i) {
                                    qmc::detail::CpuNormal original{
                                        17, i
                                    };

                                    auto fast = original;

                                    const double expected =
                                        qmc::detail::risk_sample(
                                            c,
                                            antithetic,
                                            prepared,
                                            original
                                        );

                                    const auto draw =
                                        qmc::detail::european_draw<M>(
                                            model,
                                            antithetic,
                                            fast
                                        );

                                    const double actual =
                                        qmc::detail::european_value<M>(
                                            {c, 1},
                                            model,
                                            draw,
                                            antithetic
                                        );

                                    EXPECT_NEAR(
                                        actual,
                                        expected,
                                        2e-7 * (
                                            1 + std::abs(expected)
                                        )
                                    );

                                    EXPECT_EQ(
                                        original.draw,
                                        fast.draw
                                    );

                                    EXPECT_EQ(
                                        original.cached,
                                        fast.cached
                                    );

                                    EXPECT_DOUBLE_EQ(
                                        original(),
                                        fast()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

TEST(EuropeanFast, PortfolioValuesAndStandardErrors) {
    metrics([&]<qmc::Metric M>() {
        std::vector<qmc::Position> positions;

        for (unsigned i = 0; i < 5; ++i) {
            auto c = contract();

            c.option.strike = 80 + 10 * i;

            c.option.type =
                i % 2
                    ? qmc::OptionType::Put
                    : qmc::OptionType::Call;

            positions.push_back({
                c,
                i % 2 ? -1.25 : .75
            });
        }

        const qmc::Evaluation e{M, .5, .001};

        const auto model =
            qmc::detail::european_model(
                positions.front().contract.option,
                e
            );

        for (bool antithetic : {false, true}) {
            qmc::detail::Moments expected;
            qmc::detail::Moments actual;

            for (unsigned i = 0; i < 4097; ++i) {
                qmc::detail::CpuNormal initial{
                    12345, i
                };

                auto fast = initial;

                const auto draw =
                    qmc::detail::european_draw<M>(
                        model,
                        antithetic,
                        fast
                    );

                double reference_value = 0;
                double optimized_value = 0;

                for (const auto& item : positions) {
                    auto normal = initial;

                    reference_value +=
                        item.quantity *
                        qmc::detail::risk_sample(
                            item.contract,
                            antithetic,
                            qmc::detail::prepare_risk(
                                item.contract,
                                e
                            ),
                            normal
                        );

                    optimized_value +=
                        item.quantity *
                        qmc::detail::european_value<M>(
                            item,
                            model,
                            draw,
                            antithetic
                        );
                }

                expected.add(reference_value);
                actual.add(optimized_value);
            }

            EXPECT_NEAR(
                actual.mean,
                expected.mean,
                1e-9
            );

            EXPECT_NEAR(
                actual.standard_error(),
                expected.standard_error(),
                1e-9
            );
        }
    });
}

TEST(EuropeanFast, SharedModelSelection) {
    std::vector<qmc::Position> positions{
        {contract(), 1},
        {contract(), -1}
    };

    EXPECT_TRUE(
        qmc::detail::shared_european_model(positions)
    );

    positions[1].contract.option.strike = 110;
    positions[1].contract.option.type = qmc::OptionType::Put;

    EXPECT_TRUE(
        qmc::detail::shared_european_model(positions)
    );

    positions[1].contract.option.vol = .3;

    EXPECT_FALSE(
        qmc::detail::shared_european_model(positions)
    );

    positions[1].contract = contract();

    positions[1].contract.product =
        qmc::Product::ArithmeticAsian;

    EXPECT_FALSE(
        qmc::detail::shared_european_model(positions)
    );

    EXPECT_FALSE(
        qmc::detail::shared_european_model({})
    );
}

TEST(EuropeanFast, KnownAtStrikeStencil) {
    struct Zero {
        double operator()() {
            return 0;
        }
    } normal;

    auto c = contract();

    c.option.rate =
        .5 * c.option.vol * c.option.vol;

    const qmc::Evaluation e{
        qmc::Metric::FDGamma,
        .5,
        .001
    };

    const auto model =
        qmc::detail::european_model(c.option, e);

    const auto draw =
        qmc::detail::european_draw<qmc::Metric::FDGamma>(
            model,
            false,
            normal
        );

    EXPECT_NEAR(
        qmc::detail::european_value<qmc::Metric::FDGamma>(
            {c, 1},
            model,
            draw,
            false
        ),
        2 * std::exp(-c.option.rate),
        1e-12
    );
}
