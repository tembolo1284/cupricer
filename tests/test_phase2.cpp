#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "qmc/black_scholes.hpp"
#include "qmc/pricer.hpp"
#include "qmc/detail/moments.hpp"

namespace {

const qmc::OptionSpec option{
    100, 100, 0.05, 0.2, 1, qmc::OptionType::Call
};

} // namespace

TEST(Moments, MergeMatchesKnownSample) {
    qmc::detail::Moments a;
    qmc::detail::Moments b;

    a.add(1);
    a.add(2);
    b.add(3);
    b.add(4);
    a.merge(b);

    EXPECT_EQ(a.count, 4u);
    EXPECT_DOUBLE_EQ(a.mean, 2.5);
    EXPECT_NEAR(
        a.standard_error(),
        std::sqrt(5.0 / 12.0),
        1e-14
    );
}

TEST(Moments, PairAveragesAreObservations) {
    qmc::detail::Moments x;

    x.add((0.0 + 4.0) / 2);
    x.add((2.0 + 6.0) / 2);

    EXPECT_EQ(x.count, 2u);
    EXPECT_DOUBLE_EQ(x.mean, 3.0);
    EXPECT_DOUBLE_EQ(x.standard_error(), 1.0);
}

TEST(Validation, Phase2Inputs) {
    qmc::MCConfig cfg;

    cfg.antithetic = true;
    cfg.n_paths = 5;

    const auto odd = qmc::price_european(option, cfg);
    ASSERT_FALSE(odd.ok);
    EXPECT_EQ(odd.error, qmc::Error::InvalidAntitheticCount);

    cfg.n_paths = 2;

    const auto small = qmc::price_european(option, cfg);
    ASSERT_FALSE(small.ok);
    EXPECT_EQ(small.error, qmc::Error::InvalidAntitheticCount);

    auto bad = option;
    bad.rate = std::numeric_limits<double>::infinity();

    const auto infinite_rate = qmc::price_european(bad, {});
    ASSERT_FALSE(infinite_rate.ok);
    EXPECT_EQ(infinite_rate.error, qmc::Error::InvalidRate);
}

TEST(Phase2, AllModesAndReductionAgreement) {
    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        for (auto precision : {
            qmc::Precision::Float,
            qmc::Precision::Double
        }) {
            for (bool antithetic : {false, true}) {
                auto opt = option;
                opt.type = type;

                qmc::MCConfig cfg;
                cfg.n_paths = 200'006;
                cfg.blocks = 17;
                cfg.threads_per_block = 128;
                cfg.precision = precision;
                cfg.antithetic = antithetic;

                cfg.reduction = qmc::Reduction::Shared;
                const auto shared = qmc::price_european(opt, cfg);

                cfg.reduction = qmc::Reduction::Warp;
                const auto warp = qmc::price_european(opt, cfg);

                ASSERT_TRUE(shared.ok);
                ASSERT_TRUE(warp.ok);

                EXPECT_NEAR(
                    shared.value.price,
                    warp.value.price,
                    1e-10
                );

                EXPECT_NEAR(
                    shared.value.std_error,
                    warp.value.std_error,
                    1e-10
                );

                EXPECT_EQ(
                    warp.value.n_observations,
                    cfg.n_paths / (antithetic ? 2 : 1)
                );

                EXPECT_LT(
                    std::abs(
                        warp.value.price -
                        qmc::black_scholes_price(opt)
                    ),
                    6 * warp.value.std_error + 1e-4
                );
            }
        }
    }
}

TEST(Phase2, SmallAndPartialBlocks) {
    for (auto reduction : {
        qmc::Reduction::Shared,
        qmc::Reduction::Warp
    }) {
        for (unsigned threads : {
            32u, 64u, 128u, 256u, 512u, 1024u
        }) {
            qmc::MCConfig cfg;

            cfg.n_paths = 14;
            cfg.antithetic = true;
            cfg.reduction = reduction;
            cfg.threads_per_block = threads;

            const auto r = qmc::price_european(option, cfg);

            ASSERT_TRUE(r.ok);
            EXPECT_TRUE(std::isfinite(r.value.price));
            EXPECT_TRUE(std::isfinite(r.value.std_error));
            EXPECT_EQ(r.value.n_observations, 7u);
        }
    }
}

TEST(Phase2, AntitheticReducesAtmCallVarianceAndRepeats) {
    qmc::MCConfig cfg;

    cfg.n_paths = 400'000;
    cfg.blocks = 32;

    const auto plain = qmc::price_european(option, cfg);

    cfg.antithetic = true;

    const auto a = qmc::price_european(option, cfg);
    const auto b = qmc::price_european(option, cfg);

    ASSERT_TRUE(plain.ok);
    ASSERT_TRUE(a.ok);
    ASSERT_TRUE(b.ok);

    EXPECT_LT(a.value.std_error, plain.value.std_error);
    EXPECT_DOUBLE_EQ(a.value.price, b.value.price);
    EXPECT_DOUBLE_EQ(a.value.std_error, b.value.std_error);
}

TEST(Phase2, IndependentSeedDispersion) {
    qmc::detail::Moments estimates;
    double mean_se_squared = 0;

    constexpr int runs = 32;

    for (int i = 0; i < runs; ++i) {
        qmc::MCConfig cfg;

        cfg.n_paths = 32'768;
        cfg.blocks = 16;
        cfg.antithetic = true;
        cfg.seed += static_cast<unsigned long long>(i);

        const auto r = qmc::price_european(option, cfg);
        ASSERT_TRUE(r.ok);

        estimates.add(r.value.price);

        mean_se_squared +=
            r.value.std_error * r.value.std_error / runs;
    }

    // Broad stochastic diagnostic, not a proof of RNG independence.
    const double ratio =
        estimates.m2 / (runs - 1) / mean_se_squared;

    EXPECT_GT(ratio, 0.3);
    EXPECT_LT(ratio, 2.5);
}
