#include "qmc/risk.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/detail/moments.hpp"

#include <gtest/gtest.h>
#include <cmath>

namespace {

qmc::Contract vanilla() {
    qmc::Contract c;
    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };
    return c;
}

qmc::MCConfig config() {
    qmc::MCConfig c;
    c.n_paths = 200'000;
    c.antithetic = true;
    return c;
}

double target(
    const qmc::Contract& c,
    const qmc::Evaluation& e
) {
    const auto g = qmc::european_greeks(c.option);

    if (e.metric == qmc::Metric::Price) {
        return g.price;
    }

    if (e.metric == qmc::Metric::PathwiseDelta ||
        e.metric == qmc::Metric::LRDelta) {
        return g.delta;
    }

    if (e.metric == qmc::Metric::PathwiseVega) {
        return g.vega;
    }

    auto up = c.option;
    auto down = c.option;

    const double h =
        e.metric == qmc::Metric::FDVega
            ? e.vol_bump
            : e.spot_bump;

    if (e.metric == qmc::Metric::FDVega) {
        up.vol += h;
        down.vol -= h;
    } else {
        up.spot += h;
        down.spot -= h;
    }

    if (e.metric == qmc::Metric::FDGamma) {
        return (
            qmc::black_scholes_price(up) -
            2 * g.price +
            qmc::black_scholes_price(down)
        ) / (h * h);
    }

    return (
        qmc::black_scholes_price(up) -
        qmc::black_scholes_price(down)
    ) / (2 * h);
}

} // namespace

TEST(RiskOracle, CanonicalGreeksAndPutParity) {
    auto c = vanilla();
    const auto call = qmc::european_greeks(c.option);

    EXPECT_NEAR(call.delta, .636830651175619, 1e-13);
    EXPECT_NEAR(call.gamma, .018762017345847, 1e-13);
    EXPECT_NEAR(call.vega, 37.524034691694, 1e-11);

    c.option.type = qmc::OptionType::Put;
    const auto put = qmc::european_greeks(c.option);

    EXPECT_NEAR(call.delta - put.delta, 1, 1e-14);
    EXPECT_DOUBLE_EQ(call.gamma, put.gamma);
    EXPECT_DOUBLE_EQ(call.vega, put.vega);
}

TEST(RiskCPU, EuropeanEstimators) {
    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        for (auto metric : {
            qmc::Metric::Price,
            qmc::Metric::FDDelta,
            qmc::Metric::FDGamma,
            qmc::Metric::FDVega,
            qmc::Metric::PathwiseDelta,
            qmc::Metric::PathwiseVega,
            qmc::Metric::LRDelta
        }) {
            auto c = vanilla();
            c.option.type = type;

            qmc::Evaluation e{metric, .5, .001};

            const auto r = qmc::risk_cpu(c, config(), e, 2);

            ASSERT_TRUE(r.ok)
                << qmc::error_message(r.error);

            EXPECT_NEAR(
                r.estimate.value,
                target(c, e),
                6 * r.estimate.std_error + 1e-8
            );
        }
    }
}

TEST(RiskCPU, GeometricAsianPathwiseOracles) {
    auto c = vanilla();
    c.product = qmc::Product::GeometricAsian;
    c.steps = 16;

    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        c.option.type = type;

        const auto g =
            qmc::geometric_asian_greeks(c.option, c.steps);

        for (auto metric : {
            qmc::Metric::PathwiseDelta,
            qmc::Metric::PathwiseVega
        }) {
            const auto r =
                qmc::risk_cpu(c, config(), {metric}, 2);

            ASSERT_TRUE(r.ok);

            EXPECT_NEAR(
                r.estimate.value,
                metric == qmc::Metric::PathwiseDelta
                    ? g.delta
                    : g.vega,
                6 * r.estimate.std_error + 1e-8
            );
        }
    }
}

TEST(RiskCPU, AsianControlDerivativesAndWorkerInvariance) {
    auto c = vanilla();
    c.product = qmc::Product::ArithmeticAsian;
    c.steps = 16;
    c.geometric_control = true;

    auto cfg = config();
    cfg.n_paths = 40'000;

    for (auto metric : {
        qmc::Metric::PathwiseDelta,
        qmc::Metric::PathwiseVega
    }) {
        const auto serial =
            qmc::risk_cpu(c, cfg, {metric}, 1);

        const auto parallel =
            qmc::risk_cpu(c, cfg, {metric}, 4);

        const qmc::Metric fd =
            metric == qmc::Metric::PathwiseDelta
                ? qmc::Metric::FDDelta
                : qmc::Metric::FDVega;

        const auto difference =
            qmc::risk_cpu(c, cfg, {fd}, 2);

        ASSERT_TRUE(serial.ok);
        ASSERT_TRUE(parallel.ok);
        ASSERT_TRUE(difference.ok);

        EXPECT_DOUBLE_EQ(
            serial.estimate.value,
            parallel.estimate.value
        );

        EXPECT_DOUBLE_EQ(
            serial.estimate.std_error,
            parallel.estimate.std_error
        );

        EXPECT_NEAR(
            serial.estimate.value,
            difference.estimate.value,
            6 * (
                serial.estimate.std_error +
                difference.estimate.std_error
            ) + 1e-4
        );
    }
}

TEST(RiskCPU, OneFixingControlIdentity) {
    auto c = vanilla();
    c.product = qmc::Product::ArithmeticAsian;
    c.steps = 1;
    c.geometric_control = true;

    auto cfg = config();
    cfg.n_paths = 10'000;

    for (auto metric : {
        qmc::Metric::Price,
        qmc::Metric::FDDelta,
        qmc::Metric::FDGamma,
        qmc::Metric::FDVega,
        qmc::Metric::PathwiseDelta,
        qmc::Metric::PathwiseVega
    }) {
        const qmc::Evaluation e{metric};
        const auto r = qmc::risk_cpu(c, cfg, e, 2);

        ASSERT_TRUE(r.ok);
        EXPECT_NEAR(r.estimate.value, target(c, e), 1e-9);
        EXPECT_LT(r.estimate.std_error, 1e-9);
    }
}

TEST(RiskCPU, BatchAndPortfolioCovariance) {
    const auto c = vanilla();

    const qmc::Position p[] = {
        {c, 1},
        {c, -1}
    };

    auto cfg = config();
    cfg.n_paths = 20'000;

    for (auto metric : {
        qmc::Metric::Price,
        qmc::Metric::FDGamma,
        qmc::Metric::PathwiseVega
    }) {
        const auto batch =
            qmc::risk_batch_cpu(p, cfg, {metric}, 2, true);

        const auto scalar =
            qmc::risk_cpu(c, cfg, {metric}, 1);

        ASSERT_TRUE(batch.ok);
        ASSERT_TRUE(scalar.ok);

        EXPECT_DOUBLE_EQ(
            batch.contracts[0].value,
            scalar.estimate.value
        );

        EXPECT_DOUBLE_EQ(
            batch.contracts[0].std_error,
            scalar.estimate.std_error
        );

        EXPECT_DOUBLE_EQ(batch.portfolio.value, 0);
        EXPECT_DOUBLE_EQ(batch.portfolio.std_error, 0);
        EXPECT_GT(batch.contracts[0].std_error, 0);

        const qmc::Position positive[] = {
            {c, 1},
            {c, 2}
        };

        const auto nonzero = qmc::risk_batch_cpu(
            positive, cfg, {metric}, 2, true
        );

        ASSERT_TRUE(nonzero.ok);

        EXPECT_NEAR(
            nonzero.portfolio.value,
            3 * scalar.estimate.value,
            1e-10
        );

        EXPECT_NEAR(
            nonzero.portfolio.std_error,
            3 * scalar.estimate.std_error,
            1e-10
        );
    }
}

TEST(RiskCPU, FiniteDifferencesOnExotics) {
    auto cfg = config();
    cfg.n_paths = 10'000;

    for (auto product : {
        qmc::Product::ArithmeticAsian,
        qmc::Product::BarrierOut,
        qmc::Product::FixedLookback,
        qmc::Product::FloatingLookback
    }) {
        auto c = vanilla();
        c.product = product;
        c.steps = 8;

        for (auto metric : {
            qmc::Metric::FDDelta,
            qmc::Metric::FDGamma,
            qmc::Metric::FDVega
        }) {
            const auto r =
                qmc::risk_cpu(c, cfg, {metric}, 2);

            ASSERT_TRUE(r.ok);
            EXPECT_TRUE(std::isfinite(r.estimate.value));
            EXPECT_TRUE(std::isfinite(r.estimate.std_error));
        }
    }
}

TEST(RiskValidation, UnsupportedRequests) {
    auto c = vanilla();
    auto cfg = config();

    EXPECT_EQ(
        qmc::risk_cpu(
            c, cfg, {qmc::Metric::FDDelta, 100}
        ).error,
        qmc::Error::InvalidRiskRequest
    );

    EXPECT_EQ(
        qmc::risk_cpu(
            c, cfg, {qmc::Metric::FDVega, .1, .2}
        ).error,
        qmc::Error::InvalidRiskRequest
    );

    c.product = qmc::Product::BarrierOut;

    EXPECT_EQ(
        qmc::risk_cpu(
            c, cfg, {qmc::Metric::PathwiseDelta}
        ).error,
        qmc::Error::InvalidRiskRequest
    );

    c.product = qmc::Product::ArithmeticAsian;

    EXPECT_EQ(
        qmc::risk_cpu(
            c, cfg, {qmc::Metric::LRDelta}
        ).error,
        qmc::Error::InvalidRiskRequest
    );

    qmc::Position p[] = {
        {vanilla(), 1},
        {vanilla(), 2}
    };

    p[1].contract.option.vol = .3;

    EXPECT_EQ(
        qmc::risk_batch_cpu(p, cfg, {}, 1, true).error,
        qmc::Error::InvalidPortfolio
    );

    cfg.threads_per_block = 512;

    EXPECT_EQ(
        qmc::risk_cpu(vanilla(), cfg, {}).error,
        qmc::Error::InvalidBlockSize
    );
}

TEST(RiskCPU, FiniteDifferenceSeedDispersion) {
    auto cfg = config();
    cfg.n_paths = 32768;

    qmc::detail::Moments estimates;
    double expected_variance = 0;

    for (unsigned i = 0; i < 32; ++i) {
        cfg.seed = 0x9E3779B97F4A7C15ULL + i;

        const auto r = qmc::risk_cpu(
            vanilla(),
            cfg,
            {qmc::Metric::FDDelta},
            1
        );

        ASSERT_TRUE(r.ok);

        estimates.add(r.estimate.value);

        expected_variance +=
            r.estimate.std_error *
            r.estimate.std_error / 32;
    }

    const double ratio =
        estimates.m2 / 31 / expected_variance;

    EXPECT_GT(ratio, .3);
    EXPECT_LT(ratio, 2.5);
}
