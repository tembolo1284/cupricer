#include "qmc/risk.hpp"

#include <gtest/gtest.h>
#include <cmath>

TEST(RiskGPU, EuropeanEstimatorsAgreeWithCPU) {
    qmc::Contract c;
    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    qmc::MCConfig cfg;
    cfg.n_paths = 200'006;
    cfg.antithetic = true;
    cfg.blocks = 17;

    qmc::RiskWorkspace gpu;

    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        c.option.type = type;

        for (auto metric : {
            qmc::Metric::Price,
            qmc::Metric::FDDelta,
            qmc::Metric::FDGamma,
            qmc::Metric::FDVega,
            qmc::Metric::PathwiseDelta,
            qmc::Metric::PathwiseVega,
            qmc::Metric::LRDelta
        }) {
            const qmc::Evaluation e{metric, .5, .001};

            const auto cpu =
                qmc::risk_cpu(c, cfg, e, 2);

            const auto device =
                gpu.estimate(c, cfg, e);

            ASSERT_TRUE(cpu.ok);
            ASSERT_TRUE(device.ok);

            EXPECT_NEAR(
                cpu.estimate.value,
                device.estimate.value,
                6 * std::hypot(
                    cpu.estimate.std_error,
                    device.estimate.std_error
                ) + 1e-7
            );
        }
    }
}

TEST(RiskGPU, BatchMatchesSinglesAndPortfolioCancels) {
    qmc::Contract c;
    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    const qmc::Position p[] = {
        {c, 1},
        {c, -1}
    };

    qmc::MCConfig cfg;
    cfg.n_paths = 40'006;
    cfg.antithetic = true;
    cfg.blocks = 17;

    qmc::RiskWorkspace gpu(1);

    for (auto metric : {
        qmc::Metric::Price,
        qmc::Metric::FDGamma,
        qmc::Metric::PathwiseVega
    }) {
        const auto scalar =
            gpu.estimate(c, cfg, {metric});

        const auto batch =
            gpu.batch(p, cfg, {metric}, true);

        ASSERT_TRUE(scalar.ok);
        ASSERT_TRUE(batch.ok);

        EXPECT_NEAR(
            scalar.estimate.value,
            batch.contracts[0].value,
            1e-10
        );

        EXPECT_NEAR(
            scalar.estimate.std_error,
            batch.contracts[0].std_error,
            1e-10
        );

        EXPECT_DOUBLE_EQ(batch.portfolio.value, 0);
        EXPECT_DOUBLE_EQ(batch.portfolio.std_error, 0);

        const qmc::Position positive[] = {
            {c, 1},
            {c, 2}
        };

        const auto nonzero =
            gpu.batch(positive, cfg, {metric}, true);

        ASSERT_TRUE(nonzero.ok);

        EXPECT_NEAR(
            nonzero.portfolio.value,
            3 * scalar.estimate.value,
            1e-9
        );

        EXPECT_NEAR(
            nonzero.portfolio.std_error,
            3 * scalar.estimate.std_error,
            1e-9
        );
    }
}

TEST(RiskGPU, AsianControlAndPartialBlocks) {
    qmc::Contract c;
    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.product = qmc::Product::ArithmeticAsian;
    c.geometric_control = true;
    c.steps = 1;

    qmc::MCConfig cfg;
    cfg.n_paths = 14;
    cfg.antithetic = true;

    qmc::RiskWorkspace gpu;

    for (auto reduction : {
        qmc::Reduction::Shared,
        qmc::Reduction::Warp
    }) {
        for (unsigned threads : {32u, 64u, 128u, 256u}) {
            cfg.reduction = reduction;
            cfg.threads_per_block = threads;

            const auto r = gpu.estimate(
                c,
                cfg,
                {qmc::Metric::PathwiseVega}
            );

            ASSERT_TRUE(r.ok);

            EXPECT_NEAR(
                r.estimate.value,
                qmc::european_greeks(c.option).vega,
                1e-10
            );

            EXPECT_LT(r.estimate.std_error, 1e-10);
        }
    }
}
