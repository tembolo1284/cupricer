#include "qmc/risk.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

qmc::Contract contract() {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    return c;
}

void same(
    const qmc::BatchResult& fast,
    const qmc::BatchResult& reference
) {
    ASSERT_TRUE(fast.ok);
    ASSERT_TRUE(reference.ok);

    ASSERT_EQ(
        fast.contracts.size(),
        reference.contracts.size()
    );

    auto compare = [](qmc::Estimate a, qmc::Estimate b) {
        EXPECT_NEAR(
            a.value,
            b.value,
            1e-8 * (1 + std::abs(b.value))
        );

        EXPECT_NEAR(
            a.std_error,
            b.std_error,
            1e-8 * (1 + b.std_error)
        );
    };

    for (std::size_t i = 0; i < fast.contracts.size(); ++i) {
        compare(
            fast.contracts[i],
            reference.contracts[i]
        );
    }

    EXPECT_EQ(
        fast.has_portfolio,
        reference.has_portfolio
    );

    if (fast.has_portfolio) {
        compare(
            fast.portfolio,
            reference.portfolio
        );
    }

    EXPECT_EQ(
        fast.n_observations,
        reference.n_observations
    );
}

} // namespace

TEST(RiskGPUOptimized, AllMetricsAgainstReference) {
    std::vector<qmc::Position> positions;

    for (unsigned i = 0; i < 4; ++i) {
        auto c = contract();

        c.option.strike = 80 + 15 * i;

        c.option.type =
            i % 2
                ? qmc::OptionType::Put
                : qmc::OptionType::Call;

        positions.push_back({
            c,
            i % 2 ? -.75 : 1.25
        });
    }

    qmc::MCConfig cfg;
    cfg.n_paths = 4102;
    cfg.blocks = 17;
    cfg.threads_per_block = 128;

    qmc::RiskWorkspace gpu(1);

    for (bool antithetic : {false, true}) {
        for (auto reduction : {
            qmc::Reduction::Shared,
            qmc::Reduction::Warp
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
                cfg.antithetic = antithetic;
                cfg.reduction = reduction;

                const qmc::Evaluation e{
                    metric,
                    .5,
                    .001
                };

                const auto reference = gpu.batch(
                    positions,
                    cfg,
                    e,
                    true,
                    false
                );

                const auto fast = gpu.batch(
                    positions,
                    cfg,
                    e,
                    true,
                    true
                );

                same(fast, reference);
            }
        }
    }
}

TEST(RiskGPUOptimized, PartialBlocksAndCapacity) {
    auto c = contract();

    const qmc::Position pair[] = {
        {c, 1},
        {c, -1}
    };

    qmc::MCConfig cfg;
    cfg.blocks = 17;

    qmc::RiskWorkspace gpu(1);

    for (unsigned threads : {32u, 64u, 128u, 256u}) {
        for (bool antithetic : {false, true}) {
            for (std::size_t paths : {4u, 14u, 258u}) {
                cfg.threads_per_block = threads;
                cfg.antithetic = antithetic;
                cfg.n_paths = paths;

                const qmc::Evaluation e{
                    qmc::Metric::FDGamma,
                    .5,
                    .001
                };

                const auto fast = gpu.batch(
                    pair,
                    cfg,
                    e,
                    true,
                    true
                );

                same(
                    fast,
                    gpu.batch(
                        pair,
                        cfg,
                        e,
                        true,
                        false
                    )
                );

                ASSERT_TRUE(fast.ok);

                EXPECT_DOUBLE_EQ(
                    fast.portfolio.value,
                    0
                );

                EXPECT_DOUBLE_EQ(
                    fast.portfolio.std_error,
                    0
                );
            }
        }
    }

    std::vector<qmc::Position> maximum(
        256,
        qmc::Position{c, 1}
    );

    cfg.n_paths = 14;
    cfg.threads_per_block = 32;
    cfg.antithetic = true;

    same(
        gpu.batch(maximum, cfg, {}, true, true),
        gpu.batch(maximum, cfg, {}, true, false)
    );
}

TEST(RiskGPUOptimized, MixedModelsFallback) {
    std::vector<qmc::Position> positions{
        {contract(), 1},
        {contract(), 1}
    };

    positions[1].contract.option.vol = .3;

    qmc::MCConfig cfg;
    cfg.n_paths = 4006;
    cfg.blocks = 17;
    cfg.antithetic = true;

    qmc::RiskWorkspace gpu;

    same(
        gpu.batch(
            positions,
            cfg,
            {qmc::Metric::FDVega},
            false,
            true
        ),
        gpu.batch(
            positions,
            cfg,
            {qmc::Metric::FDVega},
            false,
            false
        )
    );

    positions[1].contract.product =
        qmc::Product::ArithmeticAsian;

    positions[1].contract.steps = 8;

    same(
        gpu.batch(
            positions,
            cfg,
            {qmc::Metric::FDDelta},
            false,
            true
        ),
        gpu.batch(
            positions,
            cfg,
            {qmc::Metric::FDDelta},
            false,
            false
        )
    );
}

TEST(RiskGPUOptimized, MultipleSeedsAndScalarConsistency) {
    auto c = contract();

    qmc::MCConfig cfg;
    cfg.n_paths = 4006;
    cfg.blocks = 17;
    cfg.antithetic = true;

    qmc::RiskWorkspace gpu;

    for (unsigned i = 0; i < 8; ++i) {
        cfg.seed = 12345 + i;

        const auto optimized = gpu.estimate(
            c,
            cfg,
            {qmc::Metric::FDVega},
            true
        );

        const auto reference = gpu.estimate(
            c,
            cfg,
            {qmc::Metric::FDVega},
            false
        );

        ASSERT_TRUE(optimized.ok);
        ASSERT_TRUE(reference.ok);

        EXPECT_NEAR(
            optimized.estimate.value,
            reference.estimate.value,
            1e-8
        );

        EXPECT_NEAR(
            optimized.estimate.std_error,
            reference.estimate.std_error,
            1e-8
        );
    }
}
