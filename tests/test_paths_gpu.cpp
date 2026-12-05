#include "qmc/paths.hpp"
#include "qmc/black_scholes.hpp"

#include <gtest/gtest.h>

#include <cmath>

TEST(PathGPU, ProductsAgreeWithCPU) {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.steps = 16;
    c.barrier = 90;
    c.direction = qmc::BarrierDirection::Down;

    qmc::MCConfig cfg;
    cfg.n_paths = 100'000;
    cfg.antithetic = true;

    qmc::GpuWorkspace gpu;

    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        c.option.type = type;

        for (auto product : {
            qmc::Product::European,
            qmc::Product::ArithmeticAsian,
            qmc::Product::GeometricAsian,
            qmc::Product::BarrierOut,
            qmc::Product::FixedLookback,
            qmc::Product::FloatingLookback
        }) {
            c.product = product;

            c.geometric_control =
                product == qmc::Product::ArithmeticAsian;

            const auto cpu = qmc::price_cpu(c, cfg, 2);
            const auto device = gpu.price(c, cfg);

            ASSERT_TRUE(cpu.ok);
            ASSERT_TRUE(device.ok);

            EXPECT_NEAR(
                cpu.value.price,
                device.value.price,
                6 * std::hypot(
                    cpu.value.std_error,
                    device.value.std_error
                ) + 1e-8
            );

            const auto repeat = gpu.price(c, cfg);

            ASSERT_TRUE(repeat.ok);

            EXPECT_DOUBLE_EQ(
                device.value.price,
                repeat.value.price
            );
        }
    }
}

TEST(PathGPU, OraclesAndReductionAgreement) {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.product = qmc::Product::GeometricAsian;
    c.steps = 32;

    qmc::MCConfig cfg;
    cfg.n_paths = 200'006;
    cfg.antithetic = true;
    cfg.blocks = 17;

    // Exercises buffer growth.
    qmc::GpuWorkspace gpu(1);

    for (auto product : {
        qmc::Product::GeometricAsian,
        qmc::Product::BarrierOut
    }) {
        c.product = product;
        c.barrier = 90;
        c.direction = qmc::BarrierDirection::Down;

        c.monitoring =
            product == qmc::Product::BarrierOut
                ? qmc::Monitoring::Continuous
                : qmc::Monitoring::Discrete;

        const double oracle =
            product == qmc::Product::GeometricAsian
                ? qmc::geometric_asian_price(c.option, c.steps)
                : qmc::down_out_call_price(c.option, c.barrier);

        cfg.reduction = qmc::Reduction::Shared;
        const auto shared = gpu.price(c, cfg);

        cfg.reduction = qmc::Reduction::Warp;
        const auto warp = gpu.price(c, cfg);

        ASSERT_TRUE(shared.ok);
        ASSERT_TRUE(warp.ok);

        EXPECT_NEAR(
            warp.value.price,
            oracle,
            6 * warp.value.std_error + 1e-8
        );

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
    }
}

TEST(PathGPU, PartialBlocksAndControlIdentity) {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.product = qmc::Product::ArithmeticAsian;
    c.steps = 1;
    c.geometric_control = true;

    qmc::MCConfig cfg;
    cfg.n_paths = 14;
    cfg.antithetic = true;

    qmc::GpuWorkspace gpu;

    for (auto reduction : {
        qmc::Reduction::Shared,
        qmc::Reduction::Warp
    }) {
        for (unsigned threads : {
            32u, 128u, 256u, 512u, 1024u
        }) {
            cfg.reduction = reduction;
            cfg.threads_per_block = threads;

            const auto r = gpu.price(c, cfg);

            ASSERT_TRUE(r.ok);

            EXPECT_NEAR(
                r.value.price,
                qmc::black_scholes_price(c.option),
                1e-11
            );

            EXPECT_LT(r.value.std_error, 1e-11);
        }
    }
}

TEST(PathGPU, BridgeBoundsAndImmediateKnockout) {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.product = qmc::Product::BarrierOut;
    c.steps = 16;

    qmc::MCConfig cfg;
    cfg.n_paths = 40'006;
    cfg.antithetic = true;
    cfg.blocks = 17;

    qmc::GpuWorkspace gpu;

    for (auto direction : {
        qmc::BarrierDirection::Up,
        qmc::BarrierDirection::Down
    }) {
        c.direction = direction;

        c.barrier =
            direction == qmc::BarrierDirection::Up ? 120 : 90;

        c.monitoring = qmc::Monitoring::Discrete;
        const auto discrete = gpu.price(c, cfg);

        c.monitoring = qmc::Monitoring::Continuous;
        const auto continuous = gpu.price(c, cfg);

        ASSERT_TRUE(discrete.ok);
        ASSERT_TRUE(continuous.ok);

        EXPECT_LE(
            continuous.value.price,
            discrete.value.price + 1e-12
        );

        c.barrier = c.option.spot;

        const auto touched = gpu.price(c, cfg);

        ASSERT_TRUE(touched.ok);
        EXPECT_DOUBLE_EQ(touched.value.price, 0);
        EXPECT_DOUBLE_EQ(touched.value.std_error, 0);
    }
}
