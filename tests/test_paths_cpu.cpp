#include "qmc/paths.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/detail/path_sample.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {

qmc::Contract contract(qmc::Product product) {
    qmc::Contract c;

    c.option = {
        100, 100, .05, .2, 1, qmc::OptionType::Call
    };

    c.product = product;
    c.steps = 16;
    c.barrier = 90;
    c.direction = qmc::BarrierDirection::Down;

    return c;
}

qmc::MCConfig config() {
    qmc::MCConfig cfg;
    cfg.n_paths = 100'000;
    cfg.antithetic = true;
    return cfg;
}

void near_oracle(const qmc::PriceResult& r, double truth) {
    ASSERT_TRUE(r.ok) << qmc::error_message(r.error);

    EXPECT_NEAR(
        r.value.price,
        truth,
        6 * r.value.std_error + 1e-9
    );
}

} // namespace

TEST(PathOracle, OneFixingAsianEqualsEuropean) {
    auto c = contract(qmc::Product::GeometricAsian);

    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        c.option.type = type;

        EXPECT_NEAR(
            qmc::geometric_asian_price(c.option, 1),
            qmc::black_scholes_price(c.option),
            1e-12
        );
    }
}

TEST(PathCPU, EuropeanAndGeometricOracles) {
    auto cfg = config();

    for (auto type : {
        qmc::OptionType::Call,
        qmc::OptionType::Put
    }) {
        auto c = contract(qmc::Product::European);
        c.option.type = type;

        near_oracle(
            qmc::price_cpu(c, cfg, 2),
            qmc::black_scholes_price(c.option)
        );

        c.product = qmc::Product::GeometricAsian;

        near_oracle(
            qmc::price_cpu(c, cfg, 2),
            qmc::geometric_asian_price(c.option, c.steps)
        );
    }
}

TEST(PathCPU, OneFixingArithmeticControlIsExact) {
    auto c = contract(qmc::Product::ArithmeticAsian);
    c.steps = 1;
    c.geometric_control = true;

    const auto r = qmc::price_cpu(c, config(), 2);

    ASSERT_TRUE(r.ok);

    EXPECT_NEAR(
        r.value.price,
        qmc::black_scholes_price(c.option),
        1e-12
    );

    EXPECT_LT(r.value.std_error, 1e-12);
}

TEST(PathCPU, ControlReducesAsianError) {
    auto c = contract(qmc::Product::ArithmeticAsian);

    const auto plain = qmc::price_cpu(c, config(), 2);

    c.geometric_control = true;

    const auto controlled = qmc::price_cpu(c, config(), 2);

    ASSERT_TRUE(plain.ok);
    ASSERT_TRUE(controlled.ok);

    EXPECT_LT(
        controlled.value.std_error,
        plain.value.std_error * .2
    );

    EXPECT_NEAR(
        plain.value.price,
        controlled.value.price,
        6 * (plain.value.std_error + controlled.value.std_error)
    );
}

TEST(PathCPU, ContinuousBarrierOracleAndDiscreteBound) {
    auto c = contract(qmc::Product::BarrierOut);
    c.steps = 1;

    const auto discrete = qmc::price_cpu(c, config(), 2);

    c.monitoring = qmc::Monitoring::Continuous;

    const auto continuous = qmc::price_cpu(c, config(), 2);

    near_oracle(
        continuous,
        qmc::down_out_call_price(c.option, c.barrier)
    );

    ASSERT_TRUE(discrete.ok);
    ASSERT_TRUE(continuous.ok);

    EXPECT_LE(continuous.value.price, discrete.value.price);

    c.steps = 32;

    near_oracle(
        qmc::price_cpu(c, config(), 2),
        qmc::down_out_call_price(c.option, c.barrier)
    );
}

TEST(PathCPU, WorkerCountDoesNotChangeResults) {
    auto cfg = config();
    cfg.n_paths = 16'384;

    for (auto product : {
        qmc::Product::European,
        qmc::Product::ArithmeticAsian,
        qmc::Product::GeometricAsian,
        qmc::Product::BarrierOut,
        qmc::Product::FixedLookback,
        qmc::Product::FloatingLookback
    }) {
        auto c = contract(product);

        c.geometric_control =
            product == qmc::Product::ArithmeticAsian;

        const auto a = qmc::price_cpu(c, cfg, 1);
        ASSERT_TRUE(a.ok);

        for (unsigned workers : {2u, 4u, 0u}) {
            const auto b = qmc::price_cpu(c, cfg, workers);

            ASSERT_TRUE(b.ok);

            EXPECT_DOUBLE_EQ(a.value.price, b.value.price);
            EXPECT_DOUBLE_EQ(a.value.std_error, b.value.std_error);

            EXPECT_EQ(
                b.value.n_observations,
                cfg.n_paths / 2
            );
        }
    }
}

TEST(PathPayoff, KnownPathAndLookbackConventions) {
    // With zero log drift, these shocks produce 100, 200, 50.
    struct Normal {
        unsigned i = 0;

        double operator()() {
            return i++ == 0
                ? std::log(2.)
                : -std::log(4.);
        }
    };

    auto c = contract(qmc::Product::FixedLookback);

    c.option.rate = .5;
    c.option.vol = 1;
    c.option.maturity = 2;
    c.steps = 2;

    auto payoff = [&] {
        Normal normal;
        return qmc::detail::sample(c, false, 0, normal);
    };

    EXPECT_NEAR(payoff(), 100 * std::exp(-1.), 1e-12);

    c.option.type = qmc::OptionType::Put;
    EXPECT_NEAR(payoff(), 50 * std::exp(-1.), 1e-12);

    c.product = qmc::Product::FloatingLookback;
    EXPECT_NEAR(payoff(), 150 * std::exp(-1.), 1e-12);

    c.option.type = qmc::OptionType::Call;
    EXPECT_NEAR(payoff(), 0, 1e-12);
}

TEST(PathCPU, InitialBarrierTouchKnocksOut) {
    auto c = contract(qmc::Product::BarrierOut);
    c.barrier = c.option.spot;

    auto cfg = config();
    cfg.n_paths = 100;

    for (auto direction : {
        qmc::BarrierDirection::Up,
        qmc::BarrierDirection::Down
    }) {
        for (auto monitoring : {
            qmc::Monitoring::Discrete,
            qmc::Monitoring::Continuous
        }) {
            c.direction = direction;
            c.monitoring = monitoring;

            const auto r = qmc::price_cpu(c, cfg);

            ASSERT_TRUE(r.ok);
            EXPECT_DOUBLE_EQ(r.value.price, 0);
            EXPECT_DOUBLE_EQ(r.value.std_error, 0);
        }
    }
}

TEST(PathValidation, RejectsUnsupportedContracts) {
    auto c = contract(qmc::Product::ArithmeticAsian);
    auto cfg = config();

    c.steps = 0;
    EXPECT_FALSE(qmc::price_cpu(c, cfg).ok);

    c.steps = 16;
    cfg.precision = qmc::Precision::Float;

    EXPECT_EQ(
        qmc::price_cpu(c, cfg).error,
        qmc::Error::UnsupportedPrecision
    );

    cfg.precision = qmc::Precision::Double;
    c.monitoring = qmc::Monitoring::Continuous;

    EXPECT_FALSE(qmc::price_cpu(c, cfg).ok);

    c.monitoring = qmc::Monitoring::Discrete;

    EXPECT_EQ(
        qmc::price_cpu(c, cfg, 1025).error,
        qmc::Error::InvalidWorkerCount
    );

    c.product = qmc::Product::FixedLookback;
    c.geometric_control = true;

    EXPECT_FALSE(qmc::price_cpu(c, cfg).ok);
}
