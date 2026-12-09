#include "cupricer/cup_stencils.h"
#include "qmc/black_scholes.hpp"

#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {
struct Delete {
    void operator()(cup_context* p) const {
        EXPECT_EQ(cup_context_destroy(p), CUP_OK);
    }
};

using Context = std::unique_ptr<cup_context, Delete>;

Context create(uint32_t backend, uint32_t workers = 1) {
    cup_context_config_v1 c{sizeof(c), 1, backend, workers, 0, 0};
    cup_context* p = nullptr;
    cup_error e{};
    EXPECT_EQ(cup_context_create_v1(&c, &p, &e), CUP_OK) << e.message;
    return Context(p);
}

cup_european_v1 option() {
    return {sizeof(cup_european_v1), 1, 100, 100, .95, .2, 1, CUP_CALL, 0};
}

cup_stencil_v1 stencil() {
    cup_stencil_v1 s{};
    s.struct_size = sizeof(s);
    s.abi_version = 1;
    s.leg_count = 1;
    s.legs[0] = option();
    s.coefficients[0] = 1;
    return s;
}

cup_mc_config_v1 config(uint64_t paths = 131072) {
    return {sizeof(cup_mc_config_v1), 1, paths, 43, 1, 0};
}

int evaluate(
    cup_context* c,
    const cup_stencil_v1& s,
    const cup_mc_config_v1& m,
    cup_result_v1& r
) {
    return cup_evaluate_stencils_v1(
        c, &s, 1, &m, &r, 1, sizeof(r), nullptr
    );
}

double oracle(const cup_european_v1& o) {
    return o.discount * qmc::black_scholes_price({
        o.forward, o.strike, 0, o.volatility, o.expiry,
        o.option_type == CUP_CALL
            ? qmc::OptionType::Call : qmc::OptionType::Put
    });
}

void exercise(uint32_t backend) {
    auto c = create(backend);
    ASSERT_TRUE(c);

    auto s = stencil();
    auto m = config();
    cup_result_v1 r{}, legacy{};

    ASSERT_EQ(evaluate(c.get(), s, m, r), CUP_OK);
    ASSERT_EQ(cup_price_european_v1(
        c.get(), &s.legs[0], 1, &m, &legacy, 1, sizeof(legacy), nullptr
    ), CUP_OK);

    EXPECT_DOUBLE_EQ(r.price, legacy.price);
    EXPECT_DOUBLE_EQ(r.standard_error, legacy.standard_error);
    EXPECT_EQ(r.actual_backend, backend);

    s.leg_count = 2;
    s.legs[1] = s.legs[0];
    s.coefficients[0] = -1;
    s.coefficients[1] = 1;

    ASSERT_EQ(evaluate(c.get(), s, m, r), CUP_OK);
    EXPECT_DOUBLE_EQ(r.price, 0);
    EXPECT_DOUBLE_EQ(r.standard_error, 0);

    for (unsigned metric = 0; metric < 3; ++metric) {
        s = stencil();

        if (metric == 1) {
            s.leg_count = 3;
            s.legs[1] = s.legs[2] = s.legs[0];
            s.legs[1].forward += 1;
            s.legs[2].forward -= 1;
            s.coefficients[0] = -2;
            s.coefficients[1] = s.coefficients[2] = 1;
        } else {
            s.leg_count = 2;
            s.legs[1] = s.legs[0];
            const double h = metric == 0 ? .5 : .002;

            if (metric == 0) {
                s.legs[0].forward += h;
                s.legs[1].forward -= h;
            } else {
                s.legs[0].volatility += h;
                s.legs[1].volatility -= h;
            }

            s.coefficients[0] = .5 / h;
            s.coefficients[1] = -.5 / h;
        }

        double target = 0;
        for (unsigned j = 0; j < s.leg_count; ++j)
            target += s.coefficients[j] * oracle(s.legs[j]);

        ASSERT_EQ(evaluate(c.get(), s, m, r), CUP_OK);
        EXPECT_NEAR(r.price, target, 5 * r.standard_error + 1e-9);

        cup_result_v1 repeat{};
        ASSERT_EQ(evaluate(c.get(), s, m, repeat), CUP_OK);
        EXPECT_DOUBLE_EQ(r.price, repeat.price);
        EXPECT_DOUBLE_EQ(r.standard_error, repeat.standard_error);
    }

    for (const uint64_t n : {4, 258, 514}) {
        s = stencil();
        s.legs[0].volatility = 0;
        s.legs[0].forward = 120;
        s.coefficients[0] = -2;
        m = config(n);

        ASSERT_EQ(evaluate(c.get(), s, m, r), CUP_OK);
        EXPECT_DOUBLE_EQ(r.price, -38);
        EXPECT_DOUBLE_EQ(r.standard_error, 0);
        EXPECT_EQ(r.observations, n / 2);
    }

    std::vector<cup_stencil_v1> batch(CUP_MAX_BATCH, s);
    std::vector<cup_result_v1> out(batch.size());

    ASSERT_EQ(cup_evaluate_stencils_v1(
        c.get(), batch.data(), batch.size(), &m,
        out.data(), out.size(), sizeof(out[0]), nullptr
    ), CUP_OK);

    for (const auto& x : out)
        EXPECT_DOUBLE_EQ(x.price, -38);
}
} // namespace

TEST(CupRiskCPU, CouplingAnalyticalStencilsAndReuse) {
    exercise(CUP_CPU);
}

TEST(CupRiskCPU, ValidationLeavesAllOutputsUnchanged) {
    auto c = create(CUP_CPU);
    ASSERT_TRUE(c);

    auto m = config(4);
    std::array<cup_stencil_v1, 2> s{stencil(), stencil()};
    std::array<cup_result_v1, 2> output{};
    output[0].price = 123;
    output[1].price = 456;
    const auto original = output;

    auto check = [&](int expected) {
        EXPECT_EQ(cup_evaluate_stencils_v1(
            c.get(), s.data(), s.size(), &m,
            output.data(), output.size(), sizeof(output[0]), nullptr
        ), expected);
        EXPECT_EQ(
            std::memcmp(output.data(), original.data(), sizeof(output)), 0
        );
    };

    s[1].leg_count = 4;
    check(CUP_INVALID_ARGUMENT);

    s[1] = stencil();
    s[1].abi_version = 2;
    check(CUP_ABI_MISMATCH);

    s[1] = stencil();
    s[1].coefficients[0] = std::numeric_limits<double>::infinity();
    check(CUP_INVALID_ARGUMENT);

    s[1] = stencil();
    s[1].legs[0].volatility = 1e308;
    check(CUP_NUMERICAL_FAILURE);
}

TEST(CupRiskCPU, WorkerInvarianceAndUnpairedCounts) {
    auto a = create(CUP_CPU, 1);
    auto b = create(CUP_CPU, 4);
    ASSERT_TRUE(a && b);

    auto s = stencil();
    auto m = config(1027);
    m.antithetic = 0;
    cup_result_v1 x{}, y{};

    ASSERT_EQ(evaluate(a.get(), s, m, x), CUP_OK);
    ASSERT_EQ(evaluate(b.get(), s, m, y), CUP_OK);
    EXPECT_DOUBLE_EQ(x.price, y.price);
    EXPECT_DOUBLE_EQ(x.standard_error, y.standard_error);
    EXPECT_EQ(x.observations, 1027u);
    EXPECT_EQ(cup_stencil_api_version(), 1u);
}

#ifdef CUP_TEST_CUDA
TEST(CupRiskGPU, CouplingAnalyticalStencilsAndReuse) {
    exercise(CUP_CUDA);
}
#endif
