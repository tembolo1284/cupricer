#include "qmc/pde.hpp"

#include <gtest/gtest.h>
#include <cmath>

TEST(PdeGPU, MixedBatchMatchesCpuAndReusesWorkspace) {
    qmc::PdeWorkspace w;
    std::vector<qmc::PdeRequest> p;

    for (double rate:{-.05,.05}) {
        for (auto type:{
            qmc::OptionType::Call,
            qmc::OptionType::Put})
        {
            for (auto exercise:{
                qmc::PdeExercise::European,
                qmc::PdeExercise::American})
            {
                p.push_back({
                    {100,100,rate,.2,1,type},
                    exercise
                });
            }
        }
    }

    p.push_back({
        {103,100,.05,0,1,qmc::OptionType::Put}
    });
    p.push_back({
        {103,100,.05,.2,0,qmc::OptionType::Call}
    });

    // Include non-power-of-two, tiny and larger systems and grow/shrink reuse.
    for (unsigned n:{4u,63u,128u,63u}) {
        qmc::PdeConfig c;
        c.space_steps=n;
        c.time_steps=80;

        auto compare=[
            &
        ](std::span<const qmc::PdeRequest> batch) {
            const auto cpu=qmc::price_pde_cpu_batch(batch,c);
            const auto gpu=w.price(batch,c);

            ASSERT_TRUE(cpu.ok);
            ASSERT_TRUE(gpu.ok);
            ASSERT_EQ(cpu.values.size(),gpu.values.size());
            EXPECT_GE(gpu.device_ms,0);
            EXPECT_GE(gpu.total_ms,0);

            for (std::size_t j=0;j<batch.size();++j) {
                EXPECT_NEAR(
                    cpu.values[j].price,
                    gpu.values[j].price,
                    2e-8);

                ASSERT_EQ(
                    cpu.values[j].grid.size(),
                    gpu.values[j].grid.size());

                for (std::size_t i=0;
                     i<cpu.values[j].grid.size();
                     ++i)
                {
                    EXPECT_NEAR(
                        cpu.values[j].grid[i],
                        gpu.values[j].grid[i],
                        2e-7);
                }
            }
        };

        compare(p);
        compare(std::span(p).first(1));
        compare(p);
    }
}

TEST(PdeGPU, RejectsRequestsAndPsorBeforeLaunch) {
    qmc::PdeWorkspace w;
    qmc::PdeConfig c;
    std::vector<qmc::PdeRequest> p{
        {{100,100,.05,.2,1,qmc::OptionType::Put}}
    };

    EXPECT_EQ(
        w.price({},c).error,
        qmc::PdeError::InvalidBatch);

    c.solver=qmc::PdeSolver::Psor;
    EXPECT_EQ(
        w.price(p,c).error,
        qmc::PdeError::UnsupportedSolver);

    c={};
    c.space_steps=3;
    EXPECT_EQ(
        w.price(p,c).error,
        qmc::PdeError::InvalidConfig);
}
