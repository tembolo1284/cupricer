#include "qmc/detail/host_clock.hpp"
#include "qmc/detail/timing_probe.hpp"

#include <gtest/gtest.h>
#include <limits>

TEST(TimingStatistics, SummarizesUnorderedSamples) {
    const std::vector<double> values{4,1,3,2};
    const auto s=qmc::detail::timing_summary(values);

    EXPECT_DOUBLE_EQ(s.minimum,1);
    EXPECT_DOUBLE_EQ(s.median,2.5);
    EXPECT_DOUBLE_EQ(s.p95,4);
    EXPECT_DOUBLE_EQ(s.maximum,4);
}

TEST(TimingStatistics, PreservesNegativeWallClockDiagnostics) {
    const std::vector<double> values{-3,1,2};
    const auto s=qmc::detail::timing_summary(values);

    EXPECT_DOUBLE_EQ(s.minimum,-3);
    EXPECT_DOUBLE_EQ(s.median,1);

    const std::vector<double> empty;
    EXPECT_THROW(
        qmc::detail::timing_summary(empty),
        std::invalid_argument);

    const std::vector<double> invalid{
        std::numeric_limits<double>::quiet_NaN()
    };
    EXPECT_THROW(
        qmc::detail::timing_summary(invalid),
        std::invalid_argument);
}

TEST(TimingClocks, HandlesSecondBoundaryAndUnavailableRawClock) {
    qmc::detail::HostStamp a,b;
    a.raw_available=b.raw_available=true;
    a.raw_seconds=10;
    a.raw_nanoseconds=999000000;
    b.raw_seconds=11;
    b.raw_nanoseconds=1000000;

    b.steady=a.steady+std::chrono::milliseconds(2);
    b.wall=a.wall-std::chrono::milliseconds(7);

    const auto d=qmc::detail::host_durations(a,b);
    EXPECT_DOUBLE_EQ(d.steady_ms,2);
    EXPECT_DOUBLE_EQ(d.wall_ms,-7);
    ASSERT_TRUE(d.raw_ms);
    EXPECT_NEAR(*d.raw_ms,2,1e-12);

    b.raw_available=false;
    EXPECT_FALSE(qmc::detail::host_durations(a,b).raw_ms);
}

TEST(TimingClocks, FlagsMaterialDifferencesWithoutChangingValues) {
    EXPECT_FALSE(qmc::detail::materially_larger(6.01,6));
    EXPECT_TRUE(qmc::detail::materially_larger(6.4,6));
    EXPECT_FALSE(qmc::detail::materially_larger(3,6));
}

TEST(HostClock, KnownDurationsPreserveSubMillisecondPrecision) {
    using Clock=qmc::detail::HostClock;

    const Clock::time_point a{Clock::duration{999000000}};
    const Clock::time_point b{Clock::duration{1001123456}};

    EXPECT_NEAR(
        qmc::detail::host_elapsed_ms(a,b),
        2.123456,
        1e-12);
    EXPECT_NEAR(
        qmc::detail::host_elapsed_ms(b,a),
        -2.123456,
        1e-12);
}

TEST(HostClock, PortableFallbackConvertsSteadyIntervals) {
    const auto a=std::chrono::steady_clock::time_point{};
    const auto b=a+std::chrono::microseconds(1250);

    EXPECT_DOUBLE_EQ(
        qmc::detail::host_elapsed_ms(
            qmc::detail::HostClock::from_steady(a),
            qmc::detail::HostClock::from_steady(b)),
        1.25);
}

TEST(HostClock, SourceIsStableAndReadsAreMonotonic) {
    using Clock=qmc::detail::HostClock;

    const auto source=Clock::source();
    EXPECT_TRUE(
        source=="CLOCK_MONOTONIC_RAW" ||
        source=="std::chrono::steady_clock");

    auto previous=Clock::now();

    for (unsigned i=0;i<100;++i) {
        const auto current=Clock::now();
        EXPECT_GE(current,previous);
        EXPECT_EQ(Clock::source(),source);
        previous=current;
    }
}
