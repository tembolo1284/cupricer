#include <thread>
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

TEST(HostClock, SteadyConversionPreservesIntervals) {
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
    EXPECT_EQ(source,"std::chrono::steady_clock");
    EXPECT_FALSE(Clock::uses_raw());

    auto previous=Clock::now();

    for (unsigned i=0;i<100;++i) {
        const auto current=Clock::now();
        EXPECT_GE(current,previous);
        EXPECT_EQ(Clock::source(),source);
        previous=current;
    }
}

TEST(HostClock, LiveIntervalsFitEnclosingSteadyClockReadWindows) {
    using Clock=qmc::detail::HostClock;
    using Steady=std::chrono::steady_clock;

    for (unsigned trial=0;trial<3;++trial) {
        const auto s0=Steady::now();
        const auto h0=Clock::now();
        const auto s1=Steady::now();

        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        const auto s2=Steady::now();
        const auto h1=Clock::now();
        const auto s3=Steady::now();

        const double measured=qmc::detail::host_elapsed_ms(h0,h1);
        const double lower=std::chrono::duration<double,std::milli>(
            s2-s1).count();
        const double upper=std::chrono::duration<double,std::milli>(
            s3-s0).count();

        // Check elapsed clock consistency, not an assumed exact sleep.
        EXPECT_GE(measured,lower-.001);
        EXPECT_LE(measured,upper+.001);
    }
}
