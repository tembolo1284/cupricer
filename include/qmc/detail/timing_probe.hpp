#ifndef QMC_DETAIL_TIMING_PROBE_HPP
#define QMC_DETAIL_TIMING_PROBE_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>
#include <time.h>

namespace qmc::detail {

struct HostStamp {
    std::chrono::steady_clock::time_point steady;
    std::chrono::system_clock::time_point wall;
    std::int64_t raw_seconds{};
    long raw_nanoseconds{};
    bool raw_available{};
};

inline HostStamp host_stamp() {
    HostStamp s;
    s.steady=std::chrono::steady_clock::now();
    s.wall=std::chrono::system_clock::now();
#ifdef CLOCK_MONOTONIC_RAW
    timespec raw{};
    if (::clock_gettime(CLOCK_MONOTONIC_RAW,&raw)==0) {
        s.raw_seconds=static_cast<std::int64_t>(raw.tv_sec);
        s.raw_nanoseconds=raw.tv_nsec;
        s.raw_available=true;
    }
#endif
    return s;
}

struct HostDurations {
    double steady_ms{}, wall_ms{};
    std::optional<double> raw_ms;
};

inline HostDurations host_durations(const HostStamp& a,const HostStamp& b) {
    HostDurations d;
    d.steady_ms=std::chrono::duration<double,std::milli>(b.steady-a.steady).count();
    d.wall_ms=std::chrono::duration<double,std::milli>(b.wall-a.wall).count();
    if (a.raw_available && b.raw_available)
        d.raw_ms=static_cast<double>(b.raw_seconds-a.raw_seconds)*1000.0+
            static_cast<double>(b.raw_nanoseconds-a.raw_nanoseconds)*1e-6;
    return d;
}

// A diagnostic budget, not a guarantee about physical clock agreement.
inline bool materially_larger(double a,double b) {
    return a>b+0.05+0.02*std::abs(b);
}

struct TimingSummary {
    double minimum{},median{},p95{},maximum{};
};

inline TimingSummary timing_summary(std::span<const double> values) {
    if (values.empty())
        throw std::invalid_argument("cannot summarize empty timings");

    std::vector<double> sorted(values.begin(),values.end());
    for (double x:sorted)
        if (!std::isfinite(x))
            throw std::invalid_argument("non-finite timing");

    std::sort(sorted.begin(),sorted.end());
    const std::size_t n=sorted.size(),middle=n/2;
    const double median=n%2 ? sorted[middle] :
        std::midpoint(sorted[middle-1],sorted[middle]);
    const auto rank=static_cast<std::size_t>(
        std::ceil(.95*static_cast<double>(n)));

    return {
        sorted.front(),
        median,
        sorted[std::min(n-1,rank-1)],
        sorted.back()
    };
}

} // namespace qmc::detail

#endif
