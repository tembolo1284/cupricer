#ifndef QMC_DETAIL_HOST_CLOCK_HPP
#define QMC_DETAIL_HOST_CLOCK_HPP

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <string_view>
#include <system_error>
#include <time.h>

namespace qmc::detail {

// Select once per process. Never mix clock domains inside an interval.
class HostClock {
public:
    using rep=std::int64_t;
    using period=std::nano;
    using duration=std::chrono::duration<rep,period>;
    using time_point=std::chrono::time_point<HostClock>;
    static constexpr bool is_steady=true;

    static bool uses_raw() noexcept {
        static const bool selected=[] {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
            timespec value{};
            return ::clock_gettime(CLOCK_MONOTONIC_RAW,&value)==0;
#else
            return false;
#endif
        }();
        return selected;
    }

    static std::string_view source() noexcept {
        return uses_raw()
            ? "CLOCK_MONOTONIC_RAW"
            : "std::chrono::steady_clock";
    }

    static time_point from_steady(
        std::chrono::steady_clock::time_point value) noexcept
    {
        return time_point(std::chrono::duration_cast<duration>(
            value.time_since_epoch()));
    }

    static time_point now() {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
        if (uses_raw()) {
            timespec value{};
            if (::clock_gettime(CLOCK_MONOTONIC_RAW,&value)!=0)
                throw std::system_error(
                    errno,
                    std::generic_category(),
                    "CLOCK_MONOTONIC_RAW failed after selection");

            return time_point(
                std::chrono::duration_cast<duration>(
                    std::chrono::seconds(value.tv_sec))+
                std::chrono::nanoseconds(value.tv_nsec));
        }
#endif
        return from_steady(std::chrono::steady_clock::now());
    }
};

inline double host_elapsed_ms(
    HostClock::time_point begin,
    HostClock::time_point end) noexcept
{
    return std::chrono::duration<double,std::milli>(
        end-begin).count();
}

} // namespace qmc::detail

#endif
