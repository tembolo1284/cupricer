#ifndef QMC_DETAIL_HOST_CLOCK_HPP
#define QMC_DETAIL_HOST_CLOCK_HPP
#include <chrono>
#include <cstdint>
#include <string_view>

namespace qmc::detail {
// Production clock policy; RAW remains diagnostic only.
class HostClock {
public:
    using rep=std::int64_t;
    using period=std::nano;
    using duration=std::chrono::duration<rep,period>;
    using time_point=std::chrono::time_point<HostClock>;
    static constexpr bool is_steady=true;

    static constexpr bool uses_raw() noexcept { return false; }

    static constexpr std::string_view source() noexcept {
        return "std::chrono::steady_clock";
    }

    static time_point from_steady(
        std::chrono::steady_clock::time_point value) noexcept {
        return time_point(std::chrono::duration_cast<duration>(
            value.time_since_epoch()));
    }

    static time_point now() noexcept {
        return from_steady(std::chrono::steady_clock::now());
    }
};

inline double host_elapsed_ms(HostClock::time_point begin,
                              HostClock::time_point end) noexcept {
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

} // namespace qmc::detail
#endif
