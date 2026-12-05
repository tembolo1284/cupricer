#ifndef QMC_DETAIL_CPU_NORMAL_HPP
#define QMC_DETAIL_CPU_NORMAL_HPP

#include <Random123/philox.h>

#include <cmath>
#include <cstdint>
#include <numbers>

namespace qmc::detail {

struct CpuNormal {
    std::uint64_t seed;
    std::uint64_t observation;
    std::uint64_t draw = 0;

    bool cached = false;
    double spare = 0;

    double operator()() {
        if (cached) {
            cached = false;
            return spare;
        }

        r123::Philox4x32 rng;

        r123::Philox4x32::ctr_type counter = {{
            static_cast<std::uint32_t>(observation),
            static_cast<std::uint32_t>(observation >> 32),
            static_cast<std::uint32_t>(draw),
            static_cast<std::uint32_t>(draw >> 32)
        }};

        r123::Philox4x32::key_type key = {{
            static_cast<std::uint32_t>(seed),
            static_cast<std::uint32_t>(seed >> 32)
        }};

        ++draw;

        const auto r = rng(counter, key);

        // 52 bits plus a half-unit offset give open-interval uniforms.
        const auto uniform = [](
            std::uint32_t a,
            std::uint32_t b
        ) {
            const std::uint64_t bits =
                (static_cast<std::uint64_t>(a) << 20) |
                (b >> 12);

            return (static_cast<double>(bits) + 0.5) * 0x1p-52;
        };

        const double radius =
            sqrt(-2 * log(uniform(r[0], r[1])));

        const double angle =
            2 * std::numbers::pi * uniform(r[2], r[3]);

        spare = radius * sin(angle);
        cached = true;

        return radius * cos(angle);
    }
};

} // namespace qmc::detail

#endif
