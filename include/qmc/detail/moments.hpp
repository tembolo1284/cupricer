#ifndef QMC_DETAIL_MOMENTS_HPP
#define QMC_DETAIL_MOMENTS_HPP

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define QMC_HD __host__ __device__
#else
#define QMC_HD
#endif

namespace qmc::detail {

// Mergeable Welford statistics avoid subtracting two large raw moments.
struct Moments {
    unsigned long long count{};
    double mean{};
    double m2{};

    QMC_HD void add(double x) {
        ++count;

        const double delta = x - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (x - mean);
    }

    QMC_HD void merge(const Moments& b) {
        if (b.count == 0) {
            return;
        }

        if (count == 0) {
            *this = b;
            return;
        }

        const double a_n = static_cast<double>(count);
        const double b_n = static_cast<double>(b.count);
        const double total = a_n + b_n;
        const double delta = b.mean - mean;

        mean += delta * (b_n / total);
        m2 += b.m2 + delta * delta * a_n * (b_n / total);
        count += b.count;
    }

    double standard_error() const {
        if (count < 2) {
            return 0.0;
        }

        const double n = static_cast<double>(count);
        return std::sqrt((m2 > 0.0 ? m2 : 0.0) / (n - 1.0) / n);
    }
};

} // namespace qmc::detail

#undef QMC_HD

#endif
