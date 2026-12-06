#ifndef QMC_DETAIL_LEAST_SQUARES_HPP
#define QMC_DETAIL_LEAST_SQUARES_HPP
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace qmc::detail {
// Small dense Householder QR on a scaled polynomial design. No normal
// equations. A deficient leading polynomial basis is retried at lower degree.
inline bool qr_fit(const std::vector<double>& x, const std::vector<double>& target,
            unsigned degree, std::array<double,4>& coefficients) {
    const std::size_t n=x.size(), p=degree+1;
    if (degree>3 || target.size()!=n || n<p) return false;
    std::vector<double> a(n*p), y=target, v(n);
    for (std::size_t i=0; i<n; ++i) {
        a[i*p]=1;
        for (std::size_t j=1; j<p; ++j) a[i*p+j]=a[i*p+j-1]*x[i];
    }
    const double threshold=1e-11*std::sqrt(static_cast<double>(n));
    for (std::size_t k=0; k<p; ++k) {
        double norm=0;
        for (std::size_t i=k; i<n; ++i) norm=std::hypot(norm,a[i*p+k]);
        if (!std::isfinite(norm) || norm<=threshold) return false;
        const double alpha=-std::copysign(norm,a[k*p+k]);
        for (std::size_t i=k; i<n; ++i) v[i]=a[i*p+k];
        v[k]-=alpha;
        double vnorm=0;
        for (std::size_t i=k; i<n; ++i) vnorm=std::hypot(vnorm,v[i]);
        if (!std::isfinite(vnorm) || vnorm==0) return false;
        for (std::size_t i=k; i<n; ++i) v[i]/=vnorm;
        for (std::size_t j=k; j<p; ++j) {
            double dot=0;
            for (std::size_t i=k; i<n; ++i) dot+=v[i]*a[i*p+j];
            for (std::size_t i=k; i<n; ++i) a[i*p+j]-=2*v[i]*dot;
        }
        double dot=0;
        for (std::size_t i=k; i<n; ++i) dot+=v[i]*y[i];
        for (std::size_t i=k; i<n; ++i) y[i]-=2*v[i]*dot;
        a[k*p+k]=alpha;
    }
    coefficients.fill(0);
    for (std::size_t k=p; k-- > 0;) {
        double value=y[k];
        for (std::size_t j=k+1; j<p; ++j) value-=a[k*p+j]*coefficients[j];
        coefficients[k]=value/a[k*p+k];
        if (!std::isfinite(coefficients[k])) return false;
    }
    return true;
}
} // namespace qmc::detail
#endif
