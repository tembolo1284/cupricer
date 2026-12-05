#include <cmath>
#include <iomanip>
#include <iostream>

#include "qmc/black_scholes.hpp"
#include "qmc/pricer.hpp"

int main() {
    const qmc::OptionSpec opt{
        100, 100, 0.05, 0.2, 1, qmc::OptionType::Call
    };

    qmc::MCConfig cfg;
    cfg.n_paths = 10'000'000;
    cfg.antithetic = true;

    const auto result = qmc::price_european(opt, cfg);

    if (!result.ok) {
        std::cerr << qmc::error_message(result.error) << '\n';
        return 1;
    }

    const auto& r = result.value;
    const double analytic = qmc::black_scholes_price(opt);

    std::cout << std::fixed << std::setprecision(6)
              << "European call, antithetic, double, warp\n"
              << "paths       : " << r.n_paths << '\n'
              << "observations: " << r.n_observations << '\n'
              << "MC price    : " << r.price << '\n'
              << "std error   : " << r.std_error << '\n'
              << "analytic    : " << analytic << '\n'
              << "95% CI      : [" << r.price - 1.96 * r.std_error
              << ", " << r.price + 1.96 * r.std_error << "]\n"
              << "kernel ms   : " << r.kernel_ms << '\n'
              << "total ms    : " << r.total_ms << '\n'
              << "blocks      : " << r.blocks << '\n';

    if (r.std_error > 0) {
        std::cout << "z score     : "
                  << (r.price - analytic) / r.std_error << '\n';
    } else {
        std::cout
            << "z score     : undefined (zero estimated standard error)\n";
    }

    return std::isfinite(r.price) && std::isfinite(r.std_error) ? 0 : 1;
}
