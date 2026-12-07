#include "qmc/detail/host_clock.hpp"
#include "qmc/paths.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    try {
        std::cerr << "host_clock=" << qmc::detail::HostClock::source() << '\n';

        const auto argument = [&](int i, unsigned fallback) {
            if (argc <= i) {
                return fallback;
            }

            std::size_t used{};
            const std::string text = argv[i];
            const auto value = std::stoul(text, &used);

            if (used != text.size() || value > 16'000'000) {
                throw std::invalid_argument("invalid argument");
            }

            return static_cast<unsigned>(value);
        };

        qmc::MCConfig cfg;
        cfg.n_paths = argument(1, 100'000);
        cfg.antithetic = true;

        const unsigned steps = argument(2, 32);
        const unsigned workers = argument(3, 0);
        const unsigned repeats = argument(4, 5);

        if (argc > 5 ||
            cfg.n_paths < 4 ||
            cfg.n_paths % 2 ||
            steps < 1 ||
            steps > 65536 ||
            workers > 1024 ||
            repeats < 1 ||
            repeats > 100) {
            throw std::invalid_argument(
                "usage: path_benchmark "
                "[even paths] [steps] [workers: 0=auto] [repeats]"
            );
        }

        qmc::Contract c;

        c.option = {
            100, 100, .05, .2, 1, qmc::OptionType::Call
        };

        c.steps = steps;

        std::cout
            << std::setprecision(10)
            << "# hardware_threads="
            << std::thread::hardware_concurrency()
            << " requested_workers=" << workers << '\n'
            << "product,backend,paths,steps,price,se,"
               "kernel_ms,total_ms,total_ms_times_se_squared\n";

        auto report = [&](
            const char* name,
            const char* backend,
            auto run
        ) {
            const auto warm = run();

            if (!warm.ok) {
                throw std::runtime_error(
                    std::string(qmc::error_message(warm.error))
                );
            }

            std::vector<double> times;
            std::vector<double> kernels;
            qmc::PriceResult r;

            for (unsigned i = 0; i < repeats; ++i) {
                r = run();

                if (!r.ok) {
                    throw std::runtime_error(
                        std::string(qmc::error_message(r.error))
                    );
                }

                times.push_back(r.value.total_ms);
                kernels.push_back(r.value.kernel_ms);
            }

            auto median = [](std::vector<double> x) {
                std::sort(x.begin(), x.end());

                return .5 * (
                    x[(x.size() - 1) / 2] +
                    x[x.size() / 2]
                );
            };

            const double ms = median(times);

            std::cout
                << name << ','
                << backend << ','
                << cfg.n_paths << ','
                << (c.product == qmc::Product::European ? 1 : steps)
                << ',' << r.value.price
                << ',' << r.value.std_error
                << ',' << median(kernels)
                << ',' << ms
                << ',' << ms * r.value.std_error * r.value.std_error
                << '\n';
        };

#ifdef QMC_WITH_CUDA
        qmc::GpuWorkspace workspace;
#endif

        auto benchmark = [&](const char* name) {
            report(name, "cpu-serial", [&] {
                return qmc::price_cpu(c, cfg, 1);
            });

            report(name, "cpu-parallel", [&] {
                return qmc::price_cpu(c, cfg, workers);
            });

#ifdef QMC_WITH_CUDA
            report(name, "gpu-fresh", [&] {
                const auto start =
                    qmc::detail::HostClock::now();

                qmc::PriceResult r;

                {
                    qmc::GpuWorkspace fresh;
                    r = fresh.price(c, cfg);
                }

                r.value.total_ms =
                    std::chrono::duration<double, std::milli>(
                        qmc::detail::HostClock::now() - start
                    ).count();

                return r;
            });

            report(name, "gpu-reused", [&] {
                return workspace.price(c, cfg);
            });
#endif
        };

        c.product = qmc::Product::European;
        benchmark("european");

        c.product = qmc::Product::GeometricAsian;
        benchmark("geometric-asian");

        c.product = qmc::Product::ArithmeticAsian;
        benchmark("arithmetic-asian");

        c.geometric_control = true;
        benchmark("arithmetic-asian-control");

        c.geometric_control = false;
        c.product = qmc::Product::BarrierOut;
        c.barrier = 90;
        c.direction = qmc::BarrierDirection::Down;

        benchmark("down-out-discrete");

        c.monitoring = qmc::Monitoring::Continuous;
        benchmark("down-out-continuous");

        c.monitoring = qmc::Monitoring::Discrete;

        c.product = qmc::Product::FixedLookback;
        benchmark("fixed-lookback");

        c.product = qmc::Product::FloatingLookback;
        benchmark("floating-lookback");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
