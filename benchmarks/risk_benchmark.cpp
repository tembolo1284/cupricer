#include "qmc/detail/host_clock.hpp"
#include "qmc/risk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        std::cerr << "host_clock=" << qmc::detail::HostClock::source() << '\n';

        auto arg = [&](int i, unsigned fallback) {
            if (argc <= i) {
                return fallback;
            }

            std::size_t used{};
            const std::string text = argv[i];
            const auto value = std::stoul(text, &used);

            if (used != text.size() || value > 16'000'000) {
                throw std::invalid_argument(
                    "invalid argument"
                );
            }

            return static_cast<unsigned>(value);
        };

        qmc::MCConfig cfg;
        cfg.n_paths = arg(1, 100'000);
        cfg.antithetic = true;

        const unsigned workers = arg(2, 4);
        const unsigned repeats = arg(3, 5);

        cfg.blocks = arg(4, 0);

        if (argc > 6 ||
            cfg.n_paths < 4 ||
            cfg.n_paths % 2 ||
            workers > 1024 ||
            repeats < 1 ||
            repeats > 100) {
            throw std::invalid_argument(
                "usage: risk_benchmark "
                "[even paths] "
                "[workers: 0=auto] "
                "[repeats] "
                "[blocks: 0=auto] "
                "[metric: all]"
            );
        }

        const std::string selected =
            argc > 5 ? argv[5] : "all";

        if (selected != "all" &&
            selected != "price" &&
            selected != "fd-delta" &&
            selected != "fd-gamma" &&
            selected != "fd-vega" &&
            selected != "pathwise-delta" &&
            selected != "pathwise-vega" &&
            selected != "lr-delta") {
            throw std::invalid_argument(
                "unknown metric filter"
            );
        }

        qmc::Contract c;

        c.option = {
            100, 100, .05, .2, 1, qmc::OptionType::Call
        };

        std::vector<qmc::Position> positions;

        for (double strike : {90., 100., 110., 120.}) {
            c.option.strike = strike;

            positions.push_back({
                c,
                strike <= 100 ? 1.0 : -1.0
            });
        }

        std::cout
            << std::setprecision(10)
            << "metric,spot_bump,vol_bump,requested_blocks,"
               "backend,portfolio,se,analytic_target,z,"
               "kernel_ms,total_ms,total_ms_times_se_squared\n";

        auto oracle = [&](qmc::Evaluation e) {
            double total = 0;

            for (const auto& position : positions) {
                const auto g = qmc::european_greeks(
                    position.contract.option
                );

                double value = g.price;

                if (e.metric == qmc::Metric::PathwiseDelta ||
                    e.metric == qmc::Metric::LRDelta) {
                    value = g.delta;
                } else if (
                    e.metric == qmc::Metric::PathwiseVega) {
                    value = g.vega;
                } else if (e.metric != qmc::Metric::Price) {
                    auto up = position.contract.option;
                    auto down = up;

                    const double h =
                        e.metric == qmc::Metric::FDVega
                            ? e.vol_bump
                            : e.spot_bump;

                    if (e.metric == qmc::Metric::FDVega) {
                        up.vol += h;
                        down.vol -= h;
                    } else {
                        up.spot += h;
                        down.spot -= h;
                    }

                    const double upper =
                        qmc::european_greeks(up).price;

                    const double lower =
                        qmc::european_greeks(down).price;

                    value =
                        e.metric == qmc::Metric::FDGamma
                            ? (upper - 2 * g.price + lower) /
                                (h * h)
                            : (upper - lower) / (2 * h);
                }

                total += position.quantity * value;
            }

            return total;
        };

        auto report = [&](
            const char* name,
            qmc::Evaluation e,
            const char* backend,
            auto run
        ) {
            (void)run();

            std::vector<double> times;
            std::vector<double> kernels;
            qmc::BatchResult result;

            for (unsigned i = 0; i < repeats; ++i) {
                result = run();

                if (!result.ok) {
                    throw std::runtime_error(
                        std::string(
                            qmc::error_message(result.error)
                        )
                    );
                }

                times.push_back(result.total_ms);
                kernels.push_back(result.kernel_ms);
            }

            auto median = [](std::vector<double> values) {
                std::sort(values.begin(), values.end());

                return .5 * (
                    values[(values.size() - 1) / 2] +
                    values[values.size() / 2]
                );
            };

            const double ms = median(times);
            const double truth = oracle(e);

            const double z =
                result.portfolio.std_error > 0
                    ? (result.portfolio.value - truth) /
                        result.portfolio.std_error
                    : std::nan("");

            std::cout
                << name << ','
                << e.spot_bump << ','
                << e.vol_bump << ','
                << cfg.blocks << ','
                << backend << ','
                << result.portfolio.value << ','
                << result.portfolio.std_error << ','
                << truth << ','
                << z << ','
                << median(kernels) << ','
                << ms << ','
                << ms *
                    result.portfolio.std_error *
                    result.portfolio.std_error
                << '\n';
        };

#ifdef QMC_WITH_CUDA
        qmc::RiskWorkspace gpu;
#endif

        auto benchmark = [&](
            const char* name,
            qmc::Evaluation e
        ) {
            if (selected != "all" && selected != name) {
                return;
            }

            report(name, e, "cpu-serial-batch", [&] {
                return qmc::risk_batch_cpu(
                    positions,
                    cfg,
                    e,
                    1,
                    true
                );
            });

            report(name, e, "cpu-parallel-batch", [&] {
                return qmc::risk_batch_cpu(
                    positions,
                    cfg,
                    e,
                    workers,
                    true
                );
            });

#ifdef QMC_WITH_CUDA
            report(name, e, "gpu-reference", [&] {
                return gpu.batch(
                    positions,
                    cfg,
                    e,
                    true,
                    false
                );
            });

            report(name, e, "gpu-batch", [&] {
                return gpu.batch(
                    positions,
                    cfg,
                    e,
                    true
                );
            });

            report(name, e, "gpu-batch-marginals", [&] {
                auto result = gpu.batch(
                    positions,
                    cfg,
                    e,
                    false
                );

                result.portfolio = {
                    std::nan(""),
                    std::nan("")
                };

                return result;
            });

            report(name, e, "gpu-individual", [&] {
                const auto start =
                    qmc::detail::HostClock::now();

                qmc::BatchResult result;
                result.ok = true;

                for (const auto& position : positions) {
                    const auto one = gpu.estimate(
                        position.contract,
                        cfg,
                        e
                    );

                    if (!one.ok) {
                        throw std::runtime_error(
                            std::string(
                                qmc::error_message(one.error)
                            )
                        );
                    }

                    result.kernel_ms += one.kernel_ms;
                }

                result.total_ms =
                    std::chrono::duration<double, std::milli>(
                        qmc::detail::HostClock::now() - start
                    ).count();

                // Marginal SEs do not determine portfolio covariance.
                result.portfolio = {
                    std::nan(""),
                    std::nan("")
                };

                return result;
            });
#endif
        };

        benchmark("price", {});

        benchmark(
            "pathwise-delta",
            {qmc::Metric::PathwiseDelta}
        );

        benchmark(
            "pathwise-vega",
            {qmc::Metric::PathwiseVega}
        );

        benchmark(
            "lr-delta",
            {qmc::Metric::LRDelta}
        );

        for (double h : {.25, .5, 1.}) {
            benchmark(
                "fd-delta",
                {qmc::Metric::FDDelta, h}
            );

            benchmark(
                "fd-gamma",
                {qmc::Metric::FDGamma, h}
            );
        }

        for (double h : {.0005, .001, .002}) {
            benchmark(
                "fd-vega",
                {qmc::Metric::FDVega, .1, h}
            );
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
