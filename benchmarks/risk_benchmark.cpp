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
        auto arg = [&](int i, unsigned fallback) {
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
        cfg.n_paths = arg(1, 100'000);
        cfg.antithetic = true;

        const unsigned workers = arg(2, 4);
        const unsigned repeats = arg(3, 5);

        if (argc > 4 ||
            cfg.n_paths < 4 ||
            cfg.n_paths % 2 ||
            workers > 1024 ||
            repeats < 1 ||
            repeats > 100) {
            throw std::invalid_argument(
                "usage: risk_benchmark "
                "[even paths] [workers: 0=auto] [repeats]"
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
            << "metric,spot_bump,vol_bump,backend,portfolio,se,"
               "analytic_target,z,kernel_ms,total_ms,"
               "total_ms_times_se_squared\n";

        auto oracle = [&](qmc::Evaluation e) {
            double total = 0;

            for (const auto& p : positions) {
                const auto g =
                    qmc::european_greeks(p.contract.option);

                double x = g.price;

                if (e.metric == qmc::Metric::PathwiseDelta ||
                    e.metric == qmc::Metric::LRDelta) {
                    x = g.delta;
                } else if (
                    e.metric == qmc::Metric::PathwiseVega) {
                    x = g.vega;
                } else if (e.metric != qmc::Metric::Price) {
                    auto up = p.contract.option;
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

                    const double a =
                        qmc::european_greeks(up).price;

                    const double b =
                        qmc::european_greeks(down).price;

                    x = e.metric == qmc::Metric::FDGamma
                        ? (a - 2 * g.price + b) / (h * h)
                        : (a - b) / (2 * h);
                }

                total += p.quantity * x;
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
            qmc::BatchResult r;

            for (unsigned i = 0; i < repeats; ++i) {
                r = run();

                if (!r.ok) {
                    throw std::runtime_error(
                        std::string(qmc::error_message(r.error))
                    );
                }

                times.push_back(r.total_ms);
                kernels.push_back(r.kernel_ms);
            }

            auto median = [](std::vector<double> x) {
                std::sort(x.begin(), x.end());

                return .5 * (
                    x[(x.size() - 1) / 2] +
                    x[x.size() / 2]
                );
            };

            const double ms = median(times);
            const double truth = oracle(e);

            const double z =
                r.portfolio.std_error > 0
                    ? (r.portfolio.value - truth) /
                        r.portfolio.std_error
                    : std::nan("");

            std::cout
                << name << ','
                << e.spot_bump << ','
                << e.vol_bump << ','
                << backend << ','
                << r.portfolio.value << ','
                << r.portfolio.std_error << ','
                << truth << ','
                << z << ','
                << median(kernels) << ','
                << ms << ','
                << ms * r.portfolio.std_error *
                    r.portfolio.std_error
                << '\n';
        };

#ifdef QMC_WITH_CUDA
        qmc::RiskWorkspace gpu;
#endif

        auto benchmark = [&](
            const char* name,
            qmc::Evaluation e
        ) {
            report(name, e, "cpu-serial-batch", [&] {
                return qmc::risk_batch_cpu(
                    positions, cfg, e, 1, true
                );
            });

            report(name, e, "cpu-parallel-batch", [&] {
                return qmc::risk_batch_cpu(
                    positions, cfg, e, workers, true
                );
            });

#ifdef QMC_WITH_CUDA
            report(name, e, "gpu-batch", [&] {
                return gpu.batch(positions, cfg, e, true);
            });

            report(name, e, "gpu-batch-marginals", [&] {
                auto r = gpu.batch(positions, cfg, e, false);
                r.portfolio = {std::nan(""), std::nan("")};
                return r;
            });

            report(name, e, "gpu-individual", [&] {
                const auto start =
                    std::chrono::steady_clock::now();

                qmc::BatchResult r;
                r.ok = true;

                for (const auto& p : positions) {
                    const auto one =
                        gpu.estimate(p.contract, cfg, e);

                    if (!one.ok) {
                        throw std::runtime_error(
                            std::string(
                                qmc::error_message(one.error)
                            )
                        );
                    }

                    r.kernel_ms += one.kernel_ms;
                }

                r.total_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start
                    ).count();

                // Marginal SEs do not determine portfolio covariance.
                r.portfolio = {std::nan(""), std::nan("")};

                return r;
            });
#endif
        };

        benchmark("price", {});
        benchmark("pathwise-delta", {qmc::Metric::PathwiseDelta});
        benchmark("pathwise-vega", {qmc::Metric::PathwiseVega});
        benchmark("lr-delta", {qmc::Metric::LRDelta});

        for (double h : {.25, .5, 1.}) {
            benchmark("fd-delta", {qmc::Metric::FDDelta, h});
            benchmark("fd-gamma", {qmc::Metric::FDGamma, h});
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
