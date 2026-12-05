#include "qmc/paths.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    try {
        qmc::Contract c;

        c.option = {
            100, 100, 0.05, 0.2, 1, qmc::OptionType::Call
        };

        c.steps = 64;

        qmc::MCConfig cfg;
        cfg.n_paths = 100'000;
        cfg.antithetic = true;

        qmc::GpuWorkspace workspace;

        std::cout << std::setprecision(10)
                  << "product,backend,price,se,kernel_ms,total_ms\n";

        auto show = [](
            const char* name,
            const char* backend,
            const qmc::PriceResult& r
        ) {
            if (!r.ok) {
                throw std::runtime_error(
                    std::string(qmc::error_message(r.error))
                );
            }

            std::cout
                << name << ','
                << backend << ','
                << r.value.price << ','
                << r.value.std_error << ','
                << r.value.kernel_ms << ','
                << r.value.total_ms << '\n';
        };

        auto run = [&](const char* name) {
            show(name, "cpu-serial", qmc::price_cpu(c, cfg, 1));
            show(name, "cpu-parallel", qmc::price_cpu(c, cfg, 0));

            // Constructor cost and one warm-up are excluded.
            (void)workspace.price(c, cfg);

            show(name, "gpu-warm", workspace.price(c, cfg));
        };

        c.product = qmc::Product::European;
        run("european");

        c.product = qmc::Product::GeometricAsian;
        run("geometric-asian");

        std::cout
            << "# geometric oracle="
            << qmc::geometric_asian_price(c.option, c.steps)
            << '\n';

        c.product = qmc::Product::ArithmeticAsian;
        run("arithmetic-asian");

        c.geometric_control = true;
        run("arithmetic-asian-control");

        c.geometric_control = false;
        c.product = qmc::Product::BarrierOut;
        c.direction = qmc::BarrierDirection::Down;
        c.barrier = 90;

        run("down-out-discrete");

        c.monitoring = qmc::Monitoring::Continuous;
        run("down-out-continuous");

        std::cout
            << "# down-out oracle="
            << qmc::down_out_call_price(c.option, c.barrier)
            << '\n';

        c.monitoring = qmc::Monitoring::Discrete;

        for (auto type : {
            qmc::OptionType::Call,
            qmc::OptionType::Put
        }) {
            c.option.type = type;

            c.product = qmc::Product::FixedLookback;

            run(
                type == qmc::OptionType::Call
                    ? "fixed-lookback-call"
                    : "fixed-lookback-put"
            );

            c.product = qmc::Product::FloatingLookback;

            run(
                type == qmc::OptionType::Call
                    ? "floating-lookback-call"
                    : "floating-lookback-put"
            );
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
