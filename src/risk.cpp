#include "qmc/detail/host_clock.hpp"
#include "qmc/risk.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/detail/risk_sample.hpp"
#include "qmc/detail/cpu_normal.hpp"
#include "qmc/detail/moments.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace qmc {
namespace {

AnalyticGreeks distribution_greeks(
    const OptionSpec& o,
    double mean_time,
    double variance_time
) {
    Error error{};

    if (!validate(o, MCConfig{}, error)) {
        throw std::invalid_argument("invalid Greek oracle input");
    }

    const double root = o.vol * sqrt(variance_time);

    if (!(root > 0) || !std::isfinite(root)) {
        throw std::invalid_argument("degenerate Greek oracle input");
    }

    const double m =
        log(o.spot) +
        (o.rate - .5 * o.vol * o.vol) * mean_time;

    const double forward = exp(m + .5 * root * root);
    const double disc = exp(-o.rate * o.maturity);
    const double d2 = (m - log(o.strike)) / root;
    const double d1 = d2 + root;

    const double phi =
        exp(-.5 * d1 * d1) / sqrt(2 * std::numbers::pi);

    const double sign =
        o.type == OptionType::Call ? 1.0 : -1.0;

    return {
        disc * sign * (
            forward * norm_cdf(sign * d1) -
            o.strike * norm_cdf(sign * d2)
        ),
        disc * sign * forward / o.spot * norm_cdf(sign * d1),
        disc * forward * phi / (o.spot * o.spot * root),
        disc * forward * (
            sign * o.vol * (variance_time - mean_time) *
                norm_cdf(sign * d1) +
            phi * sqrt(variance_time)
        )
    };
}

} // namespace

AnalyticGreeks european_greeks(const OptionSpec& o) {
    return distribution_greeks(o, o.maturity, o.maturity);
}

AnalyticGreeks geometric_asian_greeks(
    const OptionSpec& o,
    unsigned steps
) {
    if (steps == 0 || steps > 65536) {
        throw std::invalid_argument("invalid fixing count");
    }

    const double n = steps;

    return distribution_greeks(
        o,
        o.maturity * (n + 1) / (2 * n),
        o.maturity * (n + 1) * (2 * n + 1) / (6 * n * n)
    );
}

namespace detail {

bool validate_batch(
    std::span<const Position> positions,
    const MCConfig& cfg,
    const Evaluation& e,
    bool aggregate,
    Error& error
) {
    if (positions.empty() || positions.size() > 256) {
        error = Error::InvalidPortfolio;
        return false;
    }

    for (const auto& position : positions) {
        const auto& c = position.contract;
        const auto& o = c.option;

        if (!validate_contract(c, cfg, error)) {
            return false;
        }

        if (e.metric < Metric::Price || e.metric > Metric::LRDelta) {
            error = Error::InvalidRiskRequest;
            return false;
        }

        if (cfg.threads_per_block > 256) {
            error = Error::InvalidBlockSize;
            return false;
        }

        if (!std::isfinite(position.quantity)) {
            error = Error::InvalidPortfolio;
            return false;
        }

        const bool pathwise =
            e.metric == Metric::PathwiseDelta ||
            e.metric == Metric::PathwiseVega;

        if ((pathwise &&
             c.product != Product::European &&
             c.product != Product::ArithmeticAsian &&
             c.product != Product::GeometricAsian) ||
            (e.metric == Metric::LRDelta &&
             c.product != Product::European)) {
            error = Error::InvalidRiskRequest;
            return false;
        }

        const bool spot_fd =
            e.metric == Metric::FDDelta ||
            e.metric == Metric::FDGamma;

        const bool vol_fd = e.metric == Metric::FDVega;

        if (spot_fd || vol_fd) {
            const double h =
                spot_fd ? e.spot_bump : e.vol_bump;

            const double x =
                spot_fd ? o.spot : o.vol;

            if (!std::isfinite(h) ||
                h <= 0 ||
                !(x - h > 0) ||
                x + h == x ||
                x - h == x ||
                !std::isfinite(x + h) ||
                (e.metric == Metric::FDGamma &&
                 (!(h * h > 0) || !std::isfinite(h * h)))) {
                error = Error::InvalidRiskRequest;
                return false;
            }
        }

        if (aggregate) {
            const auto& first =
                positions.front().contract.option;

            if (c.product != Product::European ||
                o.spot != first.spot ||
                o.rate != first.rate ||
                o.vol != first.vol ||
                o.maturity != first.maturity) {
                error = Error::InvalidPortfolio;
                return false;
            }
        }
    }

    return true;
}

PreparedRisk prepare_risk(
    const Contract& c,
    const Evaluation& e
) {
    PreparedRisk p;
    p.evaluation = e;

    if (!c.geometric_control) {
        return p;
    }

    p.control[0] =
        geometric_asian_price(c.option, c.steps);

    auto up = c.option;
    auto down = c.option;

    if (e.metric == Metric::FDVega) {
        up.vol += e.vol_bump;
        down.vol -= e.vol_bump;
    } else if (e.metric == Metric::FDDelta ||
               e.metric == Metric::FDGamma) {
        up.spot += e.spot_bump;
        down.spot -= e.spot_bump;
    }

    p.control[1] = geometric_asian_price(up, c.steps);
    p.control[2] = geometric_asian_price(down, c.steps);

    if (e.metric == Metric::PathwiseDelta ||
        e.metric == Metric::PathwiseVega) {
        const auto g =
            geometric_asian_greeks(c.option, c.steps);

        p.control_derivative =
            e.metric == Metric::PathwiseDelta
                ? g.delta
                : g.vega;
    }

    return p;
}

RiskResult first_result(BatchResult b) {
    if (!b.ok) {
        return {false, {}, 0, 0, 0, b.error};
    }

    return {
        true,
        b.contracts.front(),
        b.n_observations,
        b.kernel_ms,
        b.total_ms,
        {}
    };
}

} // namespace detail

BatchResult risk_batch_cpu(
    std::span<const Position> positions,
    const MCConfig& cfg,
    const Evaluation& e,
    unsigned workers,
    bool aggregate
) {
    Error error{};

    if (!detail::validate_batch(
            positions, cfg, e, aggregate, error)) {
        BatchResult r;
        r.error = error;
        return r;
    }

    if (workers > 1024) {
        BatchResult r;
        r.error = Error::InvalidWorkerCount;
        return r;
    }

    const auto start = qmc::detail::HostClock::now();

    const auto n =
        cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

    const std::size_t items =
        positions.size() + (aggregate ? 1 : 0);

    constexpr std::size_t chunk_size = 2048;
    const auto chunks = 1 + (n - 1) / chunk_size;

    std::vector<detail::PreparedRisk> prepared;

    for (const auto& p : positions) {
        prepared.push_back(detail::prepare_risk(p.contract, e));
    }

    std::vector<detail::Moments> partials(chunks * items);
    std::atomic<std::size_t> next{0};

    if (workers == 0) {
        workers = std::min(
            1024u,
            std::max(1u, std::thread::hardware_concurrency())
        );
    }

    workers = static_cast<unsigned>(
        std::min<std::size_t>(workers, chunks)
    );

    auto work = [&] {
        std::array<detail::Moments, 257> local{};

        while (true) {
            const auto chunk =
                next.fetch_add(1, std::memory_order_relaxed);

            if (chunk >= chunks) {
                break;
            }

            std::fill(
                local.begin(),
                local.end(),
                detail::Moments{}
            );

            const auto begin = chunk * chunk_size;
            const auto end =
                begin + std::min(chunk_size, n - begin);

            for (std::size_t i = begin; i < end; ++i) {
                const detail::CpuNormal initial{cfg.seed, i};
                double portfolio = 0;

                for (std::size_t j = 0;
                     j < positions.size();
                     ++j) {
                    auto normal = initial;

                    const double x = detail::risk_sample(
                        positions[j].contract,
                        cfg.antithetic,
                        prepared[j],
                        normal
                    );

                    local[j].add(x);
                    portfolio += positions[j].quantity * x;
                }

                if (aggregate) {
                    local[items - 1].add(portfolio);
                }
            }

            std::copy_n(
                local.begin(),
                items,
                partials.begin() + chunk * items
            );
        }
    };

    if (workers == 1) {
        work();
    } else {
        std::vector<std::jthread> threads;
        threads.reserve(workers);

        for (unsigned i = 0; i < workers; ++i) {
            threads.emplace_back(work);
        }
    }

    BatchResult result;
    result.contracts.resize(positions.size());
    result.has_portfolio = aggregate;

    for (std::size_t j = 0; j < items; ++j) {
        detail::Moments m;

        for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            m.merge(partials[chunk * items + j]);
        }

        const Estimate x{m.mean, m.standard_error()};

        if (!std::isfinite(x.value) ||
            !std::isfinite(x.std_error) ||
            !std::isfinite(m.m2)) {
            result.error = Error::NumericalFailure;
            return result;
        }

        if (j < positions.size()) {
            result.contracts[j] = x;
        } else {
            result.portfolio = x;
        }
    }

    result.ok = true;
    result.n_observations = n;

    result.total_ms =
        std::chrono::duration<double, std::milli>(
            qmc::detail::HostClock::now() - start
        ).count();

    return result;
}

RiskResult risk_cpu(
    const Contract& c,
    const MCConfig& cfg,
    const Evaluation& e,
    unsigned workers
) {
    const Position p{c, 1};

    return detail::first_result(risk_batch_cpu(
        std::span<const Position>(&p, 1),
        cfg,
        e,
        workers
    ));
}

} // namespace qmc
