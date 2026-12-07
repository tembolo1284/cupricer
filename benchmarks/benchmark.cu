#include "qmc/detail/host_clock.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/pricer.hpp"
#include "qmc/detail/moments.hpp"
#include "qmc/cuda_check.hpp"

#include <cub/device/device_reduce.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = qmc::detail::HostClock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());

    const auto mid = values.size() / 2;

    if (values.size() % 2 == 0) {
        return 0.5 * (values[mid - 1] + values[mid]);
    }

    return values[mid];
}

qmc::MCResult cpu(const qmc::OptionSpec& opt, const qmc::MCConfig& cfg) {
    const auto start = Clock::now();

    std::mt19937_64 rng(cfg.seed);
    std::normal_distribution<double> normal;

    const double drift =
        (opt.rate - 0.5 * opt.vol * opt.vol) * opt.maturity;

    const double diffusion = opt.vol * std::sqrt(opt.maturity);
    const double discount = std::exp(-opt.rate * opt.maturity);
    const double sign = opt.type == qmc::OptionType::Call ? 1.0 : -1.0;

    const auto payoff = [&](double z) {
        const double terminal =
            opt.spot * std::exp(drift + diffusion * z);

        return discount * std::max(
            sign * (terminal - opt.strike),
            0.0
        );
    };

    qmc::detail::Moments moments;

    const std::size_t observations =
        cfg.antithetic ? cfg.n_paths / 2 : cfg.n_paths;

    for (std::size_t i = 0; i < observations; ++i) {
        const double z = normal(rng);

        moments.add(
            cfg.antithetic
                ? 0.5 * (payoff(z) + payoff(-z))
                : payoff(z)
        );
    }

    return {
        moments.mean,
        moments.standard_error(),
        cfg.n_paths,
        0.0,
        observations,
        elapsed(start),
        0
    };
}

// Both custom algorithms reduce the same materialized input array.
// A second launch reduces block partials to one device scalar.
template<class T, bool Warp>
__global__ void sum_kernel(const T* input, std::size_t n, T* output) {
    const unsigned tid = threadIdx.x;
    T x = 0;

    for (
        std::size_t i =
            static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
        i < n;
        i += static_cast<std::size_t>(gridDim.x) * blockDim.x
    ) {
        x += input[i];
    }

    __shared__ T shared[256];

    if constexpr (Warp) {
        for (unsigned d = 16; d != 0; d >>= 1) {
            x += __shfl_down_sync(0xffffffffu, x, d);
        }

        if ((tid & 31u) == 0) {
            shared[tid >> 5] = x;
        }

        __syncthreads();

        if (tid < 32) {
            x = tid < blockDim.x / 32 ? shared[tid] : T(0);

            for (unsigned d = 16; d != 0; d >>= 1) {
                x += __shfl_down_sync(0xffffffffu, x, d);
            }

            if (tid == 0) {
                output[blockIdx.x] = x;
            }
        }
    } else {
        shared[tid] = x;
        __syncthreads();

        for (unsigned d = blockDim.x / 2; d != 0; d >>= 1) {
            if (tid < d) {
                shared[tid] += shared[tid + d];
            }

            __syncthreads();
        }

        if (tid == 0) {
            output[blockIdx.x] = shared[0];
        }
    }
}

template<class T>
void reductions(
    int n,
    int repetitions,
    int sm_count,
    const char* precision
) {
    // Binary fractions give an exact reference at these problem sizes.
    std::vector<T> input(static_cast<std::size_t>(n));
    double expected = 0;

    for (int i = 0; i < n; ++i) {
        input[i] = static_cast<T>((i % 17 - 8) * 0.125);
        expected += static_cast<double>(input[i]);
    }

    const unsigned blocks = static_cast<unsigned>(
        std::min((n + 255) / 256, sm_count * 4)
    );

    T* data{};
    T* partials{};
    T* answer{};

    CUDA_CHECK(cudaMalloc(&data, input.size() * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&partials, blocks * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&answer, sizeof(T)));

    CUDA_CHECK(cudaMemcpy(
        data,
        input.data(),
        input.size() * sizeof(T),
        cudaMemcpyHostToDevice
    ));

    void* scratch{};
    std::size_t bytes{};

    CUDA_CHECK(cub::DeviceReduce::Sum(
        scratch, bytes, data, answer, n
    ));

    CUDA_CHECK(cudaMalloc(&scratch, bytes));

    auto run = [&](int method) {
        T result{};

        if (method == 0) {
            sum_kernel<T, false><<<blocks, 256>>>(
                data, n, partials
            );
            CUDA_CHECK(cudaGetLastError());

            sum_kernel<T, false><<<1, 256>>>(
                partials, blocks, answer
            );
            CUDA_CHECK(cudaGetLastError());
        } else if (method == 1) {
            sum_kernel<T, true><<<blocks, 256>>>(
                data, n, partials
            );
            CUDA_CHECK(cudaGetLastError());

            sum_kernel<T, true><<<1, 256>>>(
                partials, blocks, answer
            );
            CUDA_CHECK(cudaGetLastError());
        } else if (method == 2) {
            CUDA_CHECK(cub::DeviceReduce::Sum(
                scratch, bytes, data, answer, n
            ));
        } else {
            auto first = thrust::device_pointer_cast(data);

            result = thrust::reduce(
                thrust::device,
                first,
                first + n,
                T(0)
            );
        }

        if (method != 3) {
            CUDA_CHECK(cudaMemcpy(
                &result,
                answer,
                sizeof(T),
                cudaMemcpyDeviceToHost
            ));
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        if (static_cast<double>(result) != expected) {
            throw std::runtime_error(
                "reduction result differs from exact reference"
            );
        }
    };

    const char* names[] = {"shared", "warp", "cub", "thrust"};

    for (int method = 0; method < 4; ++method) {
        run(method);

        std::vector<double> times;

        for (int r = 0; r < repetitions; ++r) {
            const auto start = Clock::now();
            run(method);
            times.push_back(elapsed(start));
        }

        const double ms = median(times);

        std::cout << "reduce," << precision << ','
                  << names[method] << ',' << n << ','
                  << ms << ','
                  << (n * sizeof(T) / (ms * 1e6)) << '\n';
    }

    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaFree(answer));
    CUDA_CHECK(cudaFree(partials));
    CUDA_CHECK(cudaFree(data));
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cerr << "host_clock=" << qmc::detail::HostClock::source() << '\n';

        const int paths =
            argc > 1 ? std::stoi(argv[1]) : 1'000'000;

        const int repetitions =
            argc > 2 ? std::stoi(argv[2]) : 5;

        if (argc > 3 ||
            paths < 4 ||
            paths > 16'000'000 ||
            paths % 2 != 0 ||
            repetitions < 1 ||
            repetitions > 100) {
            throw std::runtime_error(
                "usage: mc_benchmark "
                "[even paths: 4..16000000] "
                "[repetitions: 1..100]"
            );
        }

        int device{};
        int runtime{};
        int driver{};

        CUDA_CHECK(cudaGetDevice(&device));

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        CUDA_CHECK(cudaDriverGetVersion(&driver));

        std::cout << "# GPU=" << prop.name
                  << " runtime=" << runtime
                  << " driver=" << driver << '\n';

        std::cout << std::setprecision(10);

        const qmc::OptionSpec opt{
            100, 100, 0.05, 0.2, 1, qmc::OptionType::Call
        };

        std::cout
            << "backend,precision,reduction,antithetic,"
               "threads,blocks,paths,observations,"
               "price,se,z,kernel_ms,total_ms,"
               "Mpaths_per_s,total_ms_times_se_squared\n";

        auto report = [&](
            const char* backend,
            qmc::MCConfig cfg,
            auto price
        ) {
            // Warm-up is excluded. Each measured call includes setup.
            (void)price();

            std::vector<double> kernel;
            std::vector<double> total;
            qmc::MCResult result{};

            for (int r = 0; r < repetitions; ++r) {
                result = price();
                kernel.push_back(result.kernel_ms);
                total.push_back(result.total_ms);
            }

            const double ms = median(total);
            const bool is_cpu = backend[0] == 'c';

            const char* precision =
                cfg.precision == qmc::Precision::Float
                    ? "float"
                    : "double";

            const char* reduction =
                is_cpu
                    ? "none"
                    : (cfg.reduction == qmc::Reduction::Warp
                        ? "warp"
                        : "shared");

            std::cout
                << backend << ','
                << precision << ','
                << reduction << ','
                << cfg.antithetic << ','
                << (is_cpu ? 0 : cfg.threads_per_block) << ','
                << result.blocks << ','
                << paths << ','
                << result.n_observations << ','
                << result.price << ','
                << result.std_error << ',';

            if (result.std_error > 0) {
                std::cout
                    << (result.price - qmc::black_scholes_price(opt))
                        / result.std_error;
            } else {
                std::cout << "nan";
            }

            std::cout
                << ',' << median(kernel)
                << ',' << ms
                << ',' << paths / (ms * 1e3)
                << ',' << ms * result.std_error * result.std_error
                << '\n';
        };

        for (bool antithetic : {false, true}) {
            qmc::MCConfig cfg;

            cfg.n_paths = static_cast<std::size_t>(paths);
            cfg.antithetic = antithetic;

            report("cpu", cfg, [&] {
                return cpu(opt, cfg);
            });

            for (auto precision : {
                qmc::Precision::Double,
                qmc::Precision::Float
            }) {
                for (auto reduction : {
                    qmc::Reduction::Shared,
                    qmc::Reduction::Warp
                }) {
                    for (unsigned threads : {128u, 256u, 512u}) {
                        cfg.precision = precision;
                        cfg.reduction = reduction;
                        cfg.threads_per_block = threads;

                        report("gpu", cfg, [&] {
                            const auto result =
                                qmc::price_european(opt, cfg);

                            if (!result.ok) {
                                throw std::runtime_error(
                                    std::string(
                                        qmc::error_message(result.error)
                                    )
                                );
                            }

                            return result.value;
                        });
                    }
                }
            }
        }

        std::cout
            << "section,precision,reduction,elements,"
               "host_completion_ms,effective_input_GB_per_s\n";

        reductions<float>(
            paths, repetitions, prop.multiProcessorCount, "float"
        );

        reductions<double>(
            paths, repetitions, prop.multiProcessorCount, "double"
        );
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
