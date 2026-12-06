#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* expression,
                const char* file, int line) {
    if (status != cudaSuccess) {
        std::cerr << file << ':' << line << ": " << expression
                  << " failed: " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(expression) \
    check_cuda((expression), #expression, __FILE__, __LINE__)

__global__ void add_vectors(const float* a, const float* b,
                            float* output, std::size_t count) {
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = first; i < count; i += stride) {
        output[i] = a[i] + b[i];
    }
}

} // namespace

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cerr << "No CUDA devices are visible to this process.\n";
        return EXIT_FAILURE;
    }

    for (int device = 0; device < device_count; ++device) {
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        std::cout << "Device " << device << ": " << properties.name
                  << " | compute capability " << properties.major << '.'
                  << properties.minor
                  << " | SMs " << properties.multiProcessorCount
                  << " | device memory "
                  << properties.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)
                  << " GiB\n";
    }

    CUDA_CHECK(cudaSetDevice(0));

    // An uneven count exercises the final, partially populated stride.
    constexpr std::size_t count = 1'000'123;
    constexpr std::size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), output(count);

    for (std::size_t i = 0; i < count; ++i) {
        a[i] = static_cast<float>(i % 97) * 0.25f;
        b[i] = static_cast<float>(i % 13) * 0.5f;
    }

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_output), bytes));

    CUDA_CHECK(cudaMemcpy(device_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, b.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // A simple teaching configuration, not a tuned performance choice.
    constexpr unsigned blocks = 128;
    constexpr unsigned threads = 256;
    CUDA_CHECK(cudaEventRecord(start));
    add_vectors<<<blocks, threads>>>(device_a, device_b, device_output, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernel_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost));

    bool valid = true;
    for (std::size_t i = 0; i < count; ++i) {
        const float expected = a[i] + b[i];
        if (!std::isfinite(output[i]) || std::abs(output[i] - expected) > 1e-6f) {
            std::cerr << "Mismatch at element " << i << ": got " << output[i]
                      << ", expected " << expected << '\n';
            valid = false;
            break;
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_a));

    std::cout << "Kernel event interval: " << kernel_ms << " ms\n"
              << (valid ? "PASS" : "FAIL") << ": checked " << count
              << " output elements\n";
    return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
