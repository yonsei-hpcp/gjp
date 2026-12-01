#pragma once

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Aborts the process on a CUDA runtime error.
#define CHECK_CUDA(stmt) do {                                      \
    cudaError_t _e = (stmt);                                      \
    if (_e != cudaSuccess) {                                      \
        fprintf(stderr,"CUDA error: %s at %s:%d\n",                 \
                cudaGetErrorString(_e), __FILE__, __LINE__);        \
        exit(-1);                                                   \
    }                                                             \
} while(0)

// Reports a cuBLAS error and continues.
#define CHECK_CUBLAS(stat) ::gjp::detail::report_cublas_error((stat), __FILE__, __LINE__)

namespace gjp::detail {

inline void report_cublas_error(cublasStatus_t stat, const char* file, int line) {
    if (stat != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS Error: %d %s %d\n", stat, file, line);
    }
}

}  // namespace gjp::detail

namespace gjp {

inline int div_up(int a, int b) { return (a + b - 1) / b; }

struct StreamTimer {
    cudaEvent_t start = nullptr, stop = nullptr;
    bool started = false;
    bool stopped = false;

    StreamTimer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    ~StreamTimer() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
    StreamTimer(const StreamTimer&) = delete;
    StreamTimer& operator=(const StreamTimer&) = delete;
    void start_timing(cudaStream_t stream) {
        cudaEventRecord(start, stream);
        started = true;
        stopped = false;
    }
    void stop_timing_async(cudaStream_t stream) {
        if (!started) return;
        cudaEventRecord(stop, stream);
        stopped = true;
    }
    float elapsed_time_after_sync() const {
        if (!started || !stopped) return 0.0f;
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
    float stop_timing(cudaStream_t stream) {
        if (!started) return 0.0f;
        stop_timing_async(stream);
        cudaEventSynchronize(stop);
        return elapsed_time_after_sync();
    }
};

struct HostTimer {
    using clock = std::chrono::high_resolution_clock;
    clock::time_point start_point;

    void start() {
        start_point = clock::now();
    }

    double ms_elapsed() const {
        auto end_point = clock::now();
        return std::chrono::duration<double, std::milli>(end_point - start_point).count();
    }
};

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            stream_ = other.stream_;
        }
        return *this;
    }

    void allocate(size_t count, cudaStream_t stream) {
        reset();
        stream_ = stream;
        if (count > 0) CHECK_CUDA(cudaMallocAsync((void**)&data_, sizeof(T) * count, stream));
    }

    void allocate_and_copy_to_device(const T* host, size_t count, cudaStream_t stream) {
        allocate(count, stream);
        if (count > 0) {
            CHECK_CUDA(cudaMemcpyAsync(data_, host, sizeof(T) * count, cudaMemcpyHostToDevice, stream));
        }
    }

    void reset() {
        if (data_ != nullptr) CHECK_CUDA(cudaFreeAsync(data_, stream_));
        data_ = nullptr;
    }

    T* data() const { return data_; }

private:
    T* data_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

inline void warmup_cublas(cublasHandle_t handle, cudaStream_t stream = 0) {
    const int m = 16, n = 16, k = 16;
    half* d_A = nullptr;
    half* d_B = nullptr;
    float* d_C = nullptr;

    CHECK_CUDA(cudaMallocAsync(&d_A, sizeof(half) * m * k, stream));
    CHECK_CUDA(cudaMallocAsync(&d_B, sizeof(half) * k * n, stream));
    CHECK_CUDA(cudaMallocAsync(&d_C, sizeof(float) * m * n, stream));
    CHECK_CUDA(cudaMemsetAsync(d_A, 0, sizeof(half) * m * k, stream));
    CHECK_CUDA(cudaMemsetAsync(d_B, 0, sizeof(half) * k * n, stream));

    float alpha = 1.0f;
    float beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        m, n, k,
        &alpha,
        d_A, CUDA_R_16F, m,
        d_B, CUDA_R_16F, k,
        &beta,
        d_C, CUDA_R_32F, m,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaFreeAsync(d_A, stream));
    CHECK_CUDA(cudaFreeAsync(d_B, stream));
    CHECK_CUDA(cudaFreeAsync(d_C, stream));
}

class CublasHandle {
public:
    explicit CublasHandle(cudaStream_t stream, bool warmup = true) {
        CHECK_CUBLAS(cublasCreate(&handle_));
        CHECK_CUBLAS(cublasSetMathMode(handle_, CUBLAS_TENSOR_OP_MATH));
        CHECK_CUBLAS(cublasSetStream(handle_, stream));
        if (warmup) {
            warmup_cublas(handle_, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
    }
    ~CublasHandle() {
        if (handle_ != nullptr) CHECK_CUBLAS(cublasDestroy(handle_));
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() const { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

}  // namespace gjp
