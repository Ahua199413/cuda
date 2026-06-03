#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

/**
 * @file cuda_utils.cuh
 * @brief Production-Grade CUDA Utility Library
 * 
 * This header provides industry-standard error checking macros, high-precision
 * RAII-based GPU timing utilities, and hardware query functions.
 */

// ANSI escape codes for professional, colorized console logs
#define CUDA_COLOR_RESET   "\033[0m"
#define CUDA_COLOR_RED     "\033[1;31m"
#define CUDA_COLOR_GREEN   "\033[1;32m"
#define CUDA_COLOR_BLUE    "\033[1;34m"
#define CUDA_COLOR_YELLOW  "\033[1;33m"

/**
 * @brief Internal helper function for error handling.
 * Decoupled from macro to minimize code bloat.
 */
inline void __cuda_check(cudaError_t err, const char* file, const int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, 
                CUDA_COLOR_RED "[CUDA ERROR] " CUDA_COLOR_RESET 
                "%s (at %s:%d)\n", 
                cudaGetErrorString(err), file, line);
        
        // Standard practice in production critical services: 
        // Ensure device is reset before hard exiting to prevent resource locks.
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
}

/**
 * @brief Checks synchronous CUDA API calls (e.g., cudaMalloc, cudaMemcpy).
 */
#define CUDA_CHECK(val) __cuda_check((val), __FILE__, __LINE__)

/**
 * @brief Checks asynchronous CUDA errors (e.g., Kernel Launch errors).
 * Place this immediately after a kernel launch to catch startup errors.
 */
#define CUDA_CHECK_LAST_ERROR() __cuda_check(cudaGetLastError(), __FILE__, __LINE__)

/**
 * @brief Synchronizes the device and checks for any asynchronous execution errors.
 * Note: This is blocking and should be used strategically (e.g., in debug mode).
 */
#define CUDA_CHECK_SYNC() \
do { \
    CUDA_CHECK(cudaDeviceSynchronize()); \
} while (0)

/**
 * @brief RAII-based High-Precision GPU Timer.
 * 
 * Uses CUDA Events to measure kernel execution times accurately without 
 * CPU-GPU synchronization overhead during timing.
 */
struct GpuTimer {
    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    cudaStream_t stream;
    bool is_active;

    GpuTimer(cudaStream_t s = 0) : stream(s), is_active(false) {
        CUDA_CHECK(cudaEventCreate(&start_event));
        CUDA_CHECK(cudaEventCreate(&stop_event));
    }

    ~GpuTimer() {
        CUDA_CHECK(cudaEventDestroy(start_event));
        CUDA_CHECK(cudaEventDestroy(stop_event));
    }

    // Starts recording time
    void start() {
        CUDA_CHECK(cudaEventRecord(start_event, stream));
        is_active = true;
    }

    // Stops recording time
    void stop() {
        if (is_active) {
            CUDA_CHECK(cudaEventRecord(stop_event, stream));
            is_active = false;
        }
    }

    // Synchronizes the event and returns elapsed time in milliseconds
    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_event));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_event, stop_event));
        return ms;
    }
};

/**
 * @brief Beautifully prints active GPU hardware properties.
 */
inline void print_device_info(int device_id = 0) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        fprintf(stderr, CUDA_COLOR_YELLOW "[CUDA WARNING] Failed to query device %d\n" CUDA_COLOR_RESET, device_id);
        return;
    }

    printf(CUDA_COLOR_BLUE "=================== GPU DEVICE INFO ===================" CUDA_COLOR_RESET "\n");
    printf("  Device ID          : %d\n", device_id);
    printf("  Device Name        : %s\n", prop.name);
    printf("  Compute Capability : %d.%d\n", prop.major, prop.minor);
    printf("  Multiprocessors(SM): %d\n", prop.multiProcessorCount);
    printf("  Warp Size          : %d threads\n", prop.warpSize);
    printf("  Global Memory      : %.2f GB\n", (float)prop.totalGlobalMem / (1024.f * 1024.f * 1024.f));
    printf("  Shared Memory/SM   : %.2f KB\n", (float)prop.sharedMemPerMultiprocessor / 1024.f);
    printf("  Max Threads/Block  : %d\n", prop.maxThreadsPerBlock);
    printf(CUDA_COLOR_BLUE "=======================================================" CUDA_COLOR_RESET "\n");
}