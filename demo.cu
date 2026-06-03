#include "cuda_utils.cuh"
#include <iostream>

// A simple dummy kernel to demonstrate GPU Timing
__global__ void dummy_kernel(float* d_out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = 0.0f;
        // Intentionally do some heavy calculation to make timing noticeable
        for (int i = 0; i < 1000; ++i) {
            val += sinf((float)idx) * cosf((float)i);
        }
        d_out[idx] = val;
    }
}

int main() {
    // 1. Query and display GPU specifications beautifully
    print_device_info(0);

    const int N = 1024 * 1024;
    const size_t bytes = N * sizeof(float);
    float* d_out = nullptr;

    // 2. Demonstrate standard API error checking
    std::cout << "\nAllocating GPU memory..." << std::endl;
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    // 3. Set up blocks & threads
    int threads_per_block = 256;
    int blocks = (N + threads_per_block - 1) / threads_per_block;

    // 4. Create the high-precision GPU Timer (RAII based)
    GpuTimer timer;
    
    std::cout << "Launching dummy_kernel with " << blocks << " blocks and " 
              << threads_per_block << " threads per block..." << std::endl;

    // Start timing
    timer.start();

    // Launch the kernel
    dummy_kernel<<<blocks, threads_per_block>>>(d_out, N);

    // 5. Check for kernel launch errors immediately
    CUDA_CHECK_LAST_ERROR();

    // Stop timing
    timer.stop();

    // 6. Retrieve elapsed time (this automatically synchronizes the stop event)
    float duration = timer.elapsed_ms();
    std::cout << CUDA_COLOR_GREEN "[TIMING RESULT]" CUDA_COLOR_RESET " Kernel execution time: " 
              << duration << " ms" << std::endl;

    // 7. Demonstrate sync error check (strategic debug check)
    std::cout << "Synchronizing device..." << std::endl;
    CUDA_CHECK_SYNC();

    // 8. Clean up memory
    std::cout << "Cleaning up memory..." << std::endl;
    CUDA_CHECK(cudaFree(d_out));

    std::cout << CUDA_COLOR_GREEN "Demo completed successfully!" CUDA_COLOR_RESET << std::endl;
    return 0;
}
