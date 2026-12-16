#include <cstdlib>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

__global__ void gaussian_blur_gpu(
    const float* input, float* output,
    int width, int height, int num_images
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x; //le da a cada thread un índice único en todo el lote
    int pixels_per_image = width * height;

    if (index >= num_images * pixels_per_image) {
        return;
    }

    int image_offset = (index / pixels_per_image) * pixels_per_image;
    int pixel = index % pixels_per_image;
    int y = pixel / width;
    int x = pixel % width;

    const int weights[5] = {1, 4, 6, 4, 1};
    float sum = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int row = max(0, min(y + dy, height - 1));
            int col = max(0, min(x + dx, width - 1));
            int weight = weights[dy + 2] * weights[dx + 2];
            sum += input[image_offset + row * width + col] * weight;
        }
    }

    output[index] = sum / 256.0f;
}

extern "C" int gaussian_blur_batch_cuda(
    const float* input, float* output,
    int width, int height, int num_images
) {
    int total_pixels = width * height * num_images;
    size_t bytes = total_pixels * sizeof(float);

    float* gpu_input = nullptr;
    float* gpu_output = nullptr;

    cudaError_t status = cudaMalloc(&gpu_input, bytes); //cudaMalloc reserva memoria en la GPU
    if (status == cudaSuccess) {
        status = cudaMalloc(&gpu_output, bytes);
    }

    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    
    auto start = Clock::now();
    if (status == cudaSuccess) {
        status = cudaMemcpy(gpu_input, input, bytes, cudaMemcpyHostToDevice);
    }
    auto after_upload = Clock::now();
    
    if (status == cudaSuccess) {
        const char* block_size = std::getenv("CUDA_BLOCK_SIZE");
        int threads = block_size ? std::atoi(block_size) : 256;
        int blocks = (total_pixels + threads - 1) / threads;
    
        gaussian_blur_gpu<<<blocks, threads>>>(
            gpu_input, gpu_output, width, height, num_images
        );
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            status = cudaDeviceSynchronize();
        }
    }
    auto after_kernel = Clock::now();
    
    if (status == cudaSuccess) {
        status = cudaMemcpy(output, gpu_output, bytes, cudaMemcpyDeviceToHost);
    }
    auto after_download = Clock::now();
    
    if (status == cudaSuccess && num_images == 32) {
        std::fprintf(stderr, "CPU a GPU: %.3f ms\n",
                     Milliseconds(after_upload - start).count());
        std::fprintf(stderr, "Kernel con sincronización: %.3f ms\n",
                     Milliseconds(after_kernel - after_upload).count());
        std::fprintf(stderr, "GPU a CPU: %.3f ms\n",
                     Milliseconds(after_download - after_kernel).count());
    }

    cudaFree(gpu_input);
    cudaFree(gpu_output);
    return static_cast<int>(status);
}
