#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

extern "C" void gaussian_blur_cpu(
    const float*, float*, int, int
);
extern "C" void gaussian_blur_batch_omp(
    const float*, float*, int, int, int, int
);
extern "C" int gaussian_blur_batch_cuda(
    const float*, float*, int, int, int
);

int main() {
    int width, height;
    if (!(std::cin >> width >> height) || width <= 0 || height <= 0) {
        std::cerr << "Escribe un ancho y alto válidos.\n";
        return 1;
    }

    const int pixels = width * height;
    std::vector<float> photo(pixels);

    std::ifstream file("photo.raw", std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(photo.data()),
                   pixels * sizeof(float))) {
        std::cerr << "No se pudo leer photo.raw.\n";
        return 1;
    }

    // Una llamada inicial para inicializar CUDA antes de medir.
    std::vector<float> warmup(pixels);
    int status = gaussian_blur_batch_cuda(
        photo.data(), warmup.data(), width, height, 1
    );
    if (status != 0) {
        std::cerr << "Error de CUDA: " << status << '\n';
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    std::cout << "fotos,secuencial_ms,openmp_ms,cuda_ms\n";

    for (int count : {1, 8, 32}) {
        std::vector<float> input(count * pixels);
        std::vector<float> output(count * pixels);

        for (int i = 0; i < count; ++i) {
            std::copy(photo.begin(), photo.end(), input.begin() + i * pixels);
        }

        auto start = Clock::now();
        for (int i = 0; i < count; ++i) {
            gaussian_blur_cpu(input.data() + i * pixels,
                              output.data() + i * pixels, width, height);
        }
        auto after_cpu = Clock::now();

        gaussian_blur_batch_omp(
            input.data(), output.data(), width, height, count, 4
        );
        auto after_omp = Clock::now();

        status = gaussian_blur_batch_cuda(
            input.data(), output.data(), width, height, count
        );
        auto after_cuda = Clock::now();

        if (status != 0) {
            std::cerr << "Error de CUDA: " << status << '\n';
            return 1;
        }

        using Milliseconds = std::chrono::duration<double, std::milli>;
        std::cout << count << ','
                  << Milliseconds(after_cpu - start).count() << ','
                  << Milliseconds(after_omp - after_cpu).count() << ','
                  << Milliseconds(after_cuda - after_omp).count() << '\n';
    }
}
