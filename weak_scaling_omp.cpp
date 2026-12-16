#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

extern "C" void gaussian_blur_batch_omp(
    const float*, float*, int, int, int, int
);

int main() {
    int width, height;
    if (!(std::cin >> width >> height) || width <= 0 || height <= 0) {
        std::cerr << "Dimensiones inválidas.\n";
        return 1;
    }

    constexpr int count = 32;
    const auto pixels = static_cast<std::size_t>(width) * height;
    std::vector<float> photo(pixels);
    std::ifstream file("photo.raw", std::ios::binary);

    if (!file.read(reinterpret_cast<char*>(photo.data()),
                   pixels * sizeof(float))) {
        std::cerr << "No se pudo leer photo.raw.\n";
        return 1;
    }

    std::vector<float> input(count * pixels);
    std::vector<float> output(count * pixels);
    for (int i = 0; i < count; ++i) {
        std::copy(photo.begin(), photo.end(), input.begin() + i * pixels);
    }

    using Clock = std::chrono::steady_clock;
    double baseline = 0;

    std::cout << "threads,fotos,mediana_ms,eficiencia_weak_pct\n";

    
    for (int threads : {1, 2, 4}) {
        const int count = 8 * threads;
        gaussian_blur_batch_omp(
            input.data(), output.data(), width, height, count, threads
        );

        std::vector<double> times;
        for (int run = 0; run < 5; ++run) {
            auto start = Clock::now();
            gaussian_blur_batch_omp(
                input.data(), output.data(), width, height, count, threads
            );
            auto elapsed = Clock::now() - start;
            times.push_back(
                std::chrono::duration<double, std::milli>(elapsed).count()
            );
        }

        std::sort(times.begin(), times.end());
        double median = times[2];
        if (threads == 1) {
            baseline = median;
        }
        double efficiency = 100.0 * baseline / median;
        std::cout << threads << ',' << count << ',' << median << ','
          << efficiency << '\n';

        double speedup = baseline / median;
        std::cout << threads << ',' << median << ',' << speedup << ','
                  << 100.0 * speedup / threads << '\n';
    }
}
