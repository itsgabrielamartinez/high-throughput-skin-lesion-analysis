
#include <algorithm>

extern "C" void gaussian_blur_cpu(const float* input, float* output, int width, int height) { 
    const int weights[5] = {1, 4, 6, 4, 1};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;

            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    int row = std::clamp(y + dy, 0, height - 1); //clamp mantiene las coordenadas dentro de la foto cuando el filtro llega al borde.
                    int col = std::clamp(x + dx, 0, width - 1);
                    int weight = weights[dy + 2] * weights[dx + 2];
                    sum += input[row * width + col] * weight;
                }
            }

            output[y * width + x] = sum / 256.0f;
        }
    }
}

extern "C" void gaussian_blur_batch_omp(
    const float* input, float* output,
    int width, int height, int num_images, int num_threads
) {
    int pixels_per_image = width * height;

    #pragma omp parallel for num_threads(num_threads) //linea de OpenMP. reparte las fotos entre threads
    for (int i = 0; i < num_images; ++i) {
        int offset = i * pixels_per_image;
        gaussian_blur_cpu(input + offset, output + offset, width, height);
    }
}
