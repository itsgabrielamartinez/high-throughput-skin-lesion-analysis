#include <cmath>
#include <iostream>

extern "C" void gaussian_blur_cpu(const float* input, float* output, int width, int height);

extern "C" void gaussian_blur_batch_omp(const float* input, float* output, int width, int height, int num_images, int num_threads);

extern "C" int gaussian_blur_batch_cuda(const float* input, float* output, int width, int height, int num_images);

int main(){
  constexpr int width = 3;
  constexpr int height = 3;
  constexpr int pixels = width * height;
  constexpr int num_images = 2;

  const float input[num_images * pixels] = {
        10, 20, 30, 40, 150, 60, 70, 80, 90,
        90, 80, 70, 60,  20, 40, 30, 20, 10
  };

  float sequential[num_images * pixels];
  float parallel[num_images * pixels];

  for (int i = 0; i< num_images; ++i){gaussian_blur_cpu(input + i * pixels, sequential + i * pixels, width, height);}

  float gpu[num_images * pixels];

  int status = gaussian_blur_batch_cuda(input, gpu, width, height, num_images);

  if (status != 0) {
      std::cerr << "Error de CUDA: " << status << '\n';
      return 1;
  }

  gaussian_blur_batch_omp(input, parallel, width, height, num_images, 2);

  for (int i = 0; i < num_images * pixels; i++){
    if (std::abs(sequential[i] - parallel[i]) > 0.0001f){
      std::cout << "Los resultados difieren en el pixel " << i << '\n';
      return 1;
    }
    if (std::abs(sequential[i] - gpu[i]) > 0.0001f) {
      std::cerr << "CUDA difiere en el pixel " << i << '\n';
      return 1;
    }
  }
  std::cout << "Las dos imagenes coinciden.\n";
}

