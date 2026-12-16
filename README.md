# High-Throughput Skin-Lesion Analysis

Run the project: https://www.kaggle.com/code/itsgabrielamartinez/hpcfinalreport
This project analyzes dermoscopic images from ISIC 2016. The Python pipeline performs color normalization, hair artifact reduction, lesion segmentation, feature extraction, and benign-versus-malignant classification. A separate benchmark compares sequential C++, OpenMP, and CUDA implementations of a 5 × 5 Gaussian blur.

## Environment

- Kaggle Notebooks with Python 3
- Python packages: OpenCV, NumPy, pandas, Matplotlib, and scikit-learn
- C++17 compiler with OpenMP support
- NVIDIA GPU and CUDA Toolkit for the CUDA experiments

The GPU experiments used one NVIDIA Tesla T4 and CUDA Toolkit 13.0 (`nvcc` 13.0.88). The Python pipeline and OpenMP scaling experiments can run on CPU.

## Dataset

Download the four archives or files listed under **Task 3B** in the [ISIC 2016 Challenge dataset page](https://challenge.isic-archive.com/data/#2016):

1. **Training Data** — 900 images and their reference segmentation masks.
2. **Training Ground Truth** — CSV with the training classification labels.
3. **Test Data** — 379 images and their reference segmentation masks.
4. **Test Ground Truth** — CSV with the test classification labels.

Extract the ZIP files and attach the data to the Kaggle notebook. Update the image directory and CSV paths for your Kaggle inputs. Images, masks, and classification labels are matched by ISIC image ID.

## Reproduce the experiments

Open `hpcfinalreport-3.ipynb` in Kaggle. The notebook cells that start with `%%writefile` create the C++ and CUDA source files.

### Filter correctness and performance

1. Enable an NVIDIA GPU in Kaggle. Run `!nvidia-smi` and `!nvcc --version` to check the environment.
2. Run the cells that write `blur_cpu.cpp`, `blur_cuda.cu`, `test_blur.cpp`, and `benchmark_blur.cpp`.
3. Build and run the correctness test:

   ```bash
   nvcc -std=c++17 -O2 -Xcompiler=-fopenmp \
       blur_cpu.cpp blur_cuda.cu test_blur.cpp -o test_blur_cuda
   ./test_blur_cuda
   ```

4. Build the benchmark:

   ```bash
   nvcc -std=c++17 -O2 -Xcompiler=-fopenmp \
       blur_cpu.cpp blur_cuda.cu benchmark_blur.cpp -o benchmark_blur
   ```

5. Run the notebook cell that loads `ISIC_0000000.jpg` as a grayscale image. It writes the pixels to `photo.raw`. The benchmark reads the image width and height from standard input. In the notebook, the `subprocess.run` cell passes those values automatically.
6. Use the following settings to reproduce the reported comparisons.

| Experiment | Settings |
|---|---|
| Runtime and speedup | Batches of 1, 8, and 32 images at 1022 × 767 and 511 × 383 pixels. Use 4 OpenMP threads and 256 CUDA threads per block. Report the median of five runs. |
| OpenMP strong scaling | 32 images at 1022 × 767 pixels with 1, 2, and 4 threads. |
| OpenMP weak scaling | 8, 16, and 32 images at 1022 × 767 pixels with 1, 2, and 4 threads, respectively. |
| CUDA block size | Test 128, 256, and 512 threads per block using `CUDA_BLOCK_SIZE`. |
| CUDA transfer timing | Use 32 images at 1022 × 767 pixels and 256 threads per block. Record the host-to-device copy, kernel launch and synchronization, and device-to-host copy. |

The benchmark batches contain copies of the same image. Before running the strong- and weak-scaling cells, regenerate `photo.raw` at the original 1022 × 767 resolution. The resolution comparison overwrites this file with the smaller image in its last iteration. The notebook includes CUDA timing instrumentation for the transfer breakdown, which should be reported separately from the main benchmark medians.

### Segmentation and classification

1. Run the Python imports and the cells that define color normalization, hair reduction, segmentation, and feature extraction.
2. Generate the training feature table from the 900 training images and fit the logistic regression model.
3. Run the classification and Dice evaluation cells on the 379 test images.

4. ### Run the filter benchmark from the repository

In a CUDA-enabled environment, generate `photo.raw` at 1022 × 767 pixels
using the notebook. Run the following command from the repository folder:

```bash
bash run_benchmark.sh
```

The script reads the image dimensions and CUDA block size from
`benchmark.env`, compiles the benchmark, and runs it. The notebook contains
the steps for the remaining experiments, including the resolution comparison
and OpenMP scaling.

## Main results

For a batch of 32 images at 1022 × 767 pixels, OpenMP achieved a **1.97×** speedup and CUDA achieved a **23.64×** speedup for Gaussian filtering. On the 379 ISIC test images, the Python pipeline achieved a **mean Dice score of 0.613** and a **balanced accuracy of 0.587**.
