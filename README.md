# CUDA C++ Course — Advanced Level

The final installment of the CUDA C++ course series, following the
[Beginner](https://github.com/praveen-dedigamage/cuda-cpp-course) and
[Intermediate](https://github.com/praveen-dedigamage/cuda-cpp-course-intermediate) courses.
This course covers production-grade techniques used in high-performance computing and deep learning frameworks.

## Run on Google Colab (Recommended)

| # | Notebook | Open in Colab |
|---|----------|:-------------:|
| 15 | Cooperative Groups | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/15_Cooperative_Groups.ipynb) |
| 16 | Dynamic Parallelism | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/16_Dynamic_Parallelism.ipynb) |
| 17 | CUDA Graphs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/17_CUDA_Graphs.ipynb) |
| 18 | Tensor Cores | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/18_Tensor_Cores.ipynb) |
| 19 | Multi-GPU Programming | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/19_Multi_GPU_Programming.ipynb) |
| 20 | Memory Pools and Async Malloc | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/20_Memory_Pools.ipynb) |
| 21 | Profiling-Driven Optimization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praveen-dedigamage/cuda-cpp-course-advanced/blob/main/21_Profiling_Driven_Optimization.ipynb) |

### Colab Setup (2 steps)

1. **Enable GPU runtime:** `Runtime` > `Change runtime type` > select **T4 GPU** > `Save`
2. **Run the first cell** in any notebook — it installs `nvcc4jupyter` and loads the CUDA extension

## Topics Covered

| # | Notebook | Topics |
|---|----------|--------|
| 15 | Cooperative Groups | Thread groups, tiled partitions, grid-wide sync, flexible reductions |
| 16 | Dynamic Parallelism | Nested kernel launches, recursive algorithms, adaptive work |
| 17 | CUDA Graphs | Graph capture, replay, reduced launch overhead, graph updates |
| 18 | Tensor Cores | WMMA API, mixed-precision matmul, FP16/TF32, performance analysis |
| 19 | Multi-GPU Programming | Peer-to-peer access, multi-GPU patterns, scaling strategies |
| 20 | Memory Pools and Async Malloc | `cudaMallocAsync`, stream-ordered allocators, memory reuse |
| 21 | Profiling-Driven Optimization | Nsight workflow, bottleneck identification, iterative optimization |

## Prerequisites

- Completion of the [Beginner](https://github.com/praveen-dedigamage/cuda-cpp-course) and [Intermediate](https://github.com/praveen-dedigamage/cuda-cpp-course-intermediate) courses
- Strong understanding of: shared memory, reductions, streams, warp primitives
- A Google account (for Colab) — **no local GPU required**

## Running Locally (Alternative)

```bash
pip install nvcc4jupyter jupyter
jupyter notebook
```

Note: Some notebooks (Tensor Cores, Multi-GPU) require specific hardware features. Colab's T4 GPU supports most features. Multi-GPU notebooks require multi-GPU systems for full functionality.
