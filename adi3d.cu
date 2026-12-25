#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

__host__ __device__
inline size_t idx(size_t L, size_t i, size_t j, size_t k) {
    return (i * L + j) * L + k;
}

__host__ __device__
size_t checkIdx(size_t L, size_t i, size_t j, size_t k) {
    if (i > 0 && i < L - 1) {
        if (j > 0 && j < L - 1) {
            if (k > 0 && k < L - 1) {
                return 1;
            }
        }
    }
    return 0;
}

__global__ void stepi(int L, double *A) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t k = tid % L;
    size_t j = tid / L;

    if (j > 0 && j < L - 1 && k > 0 && k < L - 1) {
        for (int i = 1; i < L - 1; i++) {
            A[idx(L, i, j, k)] = (A[idx(L, i - 1, j, k)] + A[idx(L, i + 1, j, k)]) / 2.0f;
        }
    }
}

__global__ void stepj(int L, double *A) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t k = tid % L;
    size_t i = tid / L;

    if (i > 0 && i < L - 1 && k > 0 && k < L - 1) {
        for (int j = 1; j < L - 1; j++) {
            A[idx(L, i, j, k)] = (A[idx(L, i, j - 1, k)] + A[idx(L, i, j + 1, k)]) / 2.0f;
        }
    }
}

__device__ double atomicMax(double *output, double eps) {
    unsigned long long *out = reinterpret_cast<unsigned long long *>(output);
    unsigned long long old = atomicCAS(out, 0ULL, 0ULL);
    unsigned long long assumed;
    
    do {
        assumed = old;
        double cur = __longlong_as_double(old);
        double nmax = fmax(eps, cur);
        old = atomicCAS(out, assumed, __double_as_longlong(nmax));
    } while (assumed != old);

    return __longlong_as_double(old);
}

__device__ double warpMax(double eps) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        eps = fmax(eps, __shfl_down_sync(0xffffffff, eps, offset));
    }
    return eps;
}

__global__ void stepkAndMax(int L, double *A, double *output) {
    __shared__ double s[32];

    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = tid % L;
    size_t i = tid / L;

    size_t lane = threadIdx.x % 32;
    size_t warp = threadIdx.x / 32;

    double eps = 0.0f;
    if (i > 0 && i < L - 1 && j > 0 && j < L - 1) {
        for (int k = 1; k < L - 1; k++) {
            double tmp1 = (A[idx(L, i, j, k - 1)] + A[idx(L, i, j, k + 1)]) / 2.0f;
            double tmp2 = fabs(A[idx(L, i, j, k)] - tmp1);
            eps = fmax(eps, tmp2);
            A[idx(L, i, j, k)] = tmp1;
        }
    } else {
        eps = 0.0f;
    }
    
    eps = warpMax(eps);

    if (lane == 0) {
        s[warp] = eps;
    }
    __syncthreads();

    if (warp == 0) {
        eps = (lane < blockDim.x / 32) ? s[lane] : 0;
        eps = warpMax(eps);

        if (lane == 0) {
            atomicMax(output, eps);
        }
    }
}

__global__ void reinit(int L, double *A) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t) L * L * L) {
        return;
    }
    size_t k = tid % L;
    size_t j = (tid / L) % L;
    size_t i = (tid / L) / L;

    A[idx(L, i, j, k)] = checkIdx(L, i, j, k) ? 0.0f : 10.0 * i / (L - 1) + 10.0 * j / (L - 1) + 10.0 * k / (L - 1);;
}

extern "C"
double loop_cuda(int L, double *hA, double maxeps, int maxit, int check_a) {
    size_t n = (size_t) L * L;
    const size_t B_SIZE = 1024;
    size_t bytes = sizeof(double) * L * L * L;
    double *A;
    double *eps;
    cudaMalloc(&A, bytes);
    cudaMalloc(&eps, sizeof(double));
    reinit<<<1 + (n * L - 1) / B_SIZE, B_SIZE>>>(L, A);

    double heps;
    for (int it = 1; it <= maxit; it++) {
        cudaMemset(eps, 0, sizeof(double));
        stepi<<<1 + (n - 1) / B_SIZE, B_SIZE>>>(L, A);        
        stepj<<<1 + (n - 1) / B_SIZE, B_SIZE>>>(L, A);        
        stepkAndMax<<<1 + (n - 1) / B_SIZE, B_SIZE>>>(L, A, eps);        
        cudaMemcpy(&heps, eps, sizeof(double), cudaMemcpyDeviceToHost);
        printf(" IT = %4i   EPS = %14.7E\n", it, heps);
        if (heps < maxeps) {
            break;
        }
    }

    if (check_a) {
        cudaMemcpy(hA, A, bytes, cudaMemcpyDeviceToHost);
    }
    
    cudaFree(eps);
    cudaFree(A);
    return heps;
}
