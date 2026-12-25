#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

/*
 * hA contains the initialized L x L x L array in row-major order.
 * Return the final eps. When check_a != 0, copy the final array back to hA.
 * Print iterations in the same format as loop_cpu:
 *     printf(" IT = %4i   EPS = %14.7E\n", it, eps);
 */
extern "C"
double loop_cuda(int L, double *hA, double maxeps, int maxit, int check_a) {
    /* TODO: implement the CUDA version. */
    (void) L;
    (void) hA;
    (void) maxeps;
    (void) maxit;
    (void) check_a;
    return NAN;
}
