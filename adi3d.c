/* ADI program */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define Max(a, b) ((a) > (b) ? (a) : (b))

#ifndef L_SIZE
#define L_SIZE 900
#endif
#ifndef ITMAX
#define ITMAX 10
#endif

#if !defined(CPU) && !defined(OMP) && !defined(CUDA)
#define CPU
#endif

double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

void init(int L, double A[L][L][L]) {
    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            for (int k = 0; k < L; k++) {
                if (i == 0 || j == 0 || k == 0 || i == L - 1 || j == L - 1 || k == L - 1) {
                    A[i][j][k] = 10.0 * i / (L - 1) + 10.0 * j / (L - 1) + 10.0 * k / (L - 1);
                } else {
                    A[i][j][k] = 0;
                }
            }
        }
    }
}

double loop_cpu(int L, double A[L][L][L], double maxeps, int maxit) {
    double eps = 0;
    for (int it = 1; it <= maxit; it++) {
        eps = 0;

        for (int i = 1; i < L - 1; i++) {
            for (int j = 1; j < L - 1; j++) {
                for (int k = 1; k < L - 1; k++) {
                    A[i][j][k] = (A[i - 1][j][k] + A[i + 1][j][k]) / 2;
                }
            }
        }

        for (int i = 1; i < L - 1; i++) {
            for (int j = 1; j < L - 1; j++) {
                for (int k = 1; k < L - 1; k++) {
                    A[i][j][k] = (A[i][j - 1][k] + A[i][j + 1][k]) / 2;
                }
            }
        }

        for (int i = 1; i < L - 1; i++) {
            for (int j = 1; j < L - 1; j++) {
                for (int k = 1; k < L - 1; k++) {
                    double tmp1 = (A[i][j][k - 1] + A[i][j][k + 1]) / 2;
                    double tmp2 = fabs(A[i][j][k] - tmp1);
                    eps = Max(eps, tmp2);
                    A[i][j][k] = tmp1;
                }
            }
        }

        printf(" IT = %4i   EPS = %14.7E\n", it, eps);
        if (eps < maxeps) {
            break;
        }
    }
    return eps;
}

double loop_omp(int L, double A[L][L][L], double maxeps, int maxit) {
    int num_procs = omp_get_num_procs();
    printf(" Omp num procs            = %4d\n", num_procs);
    omp_set_num_threads(num_procs);
    
    double eps = 0;
    for (int it = 1; it <= maxit; it++) {
        eps = 0;

        #pragma omp parallel for
        for (int j = 1; j < L - 1; j++) {
            for (int i = 1; i < L - 1; i++) {
                for (int k = 1; k < L - 1; k++) {
                    A[i][j][k] = (A[i - 1][j][k] + A[i + 1][j][k]) / 2;
                }
            }
        }

        #pragma omp parallel for
        for (int i = 1; i < L - 1; i++) {
            for (int j = 1; j < L - 1; j++) {
                for (int k = 1; k < L - 1; k++) {
                    A[i][j][k] = (A[i][j - 1][k] + A[i][j + 1][k]) / 2;
                }
            }
        }

        #pragma omp parallel for collapse(2) reduction(max: eps)
        for (int i = 1; i < L - 1; i++) {
            for (int j = 1; j < L - 1; j++) {
                for (int k = 1; k < L - 1; k++) {
                    double tmp1 = (A[i][j][k - 1] + A[i][j][k + 1]) / 2;
                    double tmp2 = fabs(A[i][j][k] - tmp1);
                    eps = Max(eps, tmp2);
                    A[i][j][k] = tmp1;
                }
            }
        }

        printf(" IT = %4i   EPS = %14.7E\n", it, eps);
        if (eps < maxeps) {
            break;
        }
    }
    return eps;
}

double loop_cuda(int L, double *hA, double maxeps, int maxit, int check_a);

#ifdef CPU_CHECKED
int check(int L, double A[L][L][L], double eps_1, double B[L][L][L], double eps_2) {
    if (fabs(eps_2 - eps_1) > 1e-9) {
        return 1;
    }

    for (int i = 0; i < L; i++) {
        for (int j = 0; j < L; j++) {
            for (int k = 0; k < L; k++) {
                if (fabs(A[i][j][k] - B[i][j][k]) > 1e-9) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
#endif

int main(void) {
    const int L = L_SIZE;
    const double maxeps = 0.01;
    double (*A)[L_SIZE][L_SIZE] = malloc((size_t) L * sizeof(*A));

    double startt = seconds();
    init(L, A);
    double endt = seconds();
    double init_time = endt - startt;
    printf("Initialization Time in seconds =       %12.2lf\n", init_time);

    startt = seconds();
#ifdef CPU
    double eps = loop_cpu(L, A, maxeps, ITMAX);
#endif
#ifdef OMP
    double eps = loop_omp(L, A, maxeps, ITMAX);
#endif
#ifdef CUDA
    int check_a = 0;
#ifdef CPU_CHECKED
    check_a = 1;
#endif
    double eps = loop_cuda(L, &A[0][0][0], maxeps, ITMAX, check_a);
#endif
    endt = seconds();
    double work_time = endt - startt;

    printf(" ADI3D Benchmark Completed.\n");
    printf(" Size            = %4d x %4d x %4d\n", L, L, L);
    printf(" Iterations      =       %12d\n", ITMAX);
    printf("Work Time in seconds =       %12.2lf\n", work_time);
    printf(" Operation type  =   double precision\n");
    printf(" Verification    =       %12s\n", (fabs(eps - 0.07249074) < 1e-6 ? "SUCCESSFUL" : "UNSUCCESSFUL"));

#ifdef CPU_CHECKED
    printf("CPU CHECK\n");
    double (*B)[L_SIZE][L_SIZE] = malloc((size_t) L * sizeof(*B));
    init(L, B);
    double eps_2 = loop_cpu(L, B, maxeps, ITMAX);
    if (check(L, A, eps, B, eps_2)) {
        printf("CPU CHECK FAILED\n");
    } else {
        printf("CPU CHECK PASSED\n");
    }
    free(B);
#endif

    free(A);
    printf(" END OF ADI3D Benchmark\n");
    return 0;
}
