/* STREAM-style memory bandwidth (copy, triad), OpenMP. Build: gcc -O2 -fopenmp -static -o stream stream.c
 * Run: OMP_NUM_THREADS=N ./stream [MiB per array, default 128]. Best of 10 passes, bytes moved / time. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char **argv) {
    size_t n = (size_t)(argc > 1 ? atoi(argv[1]) : 128) * 1024 * 1024 / sizeof(double);
    double *a = malloc(n * 8), *b = malloc(n * 8), *c = malloc(n * 8), best_cp = 1e9, best_tr = 1e9;
    if (!a || !b || !c) return 1;
    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    for (int k = 0; k < 10; k++) {
        double t = omp_get_wtime();
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) c[i] = a[i];
        t = omp_get_wtime() - t; if (t < best_cp) best_cp = t;
        t = omp_get_wtime();
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        t = omp_get_wtime() - t; if (t < best_tr) best_tr = t;
    }
    printf("threads %d  copy %.2f GB/s  triad %.2f GB/s  (check %.1f)\n", omp_get_max_threads(),
           2.0 * n * 8 / best_cp / 1e9, 3.0 * n * 8 / best_tr / 1e9, a[n / 2]);
    return 0;
}
