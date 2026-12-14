/* Peak NEON throughput per thread: FP32 FMA (vfmaq_f32) and INT8 multiply-accumulate without Dot Product
 * (vmull_s8 + vpadalq_s16, the instruction pair an int8 GEMM must use on a core without sdot).
 * 8 independent accumulators held in registers (written out, not an array, so nothing goes through memory).
 * plus FP16 FMA (vfmaq_f16, 8 lanes; ARMv8.2 FP16 arithmetic, which the E850's A55 has).
 * A 0.5 s busy region runs first: schedutil raises the clock per task, so a fresh thread runs below full clock for its
 * first ~0.1 s, and FP32 (timed first) read about half its rate before 2026-12-14.
 * Build: gcc -O2 -march=armv8.2-a+fp16 -fopenmp -static -o peak peak.c   Run: OMP_NUM_THREADS=N ./peak */
#include <arm_neon.h>
#include <omp.h>
#include <stdio.h>

#define IT 20000000L
#define R8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

int main(void) {
    double t, gf, gi, gh;
    float sinkh = 0;
    float sinkf = 0; int sinki = 0;
    double w = omp_get_wtime();
    #pragma omp parallel
    while (omp_get_wtime() - w < 0.5) ;
    t = omp_get_wtime();
    #pragma omp parallel reduction(+:sinkf)
    {
        float32x4_t b = vdupq_n_f32(1.0001f), c = vdupq_n_f32(0.9999f);
#define DA(k) float32x4_t a##k = vdupq_n_f32((float)k);
#define FA(k) a##k = vfmaq_f32(a##k, b, c);
#define SA(k) sinkf += vgetq_lane_f32(a##k, 0);
        R8(DA)
        for (long i = 0; i < IT; i++) { R8(FA) }
        R8(SA)
    }
    t = omp_get_wtime() - t;
    gf = omp_get_max_threads() * IT * 8.0 * 4 * 2 / t / 1e9;            /* 4 lanes × (mul+add) */
    t = omp_get_wtime();
    #pragma omp parallel reduction(+:sinkh)
    {
        float16x8_t b = vdupq_n_f16(1.0f), c = vdupq_n_f16(0.0001f);  /* a += 1*1e-4: no zero operand; stays finite (stops below half an ulp) */
#define DH(k) float16x8_t h##k = vdupq_n_f16((float16_t)k);
#define FH(k) h##k = vfmaq_f16(h##k, b, c);
#define SH(k) sinkh += (float)vgetq_lane_f16(h##k, 0);
        R8(DH)
        for (long i = 0; i < IT; i++) { R8(FH) }
        R8(SH)
    }
    t = omp_get_wtime() - t;
    gh = omp_get_max_threads() * IT * 8.0 * 8 * 2 / t / 1e9;            /* 8 lanes × (mul+add) */
    t = omp_get_wtime();
    #pragma omp parallel reduction(+:sinki)
    {
        int8x8_t y = vdup_n_s8(5), one = vdup_n_s8(1);
#define DI(k) int32x4_t c##k = vdupq_n_s32(k); int8x8_t x##k = vdup_n_s8((int8_t)(k + 2));  /* not 1: a multiply by 1 compiles to sxtl */
#define FI(k) c##k = vpadalq_s16(c##k, vmull_s8(x##k, y));
#define SI(k) sinki += vgetq_lane_s32(c##k, 0);
        R8(DI)
        for (long i = 0; i < IT; i++) { R8(FI) y = vadd_s8(y, one); }  /* y changes so smull cannot be hoisted */
        R8(SI)
    }
    t = omp_get_wtime() - t;
    gi = omp_get_max_threads() * IT * 8.0 * 8 * 2 / t / 1e9;            /* 8 lanes × (mul+add) */
    printf("threads %d  fp32 fma %.1f GFLOP/s  int8 smull+sadalp %.1f GOP/s  fp16 fma %.1f GFLOP/s  (check %g %d %g)\n",
           omp_get_max_threads(), gf, gi, gh, sinkf, sinki, sinkh);
    return 0;
}
