/* What static (software) instruction scheduling buys on the in-order Cortex-A55.
 * Same instructions, different order or number of independent chains. Every loop is inline asm, so the
 * compiler cannot reorder it; the order written is the order the core issues. 1 thread.
 * Cycles come from a chain of dependent 1-cycle adds, so the result does not depend on the clock governor.
 * Build: gcc -O2 -march=armv8.2-a+fp16 -static -o ilp ilp.c   Run: taskset -c 4 ./ilp */
#include <stdio.h>
#include <time.h>

#define N 20000000L
#define X2(s) s s
#define X4(s) X2(s) X2(s)
#define X8(s) X4(s) X4(s)
#define X16(s) X8(s) X8(s)
#define B1(F) F(0)
#define B2(F) F(0) F(1)
#define B4(F) B2(F) F(2) F(3)
#define B8(F) B4(F) F(4) F(5) F(6) F(7)
#define B16(F) B8(F) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define Z(a) "movi v" #a ".16b, #0\n"
#define S(a) "fmla v" #a ".4s, v16.4s, v17.4s\n"
#define H(a) "fmla v" #a ".8h, v16.8h, v17.8h\n"
#define E(a) "fmla v" #a ".8h, v9.8h, v8.h[" #a "]\n"          /* GEMM form: by element (index reg must be v0-v15) */
#define LQ(r, o) "ldr q" #r ", [%x1, #" #o "]\n"
#define LD(r, o, x) "ldr d" #r ", [%x1, #" #o "]\n ldr " #x ", [%x1, #" #o "+8]\n ins v" #r ".d[1], " #x "\n"
#define LP(r, o, x) "ldr d" #r ", [%x1, #" #o "]\n ldr " #x ", [%x1, #" #o "+8]\n"
#define IN(r, x) "ins v" #r ".d[1], " #x "\n"
#define SM(t) "smull v" #t ".8h, v16.8b, v17.8b\n"
#define SL(t) "smlal2 v" #t ".8h, v16.16b, v17.16b\n"
#define SA(a, t) "sadalp v" #a ".4s, v" #t ".8h\n"
#define FP32 "fmov v16.4s, #1.0\n fmov v17.4s, #0.125\n"
#define FP16 "fmov v16.8h, #1.0\n fmov v17.8h, #0.125\n fmov v9.8h, #1.0\n fmov v8.8h, #0.125\n"
#define INT8 "movi v16.16b, #3\n movi v17.16b, #5\n"
#define K(name, init, body) static void name(long n, const void *p) { asm volatile(B16(Z) init "mov x9, #0\n" \
    "1:\n" body "subs %x0, %x0, #1\n b.ne 1b\n" : "+r"(n) : "r"(p) : "v0", "v1", "v2", "v3", "v4", "v5", "v6", \
    "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", \
    "v23", "v24", "v25", "x9", "x11", "x12", "x13", "cc", "memory"); }

K(cal, "", X16("add x9, x9, #1\n"))                                     /* 16 cycles per iteration */
K(s1, FP32, X16(B1(S))) K(s2, FP32, X8(B2(S))) K(s4, FP32, X4(B4(S))) K(s8, FP32, X2(B8(S))) K(s16, FP32, B16(S))
K(h1, FP16, X16(B1(H))) K(h2, FP16, X8(B2(H))) K(h4, FP16, X4(B4(H))) K(h8, FP16, X2(B8(H))) K(h16, FP16, B16(H))
K(e0, FP16, X2(B8(E)))
K(eq, FP16, E(0) E(1) E(2) E(3) LQ(20, 0) E(4) E(5) E(6) E(7) LQ(21, 16)
            E(0) E(1) E(2) E(3) LQ(22, 32) E(4) E(5) E(6) E(7) LQ(23, 48))
K(ed, FP16, E(0) E(1) E(2) E(3) LD(20, 0, x9) E(4) E(5) E(6) E(7) LD(21, 16, x11)
            E(0) E(1) E(2) E(3) LD(22, 32, x12) E(4) E(5) E(6) E(7) LD(23, 48, x13))
K(e2, FP16, E(0) LP(20, 0, x9) E(1) E(2) E(3) IN(20, x9) E(4) LP(21, 16, x11) E(5) E(6) E(7) IN(21, x11)
            E(0) LP(22, 32, x12) E(1) E(2) E(3) IN(22, x12) E(4) LP(23, 48, x13) E(5) E(6) E(7) IN(23, x13))
K(e4, FP16, E(0) E(1) E(2) E(3) "ldr d20, [%x1]\n" E(4) E(5) E(6) E(7) "ldr d21, [%x1, #16]\n"
            E(0) E(1) E(2) E(3) "ldr d22, [%x1, #32]\n" E(4) E(5) E(6) E(7) "ldr d23, [%x1, #48]\n")
K(sv, "ldr q16, [%x1]\n ldr q17, [%x1, #16]\n", X2(B8(S)))            /* peak.c values: 1.0001 x 0.9999 */
#define P(a) "fmla v" #a ".4s, v1.4s, v0.4s\n"
#define PINIT "fmov v1.4s, #1.0\n fmov v0.4s, #0.125\n"
K(p8, PINIT, P(17) P(16) P(7) P(6) P(5) P(4) P(3) P(2))                     /* peak.c's compiled FP32 loop, as gcc wrote it */
K(p16, PINIT, X2(P(17) P(16) P(7) P(6) P(5) P(4) P(3) P(2)))                 /* same registers, 16 per iteration */
K(q8, FP32, B8(S))                                                           /* ilp registers, 8 per iteration */
/* peak.c's loop again, its start moved to word w of a 64-byte line (the nops run once, before the loop) */
#define KA(name, w) static void name(long n, const void *p) { asm volatile(B16(Z) PINIT ".p2align 6\n .rept " #w "\n nop\n .endr\n" \
    "1:\n" P(17) P(16) P(7) P(6) P(5) P(4) P(3) P(2) "subs %x0, %x0, #1\n b.ne 1b\n" : "+r"(n) : "r"(p) : "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
    "v4", "v5", "v6", "v7", "v16", "v17", "cc"); }
KA(a0, 0) KA(a1, 1) KA(a2, 2) KA(a3, 3) KA(a4, 4) KA(a5, 5) KA(a6, 6) KA(a7, 7)
KA(a8, 8) KA(a9, 9) KA(a10, 10) KA(a11, 11) KA(a12, 12) KA(a13, 13) KA(a14, 14) KA(a15, 15)
K(ip, INT8, SM(18) SA(0, 18) SM(19) SA(1, 19) SM(20) SA(2, 20) SM(21) SA(3, 21)
            SM(22) SA(4, 22) SM(23) SA(5, 23) SM(24) SA(6, 24) SM(25) SA(7, 25))
K(is, INT8, SM(18) SM(19) SM(20) SM(21) SM(22) SM(23) SM(24) SM(25)
            SA(0, 18) SA(1, 19) SA(2, 20) SA(3, 21) SA(4, 22) SA(5, 23) SA(6, 24) SA(7, 25))
K(tp, INT8, SM(18) SL(18) SA(0, 18) SM(19) SL(19) SA(1, 19) SM(20) SL(20) SA(2, 20) SM(21) SL(21) SA(3, 21)
            SM(22) SL(22) SA(4, 22) SM(23) SL(23) SA(5, 23) SM(24) SL(24) SA(6, 24) SM(25) SL(25) SA(7, 25))
K(ts, INT8, SM(18) SM(19) SM(20) SM(21) SM(22) SM(23) SM(24) SM(25) SL(18) SL(19) SL(20) SL(21) SL(22) SL(23) SL(24)
            SL(25) SA(0, 18) SA(1, 19) SA(2, 20) SA(3, 21) SA(4, 22) SA(5, 23) SA(6, 24) SA(7, 25))

static _Alignas(64) unsigned char buf[64];

static double best(void (*f)(long, const void *)) {    /* best of 3, seconds */
    double b = 1e9;
    for (int r = 0; r < 3; r++) {
        struct timespec a, z;
        clock_gettime(CLOCK_MONOTONIC, &a); f(N, buf); clock_gettime(CLOCK_MONOTONIC, &z);
        double t = (z.tv_sec - a.tv_sec) + (z.tv_nsec - a.tv_nsec) * 1e-9;
        if (t < b) b = t;
    }
    return b;
}

int main(void) {
    static const struct { const char *name; void (*f)(long, const void *); int mac, ins; } t[] = {
        {"fp32 fmla, 1 chain", s1, 64, 16}, {"fp32 fmla, 2 chains", s2, 64, 16}, {"fp32 fmla, 4 chains", s4, 64, 16},
        {"fp32 fmla, 8 chains", s8, 64, 16}, {"fp32 fmla, 16 chains", s16, 64, 16},
        {"fp16 fmla, 1 chain", h1, 128, 16}, {"fp16 fmla, 2 chains", h2, 128, 16}, {"fp16 fmla, 4 chains", h4, 128, 16},
        {"fp16 fmla, 8 chains", h8, 128, 16}, {"fp16 fmla, 16 chains", h16, 128, 16},
        {"fp16 fmla by element, 8 chains, no load", e0, 128, 16},
        {"  + 4 x ldr q (128-bit load)", eq, 128, 20},
        {"  + 4 x (ldr d + ldr x + ins)", ed, 128, 28},
        {"  + 4 x (ldr d + ldr x, ins 3 fmla later)", e2, 128, 28},
        {"  + 4 x ldr d (64-bit load, half the data)", e4, 128, 20},
        {"fp32 fmla, 8 chains, 1.0001 x 0.9999", sv, 64, 16},
        {"fp32 peak.c loop: 8 fmla, v1/v0 sources", p8, 32, 8},
        {"fp32 peak.c registers, 16 fmla per iter", p16, 64, 16},
        {"fp32 v16/v17 sources, 8 fmla per iter", q8, 32, 8},
        {"fp32 peak.c loop at word 0 of a 64 B line", a0, 32, 8}, {"  word 1", a1, 32, 8}, {"  word 2", a2, 32, 8},
        {"  word 3", a3, 32, 8}, {"  word 4", a4, 32, 8}, {"  word 5", a5, 32, 8}, {"  word 6", a6, 32, 8},
        {"  word 7", a7, 32, 8}, {"  word 8", a8, 32, 8}, {"  word 9", a9, 32, 8}, {"  word 10", a10, 32, 8},
        {"  word 11", a11, 32, 8}, {"  word 12", a12, 32, 8}, {"  word 13", a13, 32, 8}, {"  word 14", a14, 32, 8},
        {"  word 15", a15, 32, 8},
        {"int8 smull,sadalp paired (naive)", ip, 64, 16},
        {"int8 smull x8 then sadalp x8 (scheduled)", is, 64, 16},
        {"int8 smull,smlal2,sadalp paired", tp, 128, 24},
        {"int8 smull x8, smlal2 x8, sadalp x8", ts, 128, 24},
    };
    for (int i = 0; i < 4; i++) { ((float *)buf)[i] = 1.0001f; ((float *)buf)[4 + i] = 0.9999f; }
    best(cal);                                         /* let the governor ramp */
    double c0 = best(cal), hz = 16.0 * N / c0;
    printf("clock from add chain: %.0f MHz\n", hz / 1e6);
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        double cyc = best(t[i].f) * hz / N;           /* cycles per iteration */
        printf("%-44s %6.2f cyc/iter  %5.2f MAC/cycle  %4.2f instr/cycle\n", t[i].name, cyc, t[i].mac / cyc,
               (t[i].ins + 2) / cyc);
    }
    printf("clock from add chain (end): %.0f MHz\n", 16.0 * N / best(cal) / 1e6);
    return 0;
}
