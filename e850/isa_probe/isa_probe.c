/* Executes one instruction per ISA extension in a child process: SIGILL = not implemented.
 * Checks hardware, independent of what the kernel advertises in HWCAP. Build: gcc -O1 -static. */
#include <stdio.h>
#include <signal.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/auxv.h>

static void t_sdot(void)  { __asm__ volatile(".inst 0x4e829420" ::: "v0"); }  /* sdot  v0.4s, v1.16b, v2.16b */
static void t_fp16(void)  { __asm__ volatile(".inst 0x4e421420" ::: "v0"); }  /* fadd  v0.8h, v1.8h, v2.8h  */
static void t_smmla(void) { __asm__ volatile(".inst 0x4e82a420" ::: "v0"); }  /* smmla v0.4s, v1.16b, v2.16b (i8mm) */
static void t_bf16(void)  { __asm__ volatile(".inst 0x6e42fc20" ::: "v0"); }  /* bfdot v0.4s, v1.8h, v2.8h  */
static void t_sve(void)   { __asm__ volatile(".inst 0x04a03000"); }           /* sve: orr z0.d,z0.d,z0.d     */

static int run(const char *name, void (*f)(void)) {
    pid_t p = fork();
    if (p == 0) { f(); _exit(0); }
    int st; waitpid(p, &st, 0);
    int ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
    printf("%-6s %s\n", name, ok ? "executes" : (WIFSIGNALED(st) && WTERMSIG(st) == SIGILL ? "SIGILL" : "other-signal"));
    return ok;
}

int main(void) {
    unsigned long isar0 = 0;
    __asm__ volatile("mrs %0, ID_AA64ISAR0_EL1" : "=r"(isar0));  /* kernel-emulated, sanitized view */
    printf("HWCAP=0x%lx HWCAP2=0x%lx\n", getauxval(AT_HWCAP), getauxval(AT_HWCAP2));
    printf("ID_AA64ISAR0_EL1(sanitized)=0x%016lx DP=%lu\n", isar0, (isar0 >> 44) & 0xf);
    run("sdot", t_sdot); run("fp16", t_fp16); run("i8mm", t_smmla); run("bf16", t_bf16); run("sve", t_sve);
    return 0;
}
