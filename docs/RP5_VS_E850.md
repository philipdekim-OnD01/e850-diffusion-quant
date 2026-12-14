# Raspberry Pi 5와 Exynos 850 비교

Raspberry Pi 5 값은 원본 프로젝트(ehky123/rp5-diffusion-quant)의 **보고값**이고, 이 연구에서 Pi로 재현하지 않았다. E850 값은 10번 보드에서 잰 **실측값**이다. 두 값은 다른 사람이 다른 날, 다른 열 조건에서 쟀다.

## 1. 구조 비교

| 항목 | Raspberry Pi 5 (원본 보고 환경) | Exynos 850 (10번 보드) | 근거 |
|---|---|---|---|
| SoC | Broadcom BCM2712 | Samsung Exynos 850 (s5e3830) | Pi: 공개 사양, E850: DT `Samsung ERD3830 board based on EXYNOS3830` |
| CPU 코어 | Cortex-A76 × 4 | Cortex-A55 × 8 (클러스터 2개: CPU0-3, CPU4-7) | Pi: 공개 사양, E850: MIDR part 0xd05 실측 |
| 실행 방식 | 비순차(out-of-order) | 순차(in-order) | Arm 코어 문서 |
| 최대 클럭 | 2.4 GHz | 2.002 GHz | Pi: 공개 사양, E850: cpufreq 실측 |
| INT8 내적 (sdot/udot) | 있음 | **없음** | Pi: Arm A76 문서(Pi에서 확인 안 함), E850: 실행 시험 SIGILL, 커널 HWCAP에도 없음 |
| I8MM, BF16, SVE, SME | 없음 | 없음 | Pi: A76은 Armv8.2 코어(문서), E850: 실행 시험 SIGILL |
| FP16 산술 | 있음 | 있음 | E850: fp16 fadd 실행 확인 |
| 캐시 | 코어당 L2 512 KB, 공유 L3 2 MB | 미측정 (sysfs에 캐시 정보 없음) | Pi: 공개 사양 |
| 메모리 | 2 GB LPDDR4X-4267 | 3.5 GiB (MemTotal 3559 MiB), 메모리 컨트롤러 1539 MHz | Pi: 공개 사양, E850: 실측 |
| 스레드 수 | 4 | 1, 2, 4, 6, 8 시험 | |
| 열 | 원본 README: 80 °C를 넘어 값이 잠정적 | 4스레드 이상 연속 부하에서 85 °C 이상, 클럭 제한 | E850: 실측 (E850_BENCHMARK.md) |

<!-- RESULTS -->
