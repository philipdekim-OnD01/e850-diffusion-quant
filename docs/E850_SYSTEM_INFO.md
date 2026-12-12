# Exynos 850 보드 시스템 정보 (실측)

측정일: 2026-12-12, 대상: WinLink E850-96 "10번 보드". 원자료는 [`results/e850/metrics/system_info.json`](../results/e850/metrics/system_info.json)이고 `python e850/detect_hardware.py`로 다시 만들 수 있다. 이 문서의 값은 모두 보드에서 읽은 값이며 추정한 값은 없다.

## 1. 요약

| 항목 | 실측값 | 확인 방법 |
|---|---|---|
| 보드 / SoC | `Samsung ERD3830 board based on EXYNOS3830` (Exynos 850의 내부명 = 3830) | `/proc/device-tree/model` |
| CPU | Cortex-A55 × 8 (`CPU part 0xd05`, r0p1), 클러스터 2개 × 4코어 | `lscpu`, `/proc/cpuinfo` |
| 주파수 | 두 클러스터 모두 546~2002 MHz, 12단계 | `cpufreq/policy0`, `policy4` |
| governor | `schedutil` (가능: energy_aware, conservative, powersave, performance, schedutil) | `scaling_governor` |
| RAM | MemTotal 3559 MiB, 측정 때 MemAvailable 약 2.1 GiB (CMA 236 MiB 별도) | `/proc/meminfo` |
| Swap | zram 1.7 GiB (lz4), 디스크 swap 없음 | `/proc/swaps`, `/sys/block/zram0` |
| 저장장치 | eMMC `userdata` ext4 54 GB, 여유 43 GB | `df -h` |
| OS / 커널 | Debian 12 (bookworm), Linux 5.10.157 (vendor Android 13 BSP 커널), aarch64 | `uname -a`, `/etc/os-release` |
| Python | 3.11.2 (시스템), `ensurepip` 없음(python3-venv 미설치) | `python3 --version` |
| ONNX Runtime | 1.32.0 (PyPI aarch64 wheel), provider: `CPUExecutionProvider`, `AzureExecutionProvider` | `e850/check_runtime.py` |
| GPU | Mali-G52 MP1 (`Mali-G52 1 cores r0p0 0x7212`), vendor `mali_kbase`, `/dev/mali0`, DVFS 377~1001 MHz | sysfs `11500000.mali/gpuinfo` |
| NPU | 없음. `/dev/npu_throughput*` 등은 vendor 커널의 PM QoS 요청 노드이고 NPU 장치가 아니다 | `/dev` |
| 메모리 버스 | MIF devfreq 421~1539 MHz (`interactive`) | `/sys/class/devfreq/17000010.devfreq_mif` |

## 2. CPU 명령어 확장: 커널 표시와 실제 실행

ONNX Runtime(MLAS)은 커널이 알려 주는 HWCAP으로 커널 함수를 고른다. 그래서 커널 표시와 하드웨어 실제 동작을 따로 확인했다. 실제 동작은 확장마다 명령어 하나를 자식 프로세스에서 실행해 보고 SIGILL 여부로 판정했다([`e850/isa_probe/isa_probe.c`](../e850/isa_probe/isa_probe.c), Mac Docker에서 정적 빌드).

| 확장 | 커널 HWCAP (`/proc/cpuinfo`) | E850 실제 실행 (CPU0, 4, 7 동일) | 비교: Mac Docker linux/arm64 |
|---|---|---|---|
| NEON / ASIMD | 있음 (`asimd`) | 실행 | 실행 |
| FP16 산술 (`fphp`, `asimdhp`) | 있음 | `fadd v0.8h` 실행 | 실행 |
| **Dot Product (`asimddp`, SDOT/UDOT)** | **없음** | **`sdot` SIGILL** | 실행 |
| I8MM (SMMLA) | 없음 | SIGILL | 실행 |
| BF16 (BFDOT) | 없음 | SIGILL | 실행 |
| SVE | 없음 | SIGILL | SIGILL |

- 커널 값: `HWCAP=0x19fff`, `HWCAP2=0`. 커널이 에뮬레이션해 주는 `ID_AA64ISAR0_EL1` 값은 `0x10211120`이고 DP 필드는 0이다.
- 판단: 이 A55(r0p1)는 Dot Product를 **하드웨어에서 실행하지 못한다**. 커널이 숨긴 것이 아니다. Cortex-A55가 일반적으로 Dot Product를 지원한다는 설명과 다르므로 보고서에는 이 실측을 근거로 쓴다.
- 영향: Raspberry Pi 5의 Cortex-A76은 Dot Product가 있다(Arm 문서 기준이며, Pi에서 직접 확인하지는 않았다). 따라서 INT8 GEMM 커널 경로가 두 보드에서 다르다. INT8 동적 양자화 품질 문제는 [E850_PORTING_GUIDE.md](E850_PORTING_GUIDE.md) 5장에 정리했다.

## 3. 주파수, 발열, 스로틀링

| 항목 | 값 |
|---|---|
| cpufreq policy | `policy0` = CPU0~3, `policy4` = CPU4~7. 둘 다 546, 650, 806, 949, 1053, 1157, 1300, 1456, 1586, 1742, 1846, 2002 MHz |
| thermal zone | `LITTLE0`, `LITTLE1`(CPU), `G3D`(GPU). 정책 `step_wise` |
| trip point | 20 °C(active), 76, 81, 86, 91, 96, 101 °C(active), 115 °C(hot) |
| 냉각 장치 | `thermal-cpufreq-0`, `thermal-cpufreq-1`. 단계 0~11 |
| 측정 시작 때 | LITTLE0/1 63~69 °C, G3D 58 °C (5MP 카메라 뷰어가 도는 상태), 냉각 단계 0, 부팅 이후 냉각 전이 0회 |

- 스로틀링 판정: Pi의 `vcgencmd get_throttled`를 대신해 `cooling_device*/stats/total_trans`(부팅 이후 냉각 단계가 바뀐 횟수)와 `cur_state`를 읽는다. 둘 다 0이면 `0x0`으로 기록한다(`rp5diff/sysmon.py`의 `cpufreq_cooling()`).
- 팬·방열판 등 냉각 장치와 실험실 온도는 확인하거나 기록하지 않았다.

## 4. CPU 배치와 배경 부하

- `os.cpu_count()`는 8이지만 `nproc`은 **7**이다. 이 보드는 systemd가 띄우는 모든 프로세스를 CPU0~6에 묶는다(`/etc/systemd/system.conf.d/e850-cpu7.conf`, `CPUAffinity=0-6`). CPU7은 Wi-Fi 인터럽트와 다른 프로젝트의 웹 서버용으로 비워 둔 코어다. ssh 세션도 affinity `0x7f`를 물려받는다.
- 따라서 8스레드 실험은 `taskset -c 0-7`로 CPU7을 명시적으로 열어야 한다. 그렇지 않으면 스레드가 8개여도 코어는 7개만 쓴다.
- 측정 시작 때 배경 부하(load average 약 1.2):
  - `ov5647-cap.py --live --x11`(CPU 약 90%, 5MP 카메라 미리보기, `e850-ov5647-desk.service`)
  - Xorg(약 12%), mariadb, presence 기록 등
- 이 부하는 벤치마크 결과에 영향을 준다. 각 실험 기록에 실험 당시의 배경 프로세스를 남긴다.

## 5. GPU와 가속기

- Mali-G52 MP1은 vendor `mali_kbase`로 동작하고, 이 보드 저장소(e85096-dvs-bringup)에서 Mesa panfrost로 GLES 3.1까지 확인되어 있다.
- ONNX Runtime PyPI wheel에는 Mali용 execution provider(ACL, ArmNN, OpenCL 등)가 없다. 따라서 이 연구의 추론은 모두 CPU(`CPUExecutionProvider`)로 한다. GPU나 NPU 가속은 가정하지 않는다.

## 6. 비교 기준 Mac

변환·양자화·평가를 한 Mac의 실측값이다.

| 항목 | 값 |
|---|---|
| `sysctl machdep.cpu.brand_string` | `Apple M6`(작업 지시서에는 M4로 적혀 있으나 실측값을 따른다) |
| RAM / 코어 | 32 GB / 12 |
| Python / 주요 패키지 | 3.12.2, torch 2.15.0, diffusers 0.43.0, transformers 5.27.1, onnx 1.23.2, onnxruntime 1.32.0 |
| CPU 기능 | `sysctl hw.optional.arm`: FEAT_DotProd, FEAT_I8MM, FEAT_SME, FEAT_SME2 모두 1. Docker linux/arm64 안에서는 `sdot`, `smmla`, `bfdot`이 실행되고 SME는 보이지 않는다 |
