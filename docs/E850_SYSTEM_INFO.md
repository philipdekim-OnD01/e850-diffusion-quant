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
- **전력 센서 없음**(2026-12-12 확인): `/sys/class/hwmon`이 없고, `power_supply`에는 무선 마우스 배터리(`hidpp_battery_0`)만 있으며, IIO 장치는 범용 ADC(`11c40000.adc`, 전압 원시값 8채널)뿐이다. 그래서 소비전력은 **미측정**이다. 측정하려면 12 V 입력에 외부 전력계를 달아야 한다. `/sys/kernel/ems/energy_table`은 커널 스케줄러용 모델 값이라 측정값으로 쓰지 않는다.
- 메모리 컨트롤러(MIF devfreq)는 측정 기간에 거의 계속 1539 MHz였다(`time_in_state`: 1539 MHz 7,784,104, 676 MHz 312).

### 3.1 입력이 없으면 CPU 클럭을 묶는 절전 서비스

- 10번 보드에는 `e850-sleep.service`가 동작하고 있다. 입력이 10분 없으면 두 클러스터의 `scaling_max_freq`를 546 MHz로 내린다. 이 bring-up 저장소의 보드 표에는 "설치 전"으로 적혀 있었지만 실제로는 설치되어 있었다.
- 2026-12-12 첫 측정 세션은 15:21:27부터 이 상태여서 UNet 워밍업이 35 s(정상 약 11.5 s) 걸렸다. 그 세션의 결과는 모두 지웠다.
- 사용자가 16:01에 sudo로 서비스를 멈춘 뒤 다시 쟀다. 측정이 끝나면 다시 켠다(`sudo systemctl start e850-sleep.service`).
- `e850/run_benchmark.sh`는 설정마다 `scaling_max_freq`가 `cpuinfo_max_freq`와 다르면 측정하지 않고 멈춘다.

### 3.2 8코어 FP16 부하에서 보드가 멈춤: CPU 전원 레일 과전류 (2026-12-12, 12-13)

**관찰한 사실**
- 2026-12-12 16:54:42(보드 시각, UTC)에 NCNN FP16 8스레드 측정(`e850_ncnn_t8`) 워밍업이 끝나고 첫 반복이 도는 중에 보드가 멈췄다. Wi-Fi와 ping이 모두 끊겼다. 사용자가 전원을 다시 넣어야 살아났다.
- 이전 부팅의 커널 로그에 PMIC(S2MPU12) **BUCK1 과전류 경고(OI) 3570회와 과전류 보호(OCP) 147회**가 있었다. BUCK1은 device tree `s2mpu12mfd@1f/regulators/BUCK1` = `vdd_cpu`로, CPU 8코어가 함께 쓰는 전원이다. 측정 때 전압은 1.0875 V, DT 최대는 1.2 V였다.
- 처음 걸린 때는 16:34:27이다. 그 전의 1·2·4·6스레드 측정(ORT INT8)과 그 앞 두 번의 부팅에는 한 번도 없었다.

| 시각 (커널 로그) | 하던 일 | OI | OCP |
|---|---|---|---|
| 16:34:27~16:37:40 | ORT INT8 8스레드 10회(`e850_t8`) | 804 | 14 |
| 16:38:22~16:48:21 | ORT INT8 8스레드 30회(`e850_best_t8`) | 2,737 | 19 |
| 16:52:51~56 (5 s) | 마이크로벤치 8스레드 FP32 FMA·INT8 | 17 | 50 |
| 16:54:20~42 (22 s) | NCNN FP16 8스레드, 그 뒤 로그 끊김 | 12 | 64 |

- 커널 로그 시각은 보드 `date`보다 약 15 s 이르다. 마이크로벤치는 세션 로그에 16:53:06~12로 적혀 있다.
- 멈추기 0.25 s 전 마지막 모니터 기록: CPU 사용률 77~93 %, 클러스터 주파수 1586/1515 MHz, 온도 87/88 °C(냉각 단계 3), MemAvailable 766 MiB. 열 보호 트립(91 °C 이상)이나 메모리 부족은 없었다.

**두 번째 멈춤 (2026-12-13, 주파수 상한 시험 중)**
- 1742 MHz 상한: NCNN 8스레드 5.26, 5.35, 5.21 s. 3회째 반복 중 OCP 1회(OI 3회)가 걸려 감시 장치가 측정을 끊었다.
- 1586 MHz 상한: 시험 4회는 OI·OCP 0회. 이어서 쉬지 않고 10회를 재다가 10회째 도중(23:08경 UTC, 이 상한에서 약 4분째)에 멈췄다. 끝난 9회는 5.35~5.91 s, 중앙값 5.42 s다(로그 값; 결과 JSON은 저장 전에 멈춤).
- 부하 중 `vdd_cpu` 전압: 1586 MHz 0.906 V, 1300 MHz 0.806 V. 2002 MHz일 때는 1.0875 V였다.
- 디스크에 남은 마지막 기록은 멈추기 약 2분 전의 것이다(journal이 디스크에 쓰이기 전에 멈춤). 그 안에서는 1586 MHz 측정 동안 OI·OCP·PMIC `TEMP_IRQ`가 모두 0회였다. 마지막 2분 동안의 PMIC 상태는 모른다.
- 이번에도 워치독이 리셋하지 못했다. 사용자가 전원을 다시 넣었다(`androidboot.bootreason=coldboot`).

**해석 (가설)**
- 8코어가 높은 클럭에서 SIMD 곱셈-누산을 계속 돌리면, `vdd_cpu` 레일 전류가 BUCK1 보호 한계를 넘는다. ORT INT8은 경고 수준에서 버텼다. FP16 FMA를 꽉 채우는 NCNN과 마이크로벤치에서는 보호가 짧은 시간에 몰렸고, 전압이 처지면서 코어가 멈춘 것으로 본다.
- 보드가 멈춘 직접 원인(전압 강하, 워치독, PMIC 차단)은 로그가 끊겨 확인하지 못했다. `/sys/fs/pstore`에도 남은 것이 없었다.
- 이 보드는 전원 한계 때문에 8코어를 최고 클럭으로 오래 돌릴 수 없다. 열 한계(91 °C 트립)보다 먼저 걸린다.
- 두 번째 멈춤은 OCP가 잡지 못하는 짧은 전압 처짐이나 보드 입력 전원(어댑터)의 한계일 수 있다. 어느 쪽인지는 확인하지 못했다. 두 번 다 워치독 리셋이 되지 않은 것은 CPU만 멈춘 경우보다 전원 쪽 고장에 더 맞는다.

**대응 (보드에 실제로 바꾼 것)**
- `e850/run_benchmark.sh`가 모든 측정 동안 `/proc/interrupts`의 PMIC 카운터(`BUCK_OCP_IRQ`, `BUCK_OI_IRQ`, `TEMP_IRQ`)를 0.2 s마다 읽는다. 처음에는 OCP만 봤다. 두 번째 멈춤 뒤 경고(OI)와 PMIC 온도까지 넓혔다. 하나라도 늘면 그 측정을 끝내고 `exit 3`으로 세션을 멈춘다.
- 측정마다 OI·OCP 증가분은 `results/e850/bench/pmic.txt`에 남긴다. 2 s마다 온도, 주파수, `vdd_cpu` 전압, 카운터를 `<tag>.heartbeat.txt`에 쓰고 `sync`한다. 다시 멈춰도 직전 상태가 남는다.
- 8코어 측정은 `e850/cap_sweep.sh`(root)로 `scaling_max_freq`를 낮춘 상태에서만 한다. 처음에는 1742 MHz부터 내려가며 시험했다. 두 번째 멈춤 뒤에는 1300 MHz부터 올라가며 시험한다(1300, 1456). 이미지 사이에 20 s를 쉰다(`06_benchmark.py --cooldown`). 첫 PMIC 이벤트에서 멈추고, 깨끗했던 가장 높은 상한으로 10회를 잰다.
- 열 보호 설정은 건드리지 않는다. 상한과 `e850-sleep`은 끝나면 되돌리고, 재부팅하면 남지 않는다.

### 3.3 CPU 상한을 낮추면 메모리 클럭도 내려간다 (2026-12-13)

- 메모리 컨트롤러(MIF devfreq, governor `interactive`)는 CPU 클럭을 따라간다. CPU 상한 1300 MHz로 NCNN을 돌리는 동안 MIF는 1014 MHz였다. 상한 없이 쟀을 때는 거의 계속 1539 MHz였다(3장 `time_in_state`).
- 그래서 CPU 상한을 18 % 낮췄을 때(1586 → 1300 MHz) 이미지 1장 시간이 약 47 % 늘었다(5.42 → 7.95 s, 중앙값).
- root로 `/sys/class/devfreq/17000010.devfreq_mif/min_freq`에 1539000을 쓰면 `cur_freq`가 바로 1539 MHz가 된다. 원래 값은 421000이다.
- MIF는 CPU 전원(BUCK1)과 다른 레일이다. 그래서 CPU 상한을 낮게 두고 메모리 클럭만 올리면, CPU 전원 전류를 늘리지 않고 속도를 되찾는다.
- 같은 1300 MHz 상한의 워밍업 실행 비교:

| 메모리 클럭 | 합계 | UNet | VAE |
|---|---|---|---|
| 자동 (CPU를 따라감) | 7.78 s | 5.45 s | 1.79 s |
| 1539 MHz 고정 | 6.35 s | 4.60 s | 1.24 s |

- `e850/cap_sweep.sh`와 `e850/root_session.sh`는 `MIF_KHZ`가 주어지면 `min_freq`를 그 값으로 두고, 끝나면 원래 값으로 되돌린다.
- 부하 중 `vdd_cpu` 전압: 1300 MHz 0.806 V, 1456 MHz 0.856 V, 1586 MHz 0.906 V, 2002 MHz 1.0875 V.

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
