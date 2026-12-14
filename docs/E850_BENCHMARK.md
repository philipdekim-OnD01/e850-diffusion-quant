# E850 성능 측정 (6단계: CPU 스레드별 성능)

10번 보드(WinLink E850-96, Exynos 850)에서 SDXS-512 한 장 생성 시간을 스레드 수별로 잰 결과다. 모든 값은 보드에서 잰 실측값이며, 원자료는 `results/e850/bench/`(회차별 JSON, 0.5 s 간격 모니터 CSV, 배경 프로세스 목록), 요약은 `results/e850/metrics/bench_summary.{csv,json}`, `cpu_scaling.csv`에 있다.

## 1. 측정 조건

| 항목 | 내용 |
|---|---|
| 날짜 | 2026-12-12 16:02~ (보드 시각, UTC) |
| 모델 구성 | UNet `model.int8-mixed-xup2sc.onnx`, text encoder `model.dyn-int8.onnx`, VAE decoder FP32 (원본 Pi 명령과 같은 구성) |
| ORT 설정 | onnxruntime 1.32.0, CPUExecutionProvider, `--low-mem --no-arena`(단계마다 세션을 만들고 버림, 메모리 arena 끔), graph optimization `all` |
| 입력 | 프롬프트 "a photo of an astronaut riding a horse on mars", seed 0, 512×512, Euler 1 step, guidance 0 |
| 반복 | 스레드 실험: 워밍업 1회 + 10회. 최적 설정: 워밍업 1회 + 30회 |
| CPU 허용 | `taskset -c 0-7`. 이 보드의 systemd는 프로세스를 CPU0~6에 묶으므로 8스레드 실험을 위해 CPU7을 명시적으로 열었다 |
| 배경 | 5MP 카메라 미리보기(`e850-ov5647-desk.service`)와 절전 서비스(`e850-sleep.service`)를 사용자 승인 아래 멈춤. Xorg, mariadb 등은 그대로 |
| 열 조건 | 설정마다 CPU 온도가 62 °C 아래로 내려갈 때까지 기다린 뒤 시작(최대 600 s). 실내 온도 미측정. 보드의 발열 보호 설정은 바꾸지 않았다 |
| 안전장치 | 설정마다 `scaling_max_freq`가 최대치(2002 MHz)가 아니면 측정 중단 |

## 2. 지표

- **로딩 제외 시간**: text encoder + UNet + VAE 실행 시간의 합(`total_wo_load`). 원본 보고값(4.75 s)과 같은 정의.
- **로딩 포함 시간**: 모델 세션 생성부터 이미지까지.
- **통계**: 평균, 중앙값, 표본 표준편차, P95(최근접 순위, 정렬 후 round(0.95·(n−1))번째), 최소, 최대. 워밍업은 제외.
- **스레드와 코어의 구분**: "스레드"는 ORT `intra_op_num_threads` 설정값이다. "사용 코어"는 UNet 구간에서 프로세스 CPU 시간 ÷ 경과 시간의 평균이고, "50% 넘은 CPU"는 그 구간에 평균 사용률이 50%를 넘은 코어 수다.
- **작업 주파수**: 각 코어의 사용률로 가중한 클러스터 주파수. 쉬는 클러스터는 546 MHz에 머물러 단순 평균을 끌어내리므로 이렇게 계산한다.
- **스로틀링**: thermal-cpufreq 냉각 장치의 상태(0 = 제한 없음)의 최댓값.
- **속도 향상과 효율**: 1스레드 중앙값 ÷ N스레드 중앙값, 효율 = 속도 향상 ÷ N. Karp–Flatt 지표 e = (1/S − 1/N)/(1 − 1/N)는 순차로 남는 비율의 추정값이다.

## 3. 결과

<!-- RESULTS -->
