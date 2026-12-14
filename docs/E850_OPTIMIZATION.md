# E850 양자화·메모리 최적화 (7단계: E00~E10)

## 1. 실험 목록

모두 10번 보드에서 같은 프롬프트·seed로, 최적 스레드 수(6단계 결과)에서 워밍업 1회 + 3회를 쟀다(`bash e850/run_benchmark.sh exp`). 바꾼 것 외에는 기준 설정(UNet mixed INT8 xup2sc, text encoder 동적 INT8, VAE FP32, `--low-mem --no-arena`)과 같다.

| 번호 | 실험 | 바꾼 것 | 태그 |
|---|---|---|---|
| E00 | FP32 전체 | UNet·text encoder·VAE 모두 FP32. 메모리 상한 2.4 GB + swap 1 GB를 건 `systemd-run --user --scope` 안에서만 실행 | `e850_E00_fp32` |
| E01 | 기존 mixed INT8 + FP32 | 기준 설정, 커널 프로파일 포함 | `e850_E01_mixed_xup2sc` |
| E02 | full INT8 UNet | 모든 Conv/MatMul INT8 | `e850_E02_full` |
| E03 | mixed INT8 shortcut 제외 효과 | shortcut을 FP32로 두지 않은 mixed, shortcut만 FP32로 둔 full | `e850_E03_mixed_noexcl`, `e850_E03_full_xup2sc` |
| E04 | split shortcut INT8 | shortcut 입력을 둘로 나눠 각자 scale (`tools/split_shortcut.py`) | `e850_E04_mixed_split`, `e850_E04_full_split` |
| E05 | text encoder 정밀도 | 동적 INT8 대신 FP32, FP16 | `e850_E05_te_fp32`, `e850_E05_te_fp16` |
| E06 | FP16 VAE decoder | VAE만 FP16 | `e850_E06_vae_fp16` |
| E07 | INT8 VAE decoder | VAE만 INT8 (VAE 입력 잠재 24개로 따로 calibration, MinMax, 채널별) | `e850_E07_vae_int8` |
| E08 | ORT 메모리 arena | arena 켬 (`--low-mem`만) | `e850_E08_arena_on` |
| E09 | low-memory 모드 | low-mem 끔: 세션을 단계마다 버리지 않음 (`--no-arena`만). ORT 기본값: low-mem 끔 + arena 켬 (옵션 없음) | `e850_E09_lowmem_off`, `e850_E09_ort_default` |
| E10 | 최적 스레드 수 적용 | 6단계에서 고른 스레드 수로 30회 | `e850_best_t<N>` |

- **INT8이 실제로 정수 연산인가**: `--profile`로 잰 E01, E02, E05(FP16), E06, E07의 ORT 프로파일을 `e850/kernel_check.py`로 분석했다. ORT가 그래프 최적화 뒤 실제로 실행한 연산 이름과 첫 입력의 자료형으로 시간을 나눈다.
- **FP16 저장과 FP16 연산의 구분**: FP16 모델의 Conv/MatMul 입력이 float16이면 FP16 연산, float이면 ORT가 Cast를 넣어 FP32로 계산한 것이다.
- **INT4**: 원본의 `--weight-bits 4`는 4비트 격자에 맞춘 가중치를 INT8로 저장·실행하는 시뮬레이션이다. ORT CPU에 합성곱용 INT4 커널이 없으므로 실제 INT4 연산은 실행하지 않았다(미측정).

## 2. 결과

<!-- RESULTS -->
