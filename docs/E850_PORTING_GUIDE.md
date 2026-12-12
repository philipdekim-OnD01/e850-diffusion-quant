# Raspberry Pi 5 → Exynos 850 포팅 가이드

이 문서는 원본 프로젝트(Raspberry Pi 5)의 코드를 분석하고, Exynos 850(E850-96)에서 같은 모델을 돌리기까지의 과정과 그 과정에서 찾은 플랫폼 차이를 기록한다. 하드웨어 실측값은 [E850_SYSTEM_INFO.md](E850_SYSTEM_INFO.md), 성능 측정은 [E850_BENCHMARK.md](E850_BENCHMARK.md)에 있다.

## 1. 저장소와 기준

| 항목 | 내용 |
|---|---|
| 원본 | https://github.com/ehky123/rp5-diffusion-quant (김태경 학생) |
| 기준 커밋 | `e5ff2096558e4d281b1d2a180bc8c1e42796a87a` (2026-12-09, 원본 `main`의 HEAD). 포크 시점 HEAD와 같아 차이 없음 |
| 포크 | `philipdekim-OnD01/e850-diffusion-quant`, 작업 브랜치 `feature/exynos850`. `upstream` 원격은 push URL을 `DISABLED`로 막아 원본에 push하지 않는다 |
| 원본 라이선스 | **LICENSE 파일 없음**(2026-12-12 확인). 법적으로는 저작자가 모든 권리를 갖는 상태다. 이 포크를 공개 배포하거나 재사용하려면 원저자의 허락이나 라이선스 지정이 필요하다 |
| 모델 | `IDKiro/sdxs-512-dreamshaper`, Hugging Face 커밋 `76f720262bb051da75666b22c902a78c8e16c763`, 라이선스 **OpenRAIL++**. 사용 제한 조항을 지키면 재배포할 수 있지만, 이 저장소에는 모델 파일을 넣지 않는다(`.gitignore`의 `models/`, `*.onnx`) |

## 2. 원본 코드 분석

### 2.1 파일별 역할과 실행 위치

| 파일 | 실행 위치 | 역할 | Pi 종속성 | E850 |
|---|---|---|---|---|
| `01_export_onnx.py` | PC | diffusers → 고정 크기 ONNX(text encoder, UNet, VAE), `meta.json` | 없음 | 수정 없음 |
| `02_collect_calib.py` | PC | 실제 UNet 입력을 calibration 데이터로 저장 | 없음 | 수정 없음 |
| `03_quantize.py` | PC | 정적/동적 INT8, mixed 프리셋, W4A8 시뮬레이션 | 없음 | 수정 없음. 단 SQNR 점검은 PC에서 돌므로 **PC의 커널 경로 기준** 값이다(5장) |
| `04_sensitivity.py` | PC | 그룹별 민감도 | 없음 | 수정 없음 |
| `05_generate.py` | Pi, PC | 텍스트 → 이미지 | 없음(콘솔 메시지만 영어) | 수정 없음 |
| `06_benchmark.py` | Pi | 단계별 시간, peak RSS, 온도, 스로틀링 | `rp5diff/sysmon.py`를 통해 간접 의존 | 수정 없음(`sysmon.py`만 고침) |
| `07_evaluate.py` | PC | PSNR, CLIP, 비교 격자 | 없음 | 수정 없음. 이미 있는 이미지는 건너뛰므로 E850 이미지를 받아 그대로 평가한다 |
| `08_make_video.py`, `12_video_style.py` | Pi, PC | 영상 | 없음 | 이번 범위 밖 |
| `09_analyze_layers.py` | PC, Pi | 계층별 시간 × MAC | 없음(`onnx`, `scipy` 필요) | PC에서 실행 |
| `10_mem_sweep.py` | Pi | cgroup 메모리 제한 실험 | `/boot/firmware/cmdline.txt` 안내, sudo, cgroup v2 메모리 컨트롤러 | 시험하지 않음. E850의 커널 명령줄은 boot 이미지에 고정되어 있어 Pi 방식으로 바꿀 수 없다 |
| `11_export_controlnet.py` | PC | ControlNet export | 없음 | 이번 범위 밖 |
| `app.py` | Pi | Gradio 데모 | 없음 | 시험하지 않음 |
| `rp5diff/pipeline.py` | 공통 | ONNX Runtime 파이프라인 | 없음 | 수정 없음 |
| `rp5diff/sysmon.py` | 공통 | RSS, 온도, 주파수, 스로틀링 | **있음**: `thermal_zone0`, `cpu0` 주파수, `vcgencmd get_throttled` | E850 경로 추가(2.3) |
| `rp5diff/quant_utils.py`, `graph_utils.py` | PC | 양자화, 계층 분류 | 없음 | 수정 없음 |
| `rp5diff/schedulers.py`, `imageprep.py`, `profiling.py` | 공통 | NumPy 샘플러, 윤곽선, ORT 프로파일 파싱 | 없음 | 수정 없음 |
| `bundle/pi_*.sh` | Pi | 2 GB Pi용 래퍼, 측정 스크립트 | **있음**: `vcgencmd measure_temp/get_throttled`, `--threads 4` | 그대로 두고 E850용은 `e850/`에 따로 만든다 |
| `tools/`, `tests/` | PC | shortcut 분할, 분석, parity 시험 | 없음 | 수정 없음 |

### 2.2 확인 항목

| 항목 | 결과 |
|---|---|
| `vcgencmd` 의존 | `rp5diff/sysmon.py`의 `throttled()`, `bundle/` 스크립트. 없는 환경에서는 `None`을 돌려주게 되어 있어 E850에서도 죽지는 않는다 |
| Pi 전용 온도 측정 | `thermal_zone0` 고정. E850의 zone0은 `LITTLE0`이라 값은 나오지만 두 번째 클러스터(`LITTLE1`)를 놓친다 |
| CPU 주파수 | `cpu0`만 읽는다. E850은 클러스터가 둘(`policy0`, `policy4`)이다 |
| 메모리 측정 | `psutil` RSS, `getrusage` peak, 50 ms(벤치마크는 20 ms) 간격 RSS 샘플러. 플랫폼 중립 |
| ONNX Runtime 버전 | 원본 README: Pi에서 1.32. E850, Mac 모두 1.32.0으로 맞췄다 |
| ARM64 지원 | PyPI의 `onnxruntime` aarch64 cp311 wheel이 설치된다 |
| INT8 연산자 | UNet: 정적 QDQ(s8 활성값, s8 가중치)를 `session.qdqisint8allowed=1`로 정수 커널(QLinearConv 등)에 융합. text encoder: 동적 양자화(`DynamicQuantizeLinear` u8 + `MatMulInteger`) |
| 하드코딩 경로 | 절대 경로 없음. 기본값 `models/sdxs`, `results/` 같은 상대 경로뿐 |
| ARM 최적화 옵션 | `intra_op_num_threads`, `inter_op_num_threads=1`, 순차 실행, 메모리 arena on/off, 그래프 최적화 단계. 스레드 affinity 설정은 없다 |

### 2.3 E850 지원을 위해 바꾼 원본 코드

`rp5diff/sysmon.py` 하나만 고쳤다. Pi 동작은 바뀌지 않는다(Pi에는 CPU 온도 영역이 `cpu-thermal` 하나뿐이고 `vcgencmd`가 있다).
- `cpu_temp_c()`: 형식이 cpu, little, big, mid인 thermal zone 중 가장 높은 온도. 없으면 예전처럼 `thermal_zone0`.
- `throttled()`: `vcgencmd`가 없으면 `cpufreq_cooling()`을 쓴다. `thermal-cpufreq-*` 냉각 장치의 부팅 이후 전이 횟수(`stats/total_trans`)와 현재 단계가 모두 0이면 `0x0`(Pi의 "부팅 이후 스로틀링 없음"과 같은 뜻), 아니면 `trans=…, state=…`.

## 3. 개발 환경

### 3.1 Mac (변환, 양자화, 평가)

```sh
python3.12 -m venv ~/venvs/sdxs-pc
~/venvs/sdxs-pc/bin/pip install -r requirements-pc.txt
```
설치된 버전: torch 2.15.0, diffusers 0.43.0, transformers 5.27.1, onnx 1.23.2, onnxruntime 1.32.0, onnxscript 0.7.2, numpy 2.5.5.

### 3.2 E850 (추론, 측정)

Debian 12의 Python 3.11에는 `ensurepip`가 없어(python3-venv 패키지 미설치) `python3 -m venv`가 pip 없이 만들어진다. sudo로 시스템 패키지를 깔지 않으려고 `e850/setup.sh`는 pip 없는 venv를 만든 뒤 PyPA의 `get-pip.py`로 pip를 넣는다.

```sh
bash e850/setup.sh     # ~/venvs/e850-sdxs, e850/requirements-e850.txt, 끝에 e850/check_runtime.py
```
검증 결과(2026-12-12): Python 3.11.2, onnxruntime 1.32.0, numpy 2.4.6, tokenizers 0.23.3, pillow 13.0.0, psutil 7.2.2. provider는 `AzureExecutionProvider`, `CPUExecutionProvider`.

### 3.3 Mac → E850 배포

보드에 rsync가 없어서 `e850/deploy.sh`는 tar를 ssh로 보낸다. 코드는 매번 보내고, 모델은 `e850/files.txt`에 있는 파일 중 보드의 같은 경로에 크기가 같은 파일이 없는 것만 보낸다. 접속 정보는 환경변수로만 받는다.

```sh
export E850_HOST=<보드 주소> E850_USER=<사용자>   # 선택: E850_PORT, E850_SSH_OPTS, E850_DIR
bash e850/deploy.sh                # 코드 + 모델
bash e850/deploy.sh --fetch        # 보드 results/e850 → Mac
```
`e850/setup.sh`, `run_text2image.sh`, `run_benchmark.sh`는 Mac에서 실행하면 deploy.sh를 거쳐 보드에서 돈다.

## 4. 모델 변환과 양자화 (Mac)

```sh
python 01_export_onnx.py --preset sdxs --out models/sdxs
python 02_collect_calib.py --model-dir models/sdxs
python 03_quantize.py --model-dir models/sdxs --exclude-regex '^up_blocks\.2\.resnets\.\d+\.conv_shortcut' --tag int8-mixed-xup2sc
python 03_quantize.py --model-dir models/sdxs --component text_encoder --mode dynamic
```

| 파일 | 크기 | SHA256 | 비고 |
|---|---|---|---|
| `unet/model.onnx` (FP32) | 1264.6 MB | `ea35f6b3…7875` | ORT와 torch 출력 차이 최대 2.11e-5. 원본 보고 1,265 MB와 같다 |
| `unet/model.int8-mixed-xup2sc.onnx` | 351.6 MB | `7e60c74d…3e5d` | FP32 대비 SQNR 25.37 dB, cos 0.99855(Mac에서 측정). 원본 보고 352 MB |
| `text_encoder/model.onnx` (FP32) | 493.6 MB | `f19a2c72…c509` | |
| `text_encoder/model.dyn-int8.onnx` | 237.9 MB | `4717c1a1…de13` | Mac에서 SQNR 18.24 dB, cos 0.99251로 보고되지만 **E850에서는 cos 0.896**(5장) |
| `vae_decoder/model.onnx` (FP32, Tiny AE) | 5.1 MB | `c4c5ae6b…585c` | sdxs 파이프라인의 VAE는 이미 Tiny AutoEncoder다 |

- 전체 해시: [`results/e850/metrics/model_sha256_mac.txt`](../results/e850/metrics/model_sha256_mac.txt). 보드에 보낸 파일의 `sha256sum`이 모두 같음을 확인했다.
- calibration: `prompts/calib.txt`의 32개 프롬프트, seed 1000+i, UNet 입력 32개.
- 원본 연구자가 쓴 모델 파일이나 해시가 공개되어 있지 않아 "같은 파일"인지는 비교할 수 없다. 크기와 SQNR이 원본 보고값과 같은 수준이다.

## 5. 첫 이미지와 플랫폼 간 수치 차이

### 5.1 첫 이미지

```sh
bash e850/run_text2image.sh "a photo of an astronaut riding a horse on mars" 0
```

| 단계 | 시간 (4스레드, `--low-mem --no-arena`) |
|---|---|
| text encoder (동적 INT8) | 0.43 s |
| UNet (mixed INT8, 1 step) | 12.17 s |
| VAE decoder (FP32) | 8.62 s |
| 합계(로딩 제외) | 21.22 s |
| 모델 로딩 | 6.45 s |
| peak RSS | 802 MB |

5MP 카메라 미리보기가 CPU 한 개 가까이를 쓰는 상태에서 잰 기능 확인용 값이다. 정식 측정은 [E850_BENCHMARK.md](E850_BENCHMARK.md)에 있다. 이미지는 512×512, NaN 없음, 화소 평균 76.4, 표준편차 59.1이고 프롬프트 내용이 맞게 그려졌다.

### 5.2 E850 이미지가 Mac 이미지와 다르다

같은 모델 파일, 같은 seed, 같은 ORT 버전인데 E850 INT8 이미지와 Mac INT8 이미지의 PSNR이 12.5 dB였다. 구도부터 달랐다. `e850/module_parity.py`로 Mac에서 각 모듈의 입력과 출력을 저장한 뒤, E850에서 **Mac의 입력을 그대로 넣어** 모듈별로 비교했다.

| 모듈 (같은 입력) | E850 출력 vs Mac 출력 |
|---|---|
| 토큰, 초기 노이즈 | 비트 단위로 같음 |
| text encoder, 동적 INT8 | **cos 0.903**, 상대 L2 오차 0.44 |
| UNet, mixed INT8 | cos 0.9989 |
| VAE decoder, FP32 | 최대 차이 1/255 |

FP32 출력을 기준으로 보면:

| 모듈 | Mac | E850 |
|---|---|---|
| text encoder FP32 (두 플랫폼끼리) | cos 1.00000 | (같음) |
| text encoder 동적 INT8 vs FP32 | cos 0.99511 | **cos 0.89644** (토큰별 최저 0.705, BOS 토큰만 1.0) |
| UNet mixed INT8 vs FP32 | SQNR 26.82 dB | SQNR 26.41 dB |

UNet은 두 플랫폼 모두 정상이고, 문제는 동적 INT8 text encoder 하나다.

### 5.3 원인: ORT가 고르는 동적 INT8 커널이 CPU 기능에 따라 다르다

| 시험 | 결과 | 해석 |
|---|---|---|
| `MatMulInteger` 단일 연산(u8×s8, u8×u8, K=768)의 결과를 numpy 정수 결과와 비교 | Mac, E850 모두 **정확히 일치** | 정수 GEMM 커널 자체는 정확하다 |
| 그래프 최적화를 끄고(disable/basic) text encoder 실행 | Mac, E850 모두 cos 0.8969 | 그래프에 적힌 대로(활성값을 텐서 전체에 scale 하나로 u8 양자화) 계산하면 원래 이 정도다 |
| 최적화 extended/all | Mac 0.9951, E850 0.8964 | Mac에서만 융합 연산(`DynamicQuantizeMatMul`)이 다른 커널을 탄다 |
| Mac에서 `mlas.disable_kleidiai=1` | 0.8965 | Mac의 좋은 결과는 KleidiAI 커널 덕분이다 |
| Docker linux/arm64(Dot Product, I8MM 있음, SME 없음) | 켜도 꺼도 0.8964 | ORT 1.32에서 이 KleidiAI 경로는 SME가 있을 때만 쓰인다(실측 범위의 결론) |
| 가중치 u8로 양자화 | Mac 0.897, E850 0.898 | u8×u8은 Mac에서도 KleidiAI 경로를 타지 않는다 |
| `reduce_range`(7비트 가중치) | Mac 0.982, E850 0.894 | 16비트 중간값 포화 문제가 아니다 |

해석:
- CLIP text encoder는 BOS 토큰의 활성값이 다른 토큰보다 훨씬 크다. 텐서 단위로 scale 하나를 정하면 나머지 토큰의 해상도가 무너진다. 토큰별 cos가 BOS만 1.0이고 나머지가 0.7~0.94인 것과 맞는다.
- SME가 있는 Mac(macOS, ORT 1.32)에서는 융합된 동적 INT8 MatMul이 KleidiAI 커널로 가고, 이 커널은 활성값을 행(토큰) 단위로 양자화하는 것으로 보인다(ORT 소스로 확인하지 않은 가설). 그래서 같은 모델이 Mac에서는 좋게, E850에서는 나쁘게 나온다.
- **Raspberry Pi 5(Cortex-A76)도 SME가 없으므로 E850과 같은 경로를 탔을 가능성이 크다.** Pi에서 직접 확인하지 않았으므로 가설로 남긴다. 원본의 품질 평가(CLIP 33.97)는 x86 서버에서 UNet만 바꿔 잰 값이라 이 문제와 무관하다.
- `03_quantize.py`가 출력하는 SQNR은 양자화를 실행한 PC의 커널 경로 기준이다. 대상 보드의 품질로 쓰면 안 된다.

### 5.4 대응

text encoder는 전체 시간의 2% 정도(0.43 s / 21 s)이므로 E850에서는 FP32 text encoder가 가장 단순한 해결책이다. 시간, 메모리, 이미지 품질의 실측 비교는 [E850_OPTIMIZATION.md](E850_OPTIMIZATION.md)의 E05에 있다.

## 6. 원본 코드와 새 코드의 구분, AI 도구 사용 기록

| 구분 | 파일 |
|---|---|
| 원본(김태경) 그대로 | `01`~`12`번 스크립트, `app.py`, `rp5diff/`(아래 한 파일 제외), `bundle/`, `tools/`, `tests/`, `prompts/`, `PLAN.md`, `requirements-*.txt` |
| 원본을 고침 | `rp5diff/sysmon.py`(E850 온도, 스로틀링), `README.md`(E850 절 추가), `.gitignore` |
| 새로 씀 | `e850/` 전체, `docs/E850_*.md`, `docs/RP5_VS_E850.md`, `docs/REFERENCES.md`, `results/e850/` |

새 코드와 문서는 Claude Code(Anthropic, 모델 Claude Opus 5.5)가 사용자의 지시에 따라 작성하고, 보드와 Mac에서 직접 실행해 확인했다. 실험 결정과 측정은 같은 세션에서 이루어졌고, 실행 기록은 `results/e850/logs/`에 남긴다.
