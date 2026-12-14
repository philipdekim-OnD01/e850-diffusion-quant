# Exynos 850에서 SDXS-512 이미지 생성하기

Mac(또는 PC)에서 모델을 변환·양자화하고, E850-96 보드에서는 ONNX Runtime CPU로 이미지만 만든다. 보드에는 torch가 필요 없다.

## 0. 준비물

- E850-96 보드: Debian 12 arm64, 인터넷 연결, ssh 접속(키 로그인 권장), 여유 RAM 1 GB 이상, 여유 디스크 3 GB 이상
- Mac 또는 Linux PC: Python 3.10~3.12, 디스크 10 GB 이상, RAM 16 GB 이상(FP32 UNet 변환에 약 4 GB를 쓴다)
- 이 저장소(브랜치 `feature/exynos850`)

```sh
git clone -b feature/exynos850 https://github.com/philipdekim-OnD01/e850-diffusion-quant.git
cd e850-diffusion-quant
```

## 1. Mac에서 모델 만들기 (한 번만, 약 5분 + 다운로드)

```sh
python3 -m venv ~/venvs/sdxs-pc
~/venvs/sdxs-pc/bin/pip install -r requirements-pc.txt
source ~/venvs/sdxs-pc/bin/activate
python 01_export_onnx.py --preset sdxs --out models/sdxs          # Hugging Face에서 모델을 받아 ONNX로
python 02_collect_calib.py --model-dir models/sdxs                 # 양자화용 실제 입력 32개
python 03_quantize.py --model-dir models/sdxs \
    --exclude-regex '^up_blocks\.2\.resnets\.\d+\.conv_shortcut' --tag int8-mixed-xup2sc   # UNet INT8 + FP32
python 03_quantize.py --model-dir models/sdxs --component text_encoder --mode dynamic      # text encoder 동적 INT8
```

만든 파일이 맞는지는 [docs/E850_PORTING_GUIDE.md](../docs/E850_PORTING_GUIDE.md) 4장의 크기·SHA256과 비교한다.

## 2. 보드 접속 정보 (비밀번호나 주소는 저장소에 넣지 않는다)

```sh
export E850_HOST=<보드 IP 주소>
export E850_USER=<보드 사용자 이름>
# 선택: export E850_PORT=22  E850_SSH_OPTS="-i ~/.ssh/내키"
ssh $E850_USER@$E850_HOST true && echo 접속됨
```

## 3. 보드 환경 설치 (한 번만, 약 2분)

Mac에서 실행하면 코드와 모델을 보드로 보내고 보드에서 설치한다.

```sh
bash e850/setup.sh
```
끝에 `runtime OK`가 나오면 된다. 보드에서는 `~/venvs/e850-sdxs`에 Python 가상환경이 생긴다.

## 4. 이미지 만들기

```sh
bash e850/run_text2image.sh "A futuristic semiconductor fabrication factory in Seoul"
```
- 결과: `results/e850/images/t2i_<날짜시각>_seed0.png`(Mac에서 실행하면 Mac으로 가져온다)
- 두 번째 인자는 seed다: `bash e850/run_text2image.sh "a cat" 7`
- 스레드 수: `THREADS=6 bash e850/run_text2image.sh "..."`
- 더 빠르고 FP32에 더 가까운 NCNN FP16: `ENGINE=ncnn bash e850/run_text2image.sh "..."`(4스레드, 메모리 약 1.8 GB). 상한 없는 클럭에서 NCNN 4스레드는 아직 재지 않았으니 PMIC 경고(`grep BUCK /proc/interrupts`)를 보며 쓴다. NCNN 8스레드는 CPU 상한을 건 `root_session.sh` 안에서만 쓴다(6.6절).
- 보드에서 직접 실행해도 된다(ssh로 들어가 `cd ~/e850-diffusion-quant` 후 같은 명령).

## 5. 파일

| 파일 | 하는 일 |
|---|---|
| `setup.sh` | venv + `requirements-e850.txt` 설치 + `check_runtime.py` |
| `deploy.sh` | Mac → 보드 복사(tar over ssh), `--run`, `--fetch` |
| `files.txt` | 보드에 보낼 모델 목록 |
| `run_text2image.sh` | 최종 구성으로 이미지 한 장 |
| `check_runtime.py` | ONNX Runtime 버전, provider, CPU 기능, text encoder 한 번 실행 |
| `detect_hardware.py` | 보드 하드웨어 실측 → `results/e850/metrics/system_info.json` |
| `isa_probe/isa_probe.c` | Dot Product, FP16, I8MM 등을 실제로 실행해 보는 시험(빌드는 파일 첫 줄) |
| `module_parity.py` | 두 플랫폼에 같은 입력을 넣어 모듈별 출력 비교 |

## 6. 보드에서 직접 실험하기

Mac 없이 보드에 ssh로 들어가 실험할 수 있다. 결과는 보드의 `results/e850/`에 쌓이고, 나중에 Mac에서 `bash e850/deploy.sh --fetch`로 가져온다.

```sh
ssh <사용자>@<보드 주소>
cd ~/e850-diffusion-quant
source ~/venvs/e850-sdxs/bin/activate
```

### 6.1 측정 전 점검 (성능 측정일 때만; 이미지 품질은 영향 없음)

```sh
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq     # 둘 다 2002000이어야 한다
systemctl is-active e850-sleep.service                            # 이 서비스가 있으면 inactive여야 한다
python -c 'from rp5diff.sysmon import cpu_temp_c; print(cpu_temp_c())'   # 시작 온도
pgrep -fa '06_benchmar[k]|07_evaluat[e]'                          # 다른 실험이 돌고 있지 않아야 한다
ps -eo pcpu,args --sort=-pcpu | head -5                           # 배경 부하
```
- 입력이 없으면 CPU를 최저 클럭으로 묶는 절전 서비스(`e850-sleep`)가 있는 보드에서는 측정 동안 멈춘다: `sudo systemctl stop e850-sleep.service`(끝나면 `start`). `run_benchmark.sh`는 CPU 상한이 내려가 있으면 측정하지 않고 멈춘다.
- 카메라 미리보기처럼 CPU를 쓰는 프로그램은 닫는다.
- 10번 보드는 4스레드 연속 부하에서도 CPU 온도가 85 °C 근처까지 올라 스로틀링이 걸렸다(2026-12-12 측정). 결과에는 그때의 주파수·온도가 함께 기록된다.

### 6.2 이미지 생성

```sh
bash e850/run_text2image.sh "a red bicycle in the snow" 0          # 최종 구성, 4스레드
THREADS=6 bash e850/run_text2image.sh "a red bicycle in the snow" 1
TE=text_encoder/model.onnx bash e850/run_text2image.sh "a red bicycle in the snow" 0   # FP32 text encoder
# 결과: results/e850/images/t2i_<날짜>_seed<N>.png, 같은 이름의 .txt(프롬프트와 설정), .log(단계별 시간)
# 구성을 직접 고를 때
python 05_generate.py --model-dir models/sdxs --threads 6 --low-mem --no-arena \
    --unet unet/model.int8-mixed-xup2sc.onnx --text-encoder text_encoder/model.onnx \
    --prompt "a red bicycle in the snow" --seed 0 --out results/e850/images/my.png
```

### 6.3 벤치마크

```sh
bash e850/run_benchmark.sh                  # 원본 Pi 명령 재현(4스레드, 3회), 약 2분
bash e850/run_benchmark.sh threads          # 1·2·4·6·8스레드 × 10회, 약 40분
bash e850/run_benchmark.sh best 6           # 6스레드 30회
BEST_T=6 bash e850/run_benchmark.sh exp     # E00~E09 양자화·메모리 실험, 약 40분
```
- 오래 걸리는 것은 ssh가 끊겨도 계속 돌게 띄운다: `nohup bash e850/run_benchmark.sh threads > results/e850/logs/threads.log 2>&1 &` 후 `tail -f results/e850/logs/threads.log`
- 한 가지 설정만 직접 잴 때(모니터 없이):
  ```sh
  taskset -c 0-7 python 06_benchmark.py --model-dir models/sdxs --out results/e850/bench --tag my_full_int8 \
      --threads 6 --low-mem --no-arena --unet unet/model.int8-full.onnx --text-encoder text_encoder/model.dyn-int8.onnx \
      --warmup 1 --runs 5 --save-image --profile        # --profile: 연산자별 시간 → <tag>.unet.layers.csv
  ```
  같은 프로세스를 모니터하려면 다른 창에서 `python e850/monitor.py --pid <PID> --out results/e850/bench/my_full_int8.monitor.csv`.
- 결과 정리: `python e850/analyze_results.py`(중앙값·표준편차·P95, 실사용 코어 수, 사용률로 가중한 주파수, 온도, 냉각 단계) → `results/e850/metrics/bench_summary.csv`, 스레드 확장성: `python e850/cpu_scaling.py`.
- INT8이 정수 커널로 돌았는지, FP16이 실제 FP16 연산인지: `--profile`로 잰 결과에 `python e850/kernel_check.py`(연산 종류별 시간 비율 → `results/e850/metrics/kernel_check.json`).
- 보드에 있는 모델: `ls models/sdxs/*/` (UNet: `model.int8-mixed-xup2sc`, `int8-full`, `int8-mixed`, `int8-full-xup2sc`, `int8-mixed-split`, `int8-full-split`, FP32 `model.onnx`; text encoder: `dyn-int8`, `fp16`, FP32; VAE: FP32, `fp16`, `int8-full`). FP32 UNet을 쓰는 전체 FP32 구성은 RAM이 모자랄 수 있으니 `run_benchmark.sh exp`처럼 메모리 한도 안에서 돌린다.

### 6.4 품질 평가용 이미지 (프롬프트 24개 × seed 2개)

```sh
python 07_evaluate.py --model-dir models/sdxs --seeds 2 --threads 6 --out results/e850/eval \
    --variants my-config=unet/model.int8-mixed-xup2sc.onnx#text_encoder/model.onnx
```
점수(CLIP, PSNR, SSIM, LPIPS)는 Mac에서 매긴다: `bash e850/deploy.sh --fetch` 후
`python e850/quality_metrics.py --ref results/e850/eval/fp32 --variants my-config=results/e850/eval/my-config`.

### 6.5 하드웨어 정보

```sh
python e850/detect_hardware.py              # → results/e850/metrics/system_info.json
e850/isa_probe/isa_probe                    # Dot Product, FP16, I8MM, BF16, SVE를 실제로 실행해 본다
bash e850/microbench/run.sh                 # 메모리 대역폭(STREAM), FP32·INT8 최대 처리량 → metrics/microbench.txt
```
`isa_probe`, `microbench/stream`, `microbench/peak`는 Mac의 Docker(arm64 gcc)에서 정적 빌드해 deploy.sh가 함께 보낸다(빌드 명령은 각 .c 파일 맨 위).

### 6.6 가장 빠른 구성: NCNN FP16 8코어와 CPU 전원 한계

E850의 A55에는 INT8 내적 명령이 없고 FP16 산술은 있다. 그래서 NCNN으로 FP16 계산을 하면 ONNX Runtime INT8보다 2.4배 빠르다.

**8코어 FP16을 최고 클럭으로 돌리면 안 된다.** 10번 보드는 CPU 전원(PMIC BUCK1)의 과전류 보호가 걸려 두 번 멈췄고, 두 번 다 전원을 다시 넣어야 했다([docs/E850_SYSTEM_INFO.md](../docs/E850_SYSTEM_INFO.md) 3.2절). 끝까지 안전하게 잰 가장 빠른 구성은 다음과 같다.
- 8스레드, CPU 상한 1456 MHz
- 메모리 클럭 1539 MHz 고정(3.3절)
- 이미지 사이 20초 휴식
- 이미지 1장 5.94 s(중앙값)

```sh
# Mac: NCNN 모델 만들기(한 번만)와 보드로 보내기
HF_HUB_OFFLINE=1 python e850/ncnn/export_ncnn.py --components vae unet text --out models/sdxs/ncnn
E850_FILES=e850/files-ncnn.txt bash e850/deploy.sh

# 보드: CPU 상한을 찾는 시험(낮은 상한부터 올린다; 끝나면 상한·메모리 클럭·e850-sleep을 되돌린다)
sudo systemd-run --collect --unit=e850-capsweep --setenv=SUDO_USER=$USER --setenv=MIF_KHZ=1539000 \
    bash $PWD/e850/cap_sweep.sh
# 보드: 정한 상한에서 아무 측정 스크립트나 돌리기(결과 이름에 _c1456_m1539가 붙는다)
sudo systemd-run --collect --unit=e850-session --setenv=SUDO_USER=$USER --setenv=CAP_KHZ=1456000 \
    --setenv=MIF_KHZ=1539000 bash $PWD/e850/root_session.sh e850/rest_session.sh
# 진행: tail -f results/e850/logs/cap-sweep.log  또는  results/e850/logs/root-session.log
# 멈추기: sudo systemctl stop e850-capsweep  (또는 e850-session)
```
- `sudo`는 비밀번호를 사람이 직접 친다. `systemd-run`으로 띄우는 이유는 `sudo … &`나 `sudo setsid -f`로 띄우면 ssh 터미널이 닫힐 때 함께 끝났기 때문이다.
- 모든 측정은 PMIC 이벤트를 0.2초마다 보고, 처음 생기면 바로 멈춘다(`exit 3`). 감시하는 이벤트는 과전류 경고 `BUCK_OI_IRQ`, 과전류 보호 `BUCK_OCP_IRQ`, PMIC 온도 `TEMP_IRQ`다.
- 2초마다 온도, 주파수, CPU 전압, 메모리 클럭, PMIC 카운터를 `results/e850/bench/<tag>.heartbeat.txt`에 쓰고 `sync`한다. 측정마다 경고 횟수는 `results/e850/bench/pmic.txt`에 남는다.
- 마지막 측정(프롬프트 이미지와 E00 FP32): `root_session.sh e850/final_session.sh`. E00은 사용자 systemd 버스로 메모리 한도 cgroup을 만드니, 도는 동안 보드에 ssh 로그인 하나를 열어 둔다. 한 설정만 다시 돌릴 때는 `ONLY='e850_E00_*' BEST_T=8 bash e850/run_benchmark.sh exp`처럼 태그 패턴을 준다.
- 한 설정만 잴 때: `NCNN_COOLDOWN=20 bash e850/run_benchmark.sh ncnn1 <tag> 8 10`. CPU 상한이 걸려 있지 않으면 위험하니, 위의 `root_session.sh` 안에서 돌린다.
- NCNN 품질 이미지: `E850_LOW_MEM=1 RUNNER=e850/ncnn/run.py bash e850/run_benchmark.sh quality e850-ncnn 8 "ncnn/unet.ncnn.param@ncnn/vae.ncnn.param#ncnn/text.ncnn.param"`. `E850_LOW_MEM=1`을 주면 단계마다 모델을 내린다. NCNN UNet 하나만 1.8 GB다.
- 리포트의 "워크로드별 성능과 CPU 사용률" 그림과 표는 `e850/workloads.py`가 결과 파일과 세션 로그에서 만든다. 멈추거나 중단된 측정도 로그에서 읽어 넣는다.

### 6.7 보고서 (Mac)

```sh
bash e850/deploy.sh --fetch                 # 보드 결과 가져오기
python e850/analyze_results.py && python e850/cpu_scaling.py && python e850/kernel_check.py
python e850/generate_report.py              # → results/e850/charts/*.png, results/e850/report/index.html
```

## 문제 해결

- `ensurepip` 오류: setup.sh가 pip 없는 venv를 만든 뒤 `get-pip.py`로 pip를 넣는다. 보드에서 인터넷이 되어야 한다.
- `Killed`(메모리 부족): 다른 프로그램을 닫고, `--low-mem --no-arena`(run_text2image.sh 기본값)를 유지한다.
- 8스레드 실행 중 보드가 응답하지 않는다(ping도 안 됨): CPU 전원 과전류일 가능성이 크다(6.6절). 워치독이 리셋하지 못하니 전원을 다시 넣는다. 다시 켠 뒤 `journalctl -b -1 -k | grep -c "BUCK\[1\]"`로 과전류 기록을 본다. 8코어 측정은 6.6절의 CPU 상한 안에서만 한다.
- 이미지가 Mac 결과와 다르다: 정상이다. 원인과 대책은 [docs/E850_PORTING_GUIDE.md](../docs/E850_PORTING_GUIDE.md) 5장.
