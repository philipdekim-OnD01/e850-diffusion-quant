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

## 문제 해결

- `ensurepip` 오류: setup.sh가 pip 없는 venv를 만든 뒤 `get-pip.py`로 pip를 넣는다. 보드에서 인터넷이 되어야 한다.
- `Killed`(메모리 부족): 다른 프로그램을 닫고, `--low-mem --no-arena`(run_text2image.sh 기본값)를 유지한다.
- 이미지가 Mac 결과와 다르다: 정상이다. 원인과 대책은 [docs/E850_PORTING_GUIDE.md](../docs/E850_PORTING_GUIDE.md) 5장.
