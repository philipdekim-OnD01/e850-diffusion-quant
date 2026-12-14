# 참고 자료와 선행연구

확인일 2026-12-12. 각 항목의 수치는 해당 출처가 보고한 값이다. 이 저장소에서 다시 측정하지 않았으며, 실행 조건(보드, RAM, 런타임, 클럭, 해상도, 스텝 수)이 서로 달라 이 연구의 E850 측정값과 같은 기준으로 비교할 수 없다.

## 1. 원본 프로젝트와 모델

| 자료 | 내용 |
|---|---|
| [ehky123/rp5-diffusion-quant](https://github.com/ehky123/rp5-diffusion-quant) (김태경) | SDXS-512를 ONNX로 바꾸고 INT8로 양자화해 Raspberry Pi 5(2 GB)의 CPU에서 실행. 보고값(4스레드, ORT 1.32, `--low-mem --no-arena`, 3회 중앙값): text encoder 0.07 s, UNet 2.27 s, VAE 2.40 s, 합계 4.75 s, peak RSS 707 MB. FP32 UNet 1,265 MB, mixed INT8 UNet 352 MB. CLIP(x86 서버): FP32 34.00, mixed INT8 33.97. 원본 README는 칩이 80 °C를 넘어 값이 잠정적이라고 적었다. LICENSE 파일 없음 |
| [IDKiro/sdxs-512-dreamshaper](https://huggingface.co/IDKiro/sdxs-512-dreamshaper) | SDXS-512(1-step 증류 모델, SD 1.5 계열 작은 UNet + Tiny AutoEncoder). 사용 커밋 `76f72026`. 라이선스 OpenRAIL++ |
| Song et al., "SDXS: Real-Time One-Step Latent Diffusion Models with Image Conditions", arXiv:2403.16627 (2024) | SDXS 모델의 원 논문 |

## 2. 비교 대상

### 2.1 Veizik ([veizik.com/edge](https://veizik.com/edge))

- 상용 엣지 생성형 AI 추론 엔진의 제품 소개 페이지다. 페이지 스스로 "자체 기기 측정값"이라고 밝히며, 측정 방법과 수치 형식은 공개하지 않는다. SDXS와 SD1.5 항목은 "Preview"로 표시되어 있다.
- SDXS-512(512×512, 1 step), Raspberry Pi 5(Cortex-A76 × 4, **8 GB**, NVMe):
  - 2.28 s(2.4 GHz 부스트), 2.9 s(1.8 GHz 워밍 상태)
  - peak RAM 1.14 GB
  - 품질 단계 5개(356~182 MB, PSNR 30.2~16.6 dB)
- Raspberry Pi Zero 2 W(Cortex-A53 × 4, 512 MB)에서 SDXS-512 end-to-end 74.9 s:
  - 단계별: text encoder 13.0 s, UNet 47.7 s, decoder 13.8 s, peak 약 247 MB
  - "provisional, development build"로 표시되어 있다
- 이 연구와의 차이: 자체 엔진과 자체 저비트 형식(공개되지 않음), 8 GB 보드, 부스트 클럭. 원본 프로젝트(ORT, 2 GB, 4.75 s)나 E850 측정과 같은 조건이 아니다.

### 2.2 OnnxStream ([vitoplantamura/OnnxStream](https://github.com/vitoplantamura/OnnxStream))

- C++로 쓴 경량 ONNX 추론 라이브러리이고 XNNPACK으로 가속한다. 라이선스는 GitHub에 "Other"로 표시된다.
- 목표는 메모리 최소화다. 가중치 공급자(`WeightsProvider`)를 추론 엔진과 분리해 가중치를 디스크에서 스트리밍한다.
- README의 보고:
  - SD 1.5 UNet 기준으로 ONNX Runtime보다 최대 55배 적은 메모리를 쓰고, 지연은 50~200% 늘어난다.
  - Raspberry Pi Zero 2(512 MB)에서 SD 1.5 이미지 한 장에 약 1.5시간(VAE decoder W8A8 정적 양자화).
  - SDXL 1.0과 SDXL Turbo도 RPI Zero 2(298 MB RAM)에서 실행한다.
- 이 연구와의 관계: 메모리를 우선하면 지연이 늘어나는 극단적 사례다. E850의 메모리 여유(약 2 GB)에서는 ORT 그대로도 INT8 구성이 들어간다.

### 2.3 Q-Diffusion ([Xiuyu-Li/q-diffusion](https://github.com/Xiuyu-Li/q-diffusion), ICCV 2023, MIT)

- Li et al., "Q-Diffusion: Quantizing Diffusion Models", arXiv:2302.04304.
- 확산 모델용 학습 없는 사후 양자화(PTQ) 방법이다. 두 가지 어려움을 지적한다:
  1. 타임스텝마다 노이즈 추정 네트워크의 출력 분포가 바뀐다.
  2. shortcut 계층의 활성값 분포가 쌍봉형이다.
- 해법은 timestep-aware calibration과 split shortcut quantization이다. W4A8에서도 FID 변화가 작다고 보고하며, 공개 체크포인트는 시뮬레이션(가짜 양자화)이다.
- 이 연구와의 관계: 원본 프로젝트의 `up_blocks.2` shortcut 문제와 `tools/split_shortcut.py`가 바로 Q-Diffusion의 split shortcut 문제이고 같은 해법이다. 원본의 INT4는 Q-Diffusion처럼 시뮬레이션이다(실제 INT4 연산 아님).

## 3. 소프트웨어와 하드웨어 문서

| 자료 | 쓰인 곳 |
|---|---|
| ONNX Runtime 1.32.0 (PyPI wheel), [Quantization 문서](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | 정적 QDQ, 동적 양자화, `session.qdqisint8allowed`, `mlas.disable_kleidiai` 세션 설정 |
| Arm KleidiAI (ORT MLAS에 통합된 Arm 커널 라이브러리) | Mac(SME)에서만 동적 INT8 MatMul이 정확해지는 원인(E850_PORTING_GUIDE.md 5장). 어떤 조건에서 쓰이는지는 ORT 소스가 아니라 실측으로 판단했다 |
| Arm Cortex-A55, Cortex-A76 Technical Reference Manual | A55/A76의 파이프라인과 명령어 확장 비교(RP5_VS_E850.md). E850 A55의 Dot Product 부재는 문서가 아니라 실행 시험(SIGILL)으로 확인했다 |
| Linux cpufreq, thermal sysfs 문서 | `rp5diff/sysmon.py`, `e850/monitor.py` |
