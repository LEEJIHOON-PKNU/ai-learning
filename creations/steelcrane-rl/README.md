# SteelCrane-IsaacRL

철강 공장 천장크레인이 20톤 강철 코일을 옮길 때, **공장 전력 피크(500kW)를 넘기지 않으면서 빠르게 이송하는 PPO 강화학습 제어기**를 기존 표준 제어기(LQR)와 비교한 프로젝트입니다. (2026 GPU 활용 고급캡스톤, 국립부경대학교)

![철강 공장 천장크레인 작업 환경 (NVIDIA Isaac Sim 6.3.0)](animations/factory_bay_isaac.png)

## 핵심 결과 (미학습 테스트 2,048회)

학습과 모델 선정에 쓰지 않은 2018년 11~12월 실측 공장 전력 기록으로 2,048회씩 시뮬레이션한 결과입니다.

| 지표 | 기존 LQR | 학습 전 초기 AI | **최종 강화학습 AI** |
|---|---:|---:|---:|
| 34초 안에 500kW 안 넘기고 완료 (전체) | 93.4% | 95.4% | **98.3%** |
| 같은 지표, 고부하 112회 (320kW 이상) | 8.9% | 39.3% | **71.4%** |
| 고부하 500kW 초과율 | 91.1% | 59.8% | **24.1%** |
| 평균 이송 시간 | 29.7초 | 28.7초 | **22.2초** |
| 이송 중 최대 흔들림 (평균) | 10.7° | 6.4° | **6.7°** |
| 34초 안에 이송 완료 (전체 / 고부하) | **100.0% / 100.0%** | 98.6% / 99.1% | 98.9% / 80.4% |
| 장애물 충돌 | 0회 | 4회 | **0회** |

- **피크 억제와 이송 속도 동시 개선**: 기존 LQR 대비 고부하 성공률을 **8.9% → 71.4%**로 높이면서, 평균 이송 시간을 **25.1% 단축(29.7초 → 22.2초)**하고 코일 흔들림을 **37.0% 줄였습니다(10.7° → 6.7°)**.

## 바로 실행하기

- **시연 화면 바로 보기**: 로컬에서 `index.html`을 열면 3D 좌우 비교 화면과 `isaac_video/`의 Isaac Sim 6.3.0 렌더링 영상을 바로 확인할 수 있습니다.
- **학습 및 평가 재현**: [UCI 데이터셋(#851)](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)에서 `Steel_industry_data.csv`를 받아 `data/raw/`에 넣은 뒤 실행합니다(CUDA GPU와 [PyTorch](https://pytorch.org/get-started/locally/) 필요).

```bash
pip install numpy pandas matplotlib pillow
python -X utf8 01_prepare_factory_data.py
python -X utf8 02_train_ppo_gpu.py --name seed42 --seed 42 --budget-s 3520 --eval-every-s 240
python -X utf8 03_evaluate_and_roi.py --ckpt outputs/train/seed42
python -X utf8 06_build_dashboard.py
```

2단계 미세조정, 모델 선정, Isaac Sim 6.3.0 영상 렌더링, 8GB GPU용 실행 명령은 [COMMANDS.md](COMMANDS.md)에 정리되어 있습니다.

## 이송 비교 (LQR vs 강화학습 AI)

### 1. 최대부하 385kW · 20톤 코일 (`t = 25.0초`)

기존 LQR은 초반 최대 출력 인양으로 **624kW(상한 초과)**를 찍고 아직 이동 중이지만, 강화학습 AI는 인양과 수평 이동을 부드럽게 겹쳐 **최고 497kW(상한 준수)**로 착지 직전에 도달합니다.

![NVIDIA Isaac Sim 6.3.0 LQR vs 강화학습 AI 비교](animations/isaac_sim_comparison.png)

![최대부하 385kW LQR vs PPO 3D 비교 애니메이션](animations/crane_lqr_vs_ppo_3d.gif)

### 2. 초고부하 420kW + 전기로 열기류 (21톤 코일)

가장 까다로운 스트레스 조건에서도 기존 LQR은 **671kW**까지 치솟지만, 강화학습 AI는 **최고 499kW**로 상한을 지키며 **33.3초** 안에 착지를 마칩니다([애니메이션 보기](animations/surge_lqr_vs_ppo_3d.gif)).

![초고부하 420kW 전기로 열기류 스트레스 비교 키프레임](animations/keyframe_surge_lqr_vs_ppo.png)

## 설계 방식 및 한계

```text
[실측 공장 전력 기록] --> [PyTorch GPU 병렬 시뮬레이터] --> [2단계 PPO 학습 (16.5억 스텝)] --> [정량 평가 & Isaac Sim 6.3 영상]
```

- **문제 정의**: 공장 기저 전력이 높은 시간대(320kW 이상)에 기존 LQR처럼 최대 출력으로 코일을 들면 91.1% 확률로 500kW 상한을 넘기고, 무조건 천천히 들면 34초 제한을 초과합니다.
- **역할 분담 (신경망 + LQR)**: 상위 신경망이 0.05초마다 ① 수평 속도 한도, ② 수평 출발 시점, ③ 인양 속도 3가지만 정하고, 하부 LQR이 흔들림 억제와 정밀 착지를 담당합니다. 기존 설비 제어기를 교체하지 않고 상위 소프트웨어로 얹기 쉬운 구조입니다.
- **2단계 GPU 학습 (RTX 6000 Ada, 총 16.5억 스텝)**: 65,536개 병렬 환경에서 1단계 기본 학습(0–9.9억 스텝, 약 59분) 후, 2단계에서 첫 500kW 초과 벌점과 400–450kW 구간을 집중 학습(9.9–16.5억 스텝, 약 40분)했습니다. 물리 학습은 PyTorch에서, 3D 시각 검증은 NVIDIA Isaac Sim 6.3.0에서 분리 수행했습니다.
- **전제와 한계**: 실측값은 광양 대우스틸 2018년 15분 단위 전력 기록뿐이며 크레인 제원·배치·500kW 상한은 시뮬레이션 가정입니다. 기저 전력이 440kW를 넘는 극한 구간에서는 물리적 여유 부족으로 34초 내 미완료 사례(고부하 112회 중 22회, LQR은 0회)가 남습니다.

![SteelCrane PPO 2단계 강화학습 진행 과정](animations/training_progress.png)

## 폴더 구성 및 데이터 출처

| 경로 | 설명 |
|---|---|
| `01_`–`06_` | 데이터 전처리, PPO 학습, 정량 평가, 렌더링 및 대시보드 생성 |
| `steel_crane_env.py`, `controllers.py` | PyTorch 크레인 물리 시뮬레이터, LQR 제어기 및 상위 신경망 |
| `isaac_scene.py`, `isaac_export/` | Isaac Sim 6.3.0용 철강 공장 3D 장면 및 크레인 모델 (OpenUSD, URDF) |
| `isaac_video/` | Isaac Sim 6.3.0으로 렌더링한 비교 동영상 (`index.html` 연동) |
| `animations/` | 공장 전경, 학습 곡선, LQR·AI 비교 이미지 및 3D 애니메이션 |

데이터 출처: 광양 대우스틸 2018년 전력 기록, V E, Shin, Cho (2021), [Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (15분 전력량을 kW로 변환).
