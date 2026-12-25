# 서태평양 태풍 주유소 지도 & 가상 경로 시뮬레이터 (2023–2025)

NOAA OISST v2.1 일별 해수면온도(SST, 1,096일)와 실제 서태평양 태풍 83개(IBTrACS v04r01)를 결합해, GPU 물리·몬테카를로 분석과 태풍 강도 예측 모델을 오프라인 웹 앱(`index.html`)으로 구축한 프로젝트입니다.

## 핵심 결과

### 1. RTX 5060 GPU 가속 성능 (최대 VRAM 2.75 GB / 2,811 MB)

| 연산 작업 | CPU | RTX 5060 GPU | 가속 배수 |
|---|---:|---:|---:|
| 전체 큐브 물리 커널 `(1096, 200, 280)` (`fuel265/280/290`, Sobel `\|∇SST\|`, 3d/7d 냉각) | 811.95 ms | 59.61 ms | **13.62x** |
| 30,000-트랙 마스크 정규화 `F.grid_sample` 몬테카를로 | 57.03 ms | 0.70 ms | **81.45x** |

### 2. PyTorch AI 모델 검증 (2025 완전 홀드아웃)

| 예측 과제 | 모델 | 주요 성능 지표 |
|---|---|---|
| 해역 태풍 활동성 분류 | **FuelNet-Activity (GPU CNN)** | **ROC-AUC 0.8923**, PR-AUC 0.6498, F1 0.6159, Brier 0.1263 |
| 해역 태풍 활동성 분류 | SST-only LogReg (`bw=+1.8476`) | ROC-AUC 0.6562, PR-AUC 0.2375, F1 0.1725, Brier 0.2301 |
| 24시간 강도 변화 (`ΔV₂₄ₕ`) | **FuelNet-DeltaV (GPU CNN+Track)** | **MAE 10.21 kt**, RMSE 14.06 kt, **R² 0.5131**, 부호 정확도 79.3% |
| 24시간 강도 변화 (`ΔV₂₄ₕ`) | Full Tabular Ridge (9피처) | MAE 11.99 kt, RMSE 16.96 kt, R² 0.2912, 부호 정확도 72.7% |
| 24시간 강도 변화 (`ΔV₂₄ₕ`) | Simple Linear (풍속+SST+위도) | MAE 13.35 kt, RMSE 18.64 kt, R² 0.1440, 부호 정확도 70.8% |
| 24시간 강도 변화 (`ΔV₂₄ₕ`) | Persistence (`ΔV=0`) | MAE 15.22 kt, RMSE 20.31 kt, R² -0.0162, 부호 정확도 44.2% |

- `FuelNet-Activity` 1,096일 추론 정합성: 1월 서태평양 평균 `0.041` → 8월 서태평양 `0.323` → 8월 한반도 접근해역 `0.490`

## 바로 실행하기

- **웹 앱 바로 보기**: `index.html`을 브라우저에서 직접 열거나 `serve.py`로 로컬 서버(`http://127.0.0.1:8765/`)를 띄워 확인합니다(외부 CDN 0개).
- **데이터 추출 및 GPU 학습 재현**:

```powershell
# 1) Stage 1: 데이터 추출 (classroom .venv 미수정)
uv run --with h5py --with numpy --with pandas C:\ocean-ai\work\creations\typhoon-fuel-map\scripts\01_extract_data.py

# 2) Stage 2: RTX 5060 GPU 물리·몬테카를로·AI 학습 및 web_data 생성
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\typhoon-fuel-map\scripts\02_gpu_analytics_and_ai.py

# 3) Stage 3: 웹 앱 로컬 실행 (또는 index.html 직접 더블클릭)
python C:\ocean-ai\work\creations\typhoon-fuel-map\serve.py --port 8765
```

## 2023–2025 해양 연료 및 몬테카를로 분석

| 연도 | 한반도 접근 ≥26.5°C | 한반도 접근 ≥28.0°C | 8월 연안 평균 SST | 28°C 최북단 위도 | 실제 태풍 (명명) | TY+STY (STY) | 한반도 영향 | 대한해협 MC 평균 `fuel265` | 제주 부근 ≥28°C 유지율 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2023** | 92일 | 58일 | 27.79°C | 37.88°N | 19 (17) | 12 (4) | 2 | 10.29 °C·d | 16.8% |
| **2024** | 108일 | 72일 | 29.12°C | 39.88°N | 29 (27) | 15 (6) | 6 | 15.03 °C·d | 39.0% |
| **2025** | 117일 | 83일 | 28.36°C | 39.63°N | 35 (29) | 16 (2) | 5 | 13.76 °C·d | 38.0% |

- **평행우주 경로 비교 (`2023 KHANUN` 동일 경로)**: 누적 해양 연료가 `29.72 °C·day`(2023 실제)에서 **`56.36 °C·day`**(2024 가상, 약 1.9배), `38.97 °C·day`(2025 가상)로 크게 달라집니다.

## 파일 구성

| 경로 | 설명 |
|---|---|
| `index.html`, `styles.css`, `app.js` | 오프라인 독립 웹 앱 (라이브 지도 · 가상 시뮬레이터 · AI 실험실 3탭) |
| `serve.py` | 외부 의존성 없는 로컬 HTTP 서버 (`127.0.0.1:8765`) |
| `scripts/01_extract_data.py` | OISST v2.1 추출 및 IBTrACS 태풍 경로 파싱 |
| `scripts/02_gpu_analytics_and_ai.py` | GPU 물리 연산, 3만 트랙 몬테카를로, PyTorch 모델 학습 및 `web_data/` 생성 |
| `web_data/` | 브라우저용 요약 지표(`summary_data.js`) 및 연도별 격자 번들(`grid_2023~2025.js`) |

## 한계 및 다음 실험

- **대기 변수 미포함**: 현재는 해양 연료(SST) 중심 모델이며, 실제 태풍 발생과 급강화를 좌우하는 연직 바람시어·상층 발산·대기 습도는 포함되지 않았습니다.
- **브라우저 대리 모델**: 웹 시뮬레이터의 실시간 풍속 추정은 `FuelNet-DeltaV`의 선형 대리 가중치와 육지 감쇠 휴리스틱을 사용합니다.
- **다음 실험**: ERA5 대기 재분석 채널(200–850 hPa 시어, 700 hPa 상대습도, 해면기압)과 해양열용량(OHC)을 결합한 멀티모달 2D-CNN 확장이 필요합니다.
