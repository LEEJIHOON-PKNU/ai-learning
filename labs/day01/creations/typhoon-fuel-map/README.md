# 서태평양 태풍 주유소 지도 & 가상 경로 강화 시뮬레이터 (2023–2025)

NOAA OISST v2.1 일별 해수면온도(SST)와 NOAA NCEI IBTrACS v04r01 실제 서태평양 태풍 83개를 결합하고, **NVIDIA GeForce RTX 5060 PyTorch GPU** 가속 물리 엔진·30,000-트랙 몬테카를로·딥러닝 모델(`FuelNet-Activity`, `FuelNet-DeltaV`) 및 100% 오프라인 독립 웹 애플리케이션을 구축한 프로젝트입니다.

## 포트폴리오 3줄 요약
- **내가 바꾼 것**: 2023–2025년 서태평양 1,096일 일별 SST와 83개 실제 태풍을 정렬하고, RTX 5060 GPU 물리·몬테카를로·CNN 모델 및 3개년 평행우주 가상 경로 시뮬레이터 웹 앱을 End-to-End로 구현했습니다.
- **확인한 근거**: RTX 5060에서 물리 커널 **13.62x**, 마스크 정규화 3만 트랙 몬테카를로 **81.45x** 가속을 측정했고, 2025 완전 홀드아웃에서 `FuelNet-Activity` **ROC-AUC 0.8923**(vs SST-only `0.6562`), `FuelNet-DeltaV` **MAE 10.21 kt / R² 0.5131**(vs Full Tabular `11.99 kt / 0.2912`, Persistence `15.22 kt`)을 검증했습니다.
- **한계와 다음 실험**: 현재는 해양 연료(SST) 중심 모델로 연직 바람시어·상층 발산 등 대기 변수가 제외되어 있어, 향후 ERA5 대기 재분석 채널을 추가한 멀티모달 2D-CNN 확장 실험이 필요합니다.

## 파일 구조
```text
typhoon-fuel-map/
├── index.html                        # 오프라인 독립 웹 앱 (Zero CDN)
├── styles.css                        # 다크 해양 텔레메트리 UI 스타일
├── app.js                            # 3탭 라이브 지도 · 가상 시뮬레이터 · AI 실험실 엔진
├── serve.py                          # 제로 의존성 로컬 HTTP 서버 (127.0.0.1:8765)
├── README.md                         # 프로젝트 요약 리포트
├── scripts/
│   ├── 01_extract_data.py            # Stage 1: OISST v2.1 추출 + IBTrACS 파싱
│   └── 02_gpu_analytics_and_ai.py    # Stage 2: GPU 물리 · 3만 트랙 MC · PyTorch AI · web_data 번들
├── data/
│   ├── raw/ibtracs.WP.list.v04r01.csv
│   └── processed/                    # SST .npy, mask .npy, meta.json, typhoons json/csv
├── outputs/
│   ├── 01_fuel_highway_2023_2025.png
│   ├── 02_fuel_vs_typhoons_timeline.png
│   ├── 03_monte_carlo_corridors.png
│   ├── 04_gpu_ai_evaluation.png
│   ├── fuelnet_activity.pt
│   ├── fuelnet_deltav.pt
│   └── gpu_experiment_metrics.json
└── web_data/
    ├── summary_data.json / .js       # 1.63 MB (일별·연간·월간·83개 태풍·MC·AI 지표)
    ├── grid_2023.js                  # 8.13 MB (0.5° SST + 1.0° AI uint8 base64)
    ├── grid_2024.js                  # 8.15 MB
    └── grid_2025.js                  # 8.13 MB
```

## 실행 및 재현 방법
```powershell
# 1) Stage 1: 데이터 추출 (classroom .venv 미수정)
uv run --with h5py --with numpy --with pandas C:\ocean-ai\work\creations\typhoon-fuel-map\scripts\01_extract_data.py

# 2) Stage 2: RTX 5060 GPU 물리·몬테카를로·AI 학습 및 web_data 생성
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\typhoon-fuel-map\scripts\02_gpu_analytics_and_ai.py

# 3) Stage 3: 웹 앱 로컬 실행 (또는 index.html 직접 더블클릭)
python C:\ocean-ai\work\creations\typhoon-fuel-map\serve.py --port 8765
# 브라우저에서 http://127.0.0.1:8765/ 접속
```

## 핵심 수치 요약

### 1. 2023–2025 연료 고속도로 vs 실제 태풍
| 연도 | 한반도 접근 ≥26.5°C | 한반도 접근 ≥28.0°C | 8월 연안 평균 SST | 28°C 최북단 위도 | 실제 태풍 (명명) | TY+STY (STY) | 한반도 영향 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 92일 | 58일 | 27.79°C | 37.88°N | 19 (17) | 12 (4) | 2 |
| 2024 | 108일 | 72일 | 29.12°C | 39.88°N | 29 (27) | 15 (6) | 6 |
| 2025 | 117일 | 83일 | 28.36°C | 39.63°N | 35 (29) | 16 (2) | 5 |

### 2. RTX 5060 GPU 가속 성능 (Peak VRAM 2.75 GB / 2,811 MB)
- 전체 큐브 물리 커널 `(1096, 200, 280)` (`fuel265/280/290` + Sobel `|∇SST|` + 3d/7d 냉각): CPU `811.95 ms` → GPU `59.61 ms` (**13.62x**)
- 30,000-트랙 마스크 정규화 `F.grid_sample` 몬테카를로: CPU `57.03 ms` → GPU `0.70 ms` (**81.45x**)

### 3. 30,000-트랙 몬테카를로 (대한해협 회랑, 6–10월)
- 2023년: 평균 `fuel265` `10.29 °C·d` · 제주 부근 `≥28.0°C` 유지 `16.8%`
- 2024년: 평균 `fuel265` `15.03 °C·d` · 제주 부근 `≥28.0°C` 유지 `39.0%`
- 2025년: 평균 `fuel265` `13.76 °C·d` · 제주 부근 `≥28.0°C` 유지 `38.0%`
- 주요 평행우주 사례: **`2023 KHANUN`** 동일 경로 누적연료 `29.72` (2023 실제) vs **`56.36`** (2024 가상, 약 1.9배) vs `38.97` (2025 가상) °C·day

### 4. PyTorch AI 모델 2025 완전 홀드아웃 검증
- **`FuelNet-Activity`** (해역 태풍 중심 양성, `≥5°N` 연중 무작위 해역 음성):
  - **FuelNet-Activity (GPU CNN)**: `ROC-AUC 0.8923`, `PR-AUC 0.6498`, `F1 0.6159`, `Brier 0.1263`
  - SST-only LogReg Baseline (`bw=+1.8476`): `ROC-AUC 0.6562`, `PR-AUC 0.2375`, `F1 0.1725`, `Brier 0.2301`
  - 1,096일 추론 물리 정합성: 1월 WNP 평균 `0.041`, 8월 WNP 평균 `0.323`, 8월 한반도 접근해역 평균 `0.490`
- **`FuelNet-DeltaV`** (24시간 강도 변화 `ΔV₂₄ₕ`, 2025년 태풍 단위 완전 분리):
  - **FuelNet-DeltaV (GPU CNN+Track)**: `MAE 10.21 kt`, `RMSE 14.06 kt`, `R² 0.5131`, `SignAcc 79.3%`
  - Full Tabular Ridge (9피처, CNN 제외): `MAE 11.99 kt`, `RMSE 16.96 kt`, `R² 0.2912`, `SignAcc 72.7%`
  - Simple Linear (풍속+SST+위도): `MAE 13.35 kt`, `RMSE 18.64 kt`, `R² 0.1440`, `SignAcc 70.8%`
  - Persistence (`ΔV=0`): `MAE 15.22 kt`, `RMSE 20.31 kt`, `R² -0.0162`, `SignAcc 44.2%`

## 과학적 한계 및 다음 실험
1. **해양 연료 ≠ 태풍 발생**: SST는 발달에 필요한 에너지 조건이며, 실제 발생과 급강화는 연직 바람시어·상층 발산·대기 건조역·아열대 고기압 지향류에 크게 좌우됩니다.
2. **가상 시뮬레이터 대리 모델**: 웹 브라우저의 실시간 풍속 추정은 `FuelNet-DeltaV`의 선형 대리 가중치와 육지 감쇠 휴리스틱을 사용합니다.
3. **다음 실험**: ERA5 대기 변수(200–850 hPa 시어, 700 hPa 상대습도, 해면기압) 및 OHC(해양열용량)를 추가해 급강화(RI) 예측 성능과 장기 다중 연도 일반화를 검증할 수 있습니다.
