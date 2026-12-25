# ArcticNav-Busan — 북극항로 AI 경로 예측 및 부산항 경제성 시뮬레이터

26년치 위성 해빙·수온 데이터(NOAA OISST v2.1, 2001–2026)로 북극항로 해빙 변화를 예측하고, 동적 유빙 회피 항로와 부산항 손익분기점(BEP)을 오프라인 단일 웹 앱(`index.html`)으로 통합한 프로젝트입니다.

## 핵심 결과

### 1. 해빙 예측 및 이중 위성 검증 (RTX 5060 · 2025 미학습 테스트셋)

| 평가 항목 | 비교 기준 | 결과 |
|---|---|---|
| +14일 해빙 예측 오차 (RMSE) | 출항일 지속성(`0.1702`) vs 3종 딥러닝 앙상블(`0.1196`) | 오차 **29.7% 절감** |
| 수온(SST) 결합 효과 (Ablation) | 해빙 단독(`0.1008`) vs 해빙+수온(`0.0878`) | +14일 RMSE **12.85% 절감** |
| 이중 위성 교차검증 (102일) | NOAA OISST v2.1 vs NSIDC G02202 V6 CDR (25km) | 상관계수 **r = 0.948**, 개방 일치율 **97.4%** |

### 2. 2026 시범운항 경로 및 부산항 경제성

| 구분 | 정적 항로 (`Static`) | AI 동적 우회 (`AI-Dynamic`) | 비고 |
|---|---:|---:|---|
| 왕복 운항 일수 | 40.1일 | **38.0일** | 유빙 우회로 **2.1일 단축** |
| 최대 조우 해빙 농도 | 75.0% | **0.0%** | 유빙 조우 구간 회피 |
| 연료 소모량 / CO2 | 2,162.3t / 6,857.2t | **2,091.2t / 6,628.9t** | 연료 **71.1t 절감** |

- **부산항 손익분기점(BEP)**: 2026 시범운항 적자(`-40억` / `-78억`) 원인을 소형선(2,700 TEU)·복항 화물 부족으로 재현하고, 선박 크기·복항 화물 비율·화물 단가별 흑자 전환 조건을 계산합니다.
- **동아시아 5대 항만 경쟁력**: 수에즈 대비 거리 절감(**30.7%**)과 환적 비용·피더망을 합산한 허브 평가에서 **부산항 신항이 종합 1위(94.3점)**를 기록했습니다.

## 바로 실행하기

- **대시보드 바로 보기**: 별도 서버나 인터넷 연결 없이 브라우저에서 `index.html`을 열면 바로 작동합니다(외부 CDN 0개).
- **전체 파이프라인 재현 (Windows PowerShell)**:

```powershell
# 1. NOAA OISST v2.1 26년치 위성 데이터 수집
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\01_fetch_data.py

# 2. 전처리, 해협 연결성 검증 및 부산 vs 북극 수온 비교 분석
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\02_preprocess.py

# 3. RTX 5060 GPU 3-모델 딥러닝 학습, 앙상블 평가 및 SST Ablation
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\03_train_models.py

# 4. 2026 시범운항 동적 유빙회피 항로, 26년 통항 캘린더 및 부산항 경제성/BEP 분석
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\04_route_and_bep.py

# 5. 최종 오프라인 단일 페이지 인터랙티브 웹 앱(index.html) 빌드
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\05_build_dashboard.py
```

산출물 생성 전 프론트엔드 단독 무결성 검증(용량, Zero-CDN, JSON·JS 문법)은 아래 명령으로 실행합니다.

```powershell
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\05_build_dashboard.py --mock-test
```

## 파이프라인 및 파일 구조

| 단계 | 파일 | 역할 | 주요 산출물 |
|---|---|---|---|
| **0** | `config.py` | 격자(`192×784` 항로 / `96×736` 북극 ML), 6대 병목 해협, 선박 제원 정의 | 공통 상수 모듈 |
| **1** | `01_fetch_data.py` | NOAA OISST v2.1 (2001–2026 일별 해빙·수온) 자동 수집 | `data/raw/*.nc` |
| **2** | `02_preprocess.py`, `02b_nsidc_crossval.py` | 연도별 분할(≤2022 학습 / 2023–24 검증 / 2025–26 테스트), 부산·북극 수온 비교, NSIDC 102일 교차검증 | `data/processed/*.npz`, `*.json` |
| **3** | `models.py`, `03_train_models.py` | `ResUNet-SE`, `ConvGRU-UNet`, `Dual-ConvNeXt-UNet` 학습, 가중 앙상블, SST Ablation | `outputs/eval_metrics.json`, `predictions_2026.npz` |
| **4** | `bep_model.py`, `04_route_and_bep.py` | 시공간 A* 항로(`Static` / `AI-Dynamic` / `Eco` / `Oracle`), 26년 통항 캘린더, BEP·항만 경쟁력 계산 | `outputs/routing_results.json`, `bep_analysis.json` |
| **5** | `05_build_dashboard.py` | 분석 산출물을 단일 오프라인 웹 앱으로 번들링 | `index.html` |

## 웹 앱(`index.html`) 화면 구성

1. **예상 항로 지도 (`#map`)**: 2026 출항(8/22~)·귀항(9/20~) 실항적과 AI 우회 경로(`D+5/10/14`), 정적 항로의 유빙 조우 지점 비교
2. **수온 비교 (`#sst`)**: 부산 앞바다 vs 북극 해역 26년 하계 수온 추세, 이중 위성 검증, 26년 무쇄빙 통항 캘린더
3. **AI 예측 근거 (`#ai`)**: 수온 결합 시 장기 오차 절감 효과(Ablation), 3종 GPU 모델·앙상블 성능, 6대 병목 해협별 오차
4. **부산항 경제성 (`#bep`)**: 3대 시나리오(`2026 실측 -40억` / `2030 목표 흑자` / `홍해 위기`) 슬라이더, 5대 항만 비교, 2040 파급효과
