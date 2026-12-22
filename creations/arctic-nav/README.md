# ArcticNav-Busan — 해양수도 부산 · 2026 북극항로 AI 시범운항 & 수온·경제성 통합 플랫폼

**NOAA OISST v2.1 26년 실측 위성 데이터(2001–2026, 0.25°)**, **Course Dataset #2: NOAA/NSIDC G02202 V6 CDR(GCOM-W1/AMSR2 25km) 102일 이중 위성 교차검증**, **RTX 5060 GPU 3-모델 딥러닝 앙상블**, **3D 시공간 유빙회피 항로 최적화**, 그리고 **부산항 중심 북극항로 경제성(BEP)·항만서비스 3.0 파급효과**를 하나의 오프라인 단일 페이지 인터랙티브 웹 앱(`index.html`)으로 통합한 해양 AI PoC 프로젝트입니다.

---

## 시스템 아키텍처 (5-Stage Pipeline)

| 단계 | 스크립트 | 핵심 역할 | 주요 산출물 |
| :--- | :--- | :--- | :--- |
| **0** | `config.py` | 격자 좌표(`192×784` 항로 / `96×736` 북극 ML), 6대 병목 해협, 팬스타 아크로호 제원 정의 | 공통 상수 모듈 |
| **1** | `01_fetch_data.py` | NOAA PSL THREDDS OISST v2.1 (2001–2026 일별 해빙·수온 및 부산 근해 수온) 자동 수집 | `data/raw/*.nc` |
| **2** | `02_preprocess.py`<br>`02b_nsidc_crossval.py` | 누수 없는(Leak-Free) 분할(≤2022 학습 / 2023–24 검증 / 2025–26 테스트), BFS 해협 연결성 검증, **부산 vs 북극 수온 비교 분석**, **NOAA/NSIDC G02202 V6 CDR 102일 이중 위성 교차검증** | `data/processed/arctic_ml.npz`<br>`data/processed/routing_grid.npz`<br>`data/processed/dataset_meta.json`<br>`data/processed/sst_comparison.json`<br>`data/processed/nsidc_crossval.json` |
| **3** | `models.py`<br>`03_train_models.py` | **RTX 5060 GPU** AMP 학습: 3종 딥러닝(`ResUNet-SE`, `ConvGRU-UNet`, `Dual-ConvNeXt-UNet`) + 최적 가중 앙상블 + **SST Feature Ablation** + 불확실성 보정 | `outputs/eval_metrics.json`<br>`outputs/predictions_2026.npz` |
| **4** | `bep_model.py`<br>`04_route_and_bep.py` | 16-연결 구면 시공간 A* 유빙회피 항로(`Static` / `AI-Dynamic` / `Eco` / `Oracle`), 26년 무쇄빙 캘린더, **2026 적자 재현(-40억/-78억)·BEP·화물 시간가치·동아시아 5대 항만 경쟁력·부산항 2040 파급효과** | `outputs/routing_results.json`<br>`outputs/navigable_windows.json`<br>`outputs/bep_analysis.json` |
| **5** | `05_build_dashboard.py` | 위 산출물을 **외부 CDN 0개, 100% 오프라인 자립형 단일 페이지 인터랙티브 웹 앱(`index.html`)**으로 컴파일 | `index.html` |

---

## 실행 방법 (Windows PowerShell)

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

### 프론트엔드 단독 무결성 검증 (`--mock-test`)
실제 학습·라우팅 산출물 생성 전에도 HTML 용량, 오프라인 Zero-CDN 준수, JSON 구조, JS 문법 균형을 즉시 검증할 수 있습니다 (임시 파일 자동 삭제):

```powershell
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\creations\arctic-nav\05_build_dashboard.py --mock-test
```

---

## 인터랙티브 웹 앱 (`index.html`) 구성 및 사용 가이드

별도 웹 서버 없이 Chrome 또는 Edge에서 `C:\ocean-ai\work\creations\arctic-nav\index.html` 파일을 더블클릭(`file:///...`)하면 즉시 오프라인으로 실행됩니다. 상단 고정 내비게이션(`예상 항로 지도 · 수온 비교 · AI 예측 근거 · 부산항 경제성`) 또는 자연스러운 세로 스크롤로 전체 분석을 탐색할 수 있습니다.

- **단일 페이지 4개 핵심 섹션 (결론 중심 구성)**:
  1. **01 · 예상 항로 지도 (`#map`)**: 페이지 진입 즉시 노출되는 2026 시범운항 인터랙티브 해도. **출항(부산→유럽 8/22~) / 귀항(유럽→부산 9/20~)** 전환, **지나온 실항적(실선)**과 **앞으로 갈 AI 예상 우회 경로(애니메이션 점선·방향 화살표·`D+5/10/14` 마커)**, **기존 정적 항로의 `⚠ 유빙 조우` 핀**을 실시간 비교 (+ 상세 모달: 7~10월 출항일별 비교 & 불확실성/오차 레이어)
  2. **02 · 수온 비교 (`#sst`)**: 부산 앞바다 vs 북극 핵심 해역 26년 하계 수온 추세(해역 클릭 Solo 강조), 극지 증폭 배수(°C/10년), 2026 동서 수온 편차 (+ 상세 모달: **이중 위성 교차검증(NOAA OISST v2.1 vs NSIDC G02202 V6 CDR)** · 26년 무쇄빙 통항 캘린더 & 2030 추천 스케줄)
  3. **03 · AI 예측 근거 (`#ai`)**: 수온(SST) 결합 시 장기 예측 오차 절감 효과(Ablation)와 RTX 5060 3종 GPU 모델·앙상블 비교 (+ 상세 모달: 6대 병목 해협 히트맵 · 학습 곡선 · 불확실성 보정)
  4. **04 · 부산항 경제성 (`#bep`)**: 원클릭 3대 시나리오(`2026 실측 -40억` / `2030 목표 흑자` / `홍해 위기`), 선박 크기·복항 화물 비율·화물 티어 실시간 슬라이더, 동아시아 5대 항만 허브 경쟁력(`#1 부산항 신항`) 및 최종 결론 3줄 요약 (+ 상세 모달: 세부 비용·2D BEP 히트맵·2026–2040 부산항 파급효과)
