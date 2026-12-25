# AI 학습 및 프로젝트 저장소

해양 위성 데이터 분석, 강화학습 제어, 신경망 구조 비교 프로젝트를 구현하고 실험 이력을 기록한 저장소입니다.

## 구현된 프로젝트

| 프로젝트 | 한 줄 요약 | 핵심 결과 | 바로 가기 |
|---|---|---|---|
| **[SteelCrane-IsaacRL](creations/steelcrane-rl)** | 철강 공장 500kW 피크 전력을 지키는 천장크레인 강화학습 제어기 | 고부하 성공률 **8.9% → 71.4%**, 평균 이송 **29.7초 → 22.2초** | [문서](creations/steelcrane-rl/README.md) · `index.html` |
| **[ArcticNav-Busan](creations/arctic-nav)** | 26년 위성 해빙·수온 기반 북극항로 AI 우회 경로 및 부산항 경제성 분석 | +14일 예측 오차 **29.7% 절감**, 시범운항 왕복 **2.1일 단축** | [문서](creations/arctic-nav/README.md) · `index.html` |
| **[태풍 주유소 지도](labs/day01/creations/typhoon-fuel-map)** | 서태평양 해수면온도(SST)와 실제 태풍 83개 기반 GPU 몬테카를로·강도 예측 | 3만 트랙 MC **81.45x 가속**, 활동성 **ROC-AUC 0.8923**, 강도 **MAE 10.21 kt** | [문서](labs/day01/creations/typhoon-fuel-map/README.md) · `index.html` |
| **[물고기 뇌 대결](creations/fish-brains)** | 같은 수조·PPO 조건에서 신경망 5종(GPT·RetNet·Mamba·MoE·MLP) 생존율 비교 | 기억 모델 4종 생존율 **42.1~48.3%** (MLP **35.3%**, 규칙 **19.7%**) | [시연](https://leejihoon-pknu.github.io/ai-learning/creations/fish-brains/) · [문서](creations/fish-brains/README.md) |

## 빠른 실행

- **결과 화면 바로 보기**: 각 프로젝트 폴더 안의 `index.html`을 브라우저에서 열면 별도 서버 없이 오프라인으로 확인할 수 있습니다.
- **학습·데이터 재현**: 프로젝트별 실행 명령과 필요한 데이터는 각 폴더의 `README.md`에 정리되어 있습니다.

## 실습 및 실험 기록 규칙

1. 실습 예제는 `labs/day01/`처럼 날짜별 폴더에 두고, 입력 조건을 바꿔 예상과 실제 결과를 비교합니다.
2. 완성한 독립 도구는 `creations/` 아래 작품별 폴더로 분리해 커밋합니다.
3. 환경 점검은 `work` 경로에서 `..\.venv\Scripts\python.exe .\diagnose.py`로 실행하며, 정량 실험은 `experiment.py`로 `experiments/`에 기록합니다.

```python
%run ../../experiment.py
error = float(prediction) - float(observed)
record(6, condition="같은 날짜와 해역의 유효 칸 한 곳, 수온 °C",
       metrics={"예측": float(prediction), "관측": float(observed), "오차": error},
       interpretation="과대 예측" if error > 0 else "과소 예측" if error < 0 else "일치")
```

- 기록 전 변경사항을 저장하고 코드와 선택한 `experiments/` 파일을 함께 커밋합니다(개인정보·계정·원자료 제외).
- 참고 문서: [대표 사례 정리 기준](portfolio/README.md) · [에이전트 도움말](AGENTS.md) · [학습 코치](skills/learning-coach/SKILL.md) · [실험 비교 점검](skills/experiment-review/SKILL.md)
