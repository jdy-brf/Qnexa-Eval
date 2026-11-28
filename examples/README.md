# 예제

| 폴더 | 무엇 | 데이터 | 필요한 것 |
|---|---|---|---|
| [`aihub_sample/`](aihub_sample/) | **AI-Hub 학습데이터 샘플** — 판정 모델 학습·검증에 쓴 원본과 같은 구조(6개 도메인 × 30대화). 연구 파이프라인(P1→P3)을 그대로 돌려 볼 수 있다 | AI-Hub 원본 샘플(출처 표기·약관 안내 포함) | CPU |
| [`org_mode/`](org_mode/) | **기관 모드 전 과정** — 과업 라벨 없는 기관 로그 + 앵커 100건으로 진단 → 평가셋 생성 → 현지 검증 → 보정 → 챗봇 3개 채점 | 직접 만든 가짜 기관 로그(가상구청) | ①~④ CPU, ⑤~⑦ GPU + HF 판정 모델 |

```bash
pip install -e .
# 1) AI-Hub 샘플로 연구 파이프라인 맛보기
KOCEF_AIHUB_ROOT=$PWD/examples/aihub_sample KOCEF_WORKDIR=/tmp/kocef_sample python -m kocef.corpus.build --skip-guess
# 2) 기관 모드 (CPU 단계만)
bash examples/org_mode/run_all.sh --cpu-only
# 3) 기관 모드 전 과정 (GPU)
pip install -e ".[gpu]" && bash examples/org_mode/run_all.sh
```

가짜 기관 로그의 형식이 곧 여러분 기관 로그의 입력 형식이다(`spec/input_conversation.schema.json`, `spec/input_document.schema.json`).
