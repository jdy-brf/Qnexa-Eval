# 성과물 목록 — Qnexa-Eval (KoCEF) 공개판 v2.3

한국어 상담 응대를 **정확도 · 관련성 · 일관성 · 근거성** 4차원으로 채점하는 판정 모델과, 그 모델을 만들고 검증하는 학습·평가 프레임워크의 공개 성과물을 한곳에 모은 문서다.

| 항목 | 내용 |
|---|---|
| 공개판 | **v2.3 (2026-11-28) — 과제 최종 제출본** · 판정 모델 어댑터 v2 |
| 학습된 모델 | HuggingFace **https://huggingface.co/shareit/Qnexa-Eval** |
| 학습·평가 코드 | GitHub **https://github.com/jdy-brf/Qnexa-Eval** |
| 학습데이터 출처 | **AI-Hub**(aihub.or.kr, 한국지능정보사회진흥원) 「민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터」 · 「공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터」 |
| 라이선스 | 코드 Apache-2.0 · 모델 Apache-2.0(베이스 Qwen3.5-9B 조건) · 데이터 AI-Hub 이용약관 |

---

## 1. 학습된 모델 (HuggingFace `shareit/Qnexa-Eval`)

| 경로 | 성과물 | 학습 | 용도 |
|---|---|---|---|
| `adapter_conv/` | 대화형 상담 판정 어댑터 (LoRA, 약 321MB) | SFT 10,000건(1 epoch, 손실 0.050) → DPO 2,500쌍(1 epoch, 보상 정확도 0.977 · 마진 6.13) | 전화·채팅 상담사 응답 채점 — **배포용** |
| `adapter_doc/` | 문서형 민원 판정 어댑터 (LoRA, 약 321MB) | SFT 7,000건(1 epoch, 손실 0.062) → DPO 2,500쌍(1 epoch, 보상 정확도 0.988 · 마진 6.36) | 민원 질의·답변 채점(법령 근거 포함) — **배포용** |
| `calibration/calibration.json` | 도메인별 점수 보정 파라미터 | 각 도메인 dev 앵커(상담 결과)로 isotonic/Platt 맞춤 | 점수 → 보정 확률 |
| `calibration/coverage_policy.json` | 커버리지 진단 임계 정책 | 사전 전이 실험(표 3) 재현 기준 | `kocef diagnose` |
| `experiments/lodo/` | 실험용 어댑터 8종 (각 약 321MB) | 도메인 하나를 뺀 LODO 6종 + 전 도메인 대조 2종, 각 SFT 1,500건 | 처음 보는 도메인 실험(P6·P7-2) 재현용 — 운영 비권장 |

**공통 학습 설정**

| 항목 | 값 |
|---|---|
| 베이스 모델 | `Qwen/Qwen3.5-9B` (Apache-2.0, bf16, 사고 모드 끔) — 세 후보(Qwen3.5-9B · Gemma 4 12B · Phi-4-reasoning) 측정 후 선정 |
| 방식 | 기본 LoRA (r=32, α=64, dropout 0.05, 어텐션·MLP 선형층 전부) — QLoRA 미사용 |
| 학습 순서 | SFT 1 epoch → DPO 1 epoch (DPO 기준 모델 = SFT 어댑터 사본) |
| 학습 라벨 | ① 정상 응대를 정해진 방식으로 망가뜨린 응답 쌍 20,342쌍(관련성 5,190 · 일관성 3,436 · 근거성 5,305 · 정확도 6,411) ② AI-Hub 과업 라벨(질의응답·요약·분류) ③ 학습에 쓰지 않는 외부 모델(`google/gemma-4-31B-it`)의 평가 기준서 판정 |
| 하드웨어 | NVIDIA H200 141GB × 1 · SFT+DPO 합계 대화형 약 1시간, 문서형 약 2시간 10분 |
| 가중치 이름 | 베이스 체크포인트 구조(`model.language_model.layers.N…`)로 저장 — vLLM `--enable-lora`에 그대로 붙는다 |

## 2. 학습·평가 코드 (GitHub `https://github.com/jdy-brf/Qnexa-Eval`)

계획서의 실행 단계(P1~P9)를 그대로 따라가는 파이썬 패키지 `kocef`와 CLI다.

| 단계 | 모듈 | 하는 일 |
|---|---|---|
| P1 코퍼스 | `kocef/corpus/` | AI-Hub 6개 도메인을 같은 형식의 평가 단위로 통합(대화 20,161 · 평가 단위 221,869), 분할, 성남시 봉인 |
| P2 파생 라벨 | `kocef/derive/` | AI-Hub 과업 라벨 → 채점 기준(정답·정보 명세·의도), 상담 결과 → 앵커 |
| P3 법령 근거 | `kocef/grounding/` | 답변 속 법령 인용 추출 → 법령명 해석 → 조문 연결, 법령 저장소·검색·인용 검사기 |
| P4 학습 쌍 생성 | `kocef/counterfactual/` | 4차원 각각 "그 차원만 나빠진" 응답 생성(규칙 + LLM), 자연 발생 오류 수집, 자동 검수 |
| P5 판정 모델 | `kocef/judge/` | 베이스 선정 · SFT→DPO 학습 · vLLM 추론 · 보정 · 어댑터 가중치 이름 변환 |
| P6 진단기 | `kocef/coverage/` | 라벨 없이 "이 판정 모델을 믿어도 되는가" — 양식·분포 거리·안정성·법령 커버리지 |
| P7 검증 | `kocef/eval/` | 앵커 대조 · LODO · 양식 전이 · 법령 노출 층화 · 성남시 가상 신규 기관 시뮬레이션 |
| P8 공개 | `scripts/build_release.py` · `scripts/make_cards.py` · `scripts/publish.py` | 공개 패키지 빌드 · 자동 검사 · 카드 생성 · 업로드 |
| P9 에이전트 실험 | `kocef/agent/` | 이관·상급자 연결 예측 · 법령 검색 · 답변 초안 자가 검증 루프 |
| CLI | `kocef/cli.py` | `kocef diagnose` · `law-store` · `build-benchmark` · `judge` 등 기관용 명령 |

## 3. 학습데이터 샘플과 예제

| 경로 | 내용 |
|---|---|
| `examples/aihub_sample/` | AI-Hub 원 데이터와 같은 폴더·zip·JSON 구조의 샘플(도메인마다 Training 24 + Validation 6대화). 경로만 바꾸면 P1→P4를 그대로 돌려 볼 수 있다. 출처와 이용 조건을 함께 적었다 |
| `examples/org_mode/` | 직접 만든 가짜 기관 로그로 온보딩 전 과정(진단 → 법령 저장소 → 평가셋 생성 → 현지 검증 → 보정 → 챗봇 채점)을 한 번에 돌리는 예제 |

## 4. 문서

| 문서 | 내용 |
|---|---|
| `README.md` | 목표 · 용도 · 5분 시작 · 결과 요약 · 한계 · 후속 과제 |
| `docs/ARCHITECTURE.md` | 부품 구조와 데이터 흐름 |
| `docs/REPRODUCE.md` | 처음부터 다시 만드는 절차(단계별 명령·소요 시간) |
| `docs/RESULTS.md` | 계획서 목표치 대비 전체 결과(도메인 × 양식 × 차원) |
| `docs/DECISIONS.md` | 계획서와 다르게 한 것과 그 이유(D-01~D-27) |
| `docs/FAQ.md` · `docs/findings.md` | 자주 묻는 질문 · 사전 전이 실험 재현 |
| `cards/` | 모델 카드(= HF 카드) · 커버리지 카드 · 데이터 카드 |
| `onboarding/GUIDE.md` | 새 기관이 쓰는 8단계 절차 |
| `spec/` | 평가 기준서(rubric.md) · 입력·출력·쌍 JSON 스키마 |
| `protocol/` | 평가셋 생성기 문서 · 생성기 검증 보고서(VALIDATION.md · validation.json) |
| `tests/` | CPU 회귀 테스트(pytest) |

## 5. 확인 방법

```bash
# 코드 받기 · 설치 · 테스트(CPU)
git clone https://github.com/jdy-brf/Qnexa-Eval && cd Qnexa-Eval
pip install -e ".[dev]" && pytest -q   # GPU 확장 없이 돌리면 torch가 필요한 테스트 1개는 건너뛴다(skipped)

# 학습데이터 샘플 구조 보기
python -c "import json;print(json.load(open('examples/aihub_sample/sample_manifest.json')))"

# 학습된 모델 받기
python -c "from huggingface_hub import snapshot_download as d; d('shareit/Qnexa-Eval', allow_patterns=['adapter_conv/*', 'adapter_doc/*', 'calibration/*'], local_dir='qnexa-eval')"

# 판정 모델로 채점(GPU, vLLM)
pip install -e ".[gpu]"
bash examples/org_mode/run_all.sh
```

## 6. 범위

- 이번 공개판의 범위는 **학습된 모델의 공개와 학습·평가 코드의 공개**다. 측정값과 한계는 숨기지 않고 `README.md` · `docs/RESULTS.md` · 모델 카드에 그대로 실었다.
- 사람 평가자가 필요한 검증(평가 기준서 파일럿 H1 · 학습 쌍 검수 H2 · 사람 검증셋 400턴 H4)과 법제처 OC가 필요한 법령 연혁·조례 보강은 **후속 과제**다. 필요한 도구는 리포에 들어 있다(`README.md` "후속 과제").
- 검증 범위는 AI-Hub 6개 도메인(여행 · 통신 · 카드 · 공공 문화시설 대화형 / 중앙 · 지방행정 문서형)과 성남시 시뮬레이션이다.
