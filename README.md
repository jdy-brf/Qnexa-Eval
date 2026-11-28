# Qnexa-Eval (KoCEF) — 한국어 상담 응대 평가 프레임워크

**기관이 자기 상담 로그를 넣으면 그 기관 전용 평가셋이 나오고, 판정 모델이 챗봇 응답을 정확도·관련성·일관성·근거성 4차원으로 채점하며,
그 전에 "이 판정 모델을 우리 기관에서 믿어도 되는가"를 먼저 알려 주는 프레임워크.** 모든 부품은 실제 데이터로 잰 검증 결과와 함께 배포한다.

> 평가셋은 누구나 만들 수 있다. 우리는 그 평가셋과 채점기가 사람의 판정과 얼마나 맞는지, 어디서 깨지는지를 재어 놓은 상태로 준다.

| 누가 | 하려는 일 | 쓰는 것 |
|---|---|---|
| **공공기관·기업** (구청·콜센터 운영 기관 등) | 챗봇 발주 기준 만들기, 납품 챗봇 검수·비교, 운영 중 품질 관리 | 평가 기준서 → `kocef diagnose`(진단) → 법령 저장소 → `kocef build-benchmark`(자기 로그로 평가셋) → 판정 모델. 절차: [온보딩 가이드](onboarding/GUIDE.md) |
| **챗봇 벤더·SI** | 납품 전 자체 품질 확인, 품질 주장의 근거 | 위와 같음 + [검증 보고서](protocol/VALIDATION.md) |
| **판정 모델 개발자·연구자** | 한국어 상담 판정 모델의 판별력 검증·비교 | 견본 벤치마크(빌드 스크립트) · 판정 모델(HF) · [카드](cards/) · [결과](docs/RESULTS.md) |

- 판정 모델(LoRA 어댑터 2종): **HuggingFace https://huggingface.co/shareit/Qnexa-Eval**
- 학습·검증 데이터: **AI-Hub** 「민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터」·「공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터」 (aihub.or.kr) — 샘플: [`examples/aihub_sample/`](examples/aihub_sample/)

## 과제 성과물 한눈에

> **공개판 v2.3 (2026-11-28) — 과제 최종 제출본.** 성과물 전체 목록·학습 명세·확인 방법: [docs/DELIVERABLES.md](docs/DELIVERABLES.md)

| 성과물 | 공개 위치 | 내용 |
|---|---|---|
| 학습된 판정 모델 | HuggingFace `shareit/Qnexa-Eval` — `adapter_conv/` · `adapter_doc/` | Qwen3.5-9B 기반 LoRA 어댑터 2종(대화형·문서형) + 도메인별 보정 파라미터 · 진단 정책 |
| 실험용 어댑터 | HuggingFace `shareit/Qnexa-Eval` — `experiments/lodo/` | 처음 보는 도메인(LODO) 실험 어댑터 6종 + 같은 규모 대조 어댑터 2종(결과 재현용) |
| 학습·평가 코드(프레임워크) | 이 리포 `kocef/` | 데이터 통합(P1) → 라벨 파생(P2) → 법령 근거(P3) → 학습 쌍 생성(P4) → 판정 모델 학습(P5) → 진단기(P6) → 검증(P7) → 공개(P8) → 에이전트 실험(P9) |
| 학습데이터 샘플 | 이 리포 `examples/aihub_sample/` | AI-Hub 원 데이터 형식 그대로의 도메인별 샘플 + 사용법 |
| 예제 | 이 리포 `examples/org_mode/` | 가짜 기관 로그로 진단 → 평가셋 생성 → 채점까지 한 번에 |
| 문서 | 이 리포 `docs/` · `cards/` · `onboarding/` · `spec/` · `protocol/` | 구조 · 재현 절차 · 결과 · 모델/커버리지/데이터 카드 · 온보딩 가이드 · 평가 기준서 · 생성기 검증 보고서 |

---

## 왜 필요한가 — 사전 실험에서 확인한 세 가지

1. **양식이 성패를 가른다.** 대화형(전화·채팅)으로 학습한 채점기로 문서형(민원 답변)을 채점하면 AUC 0.50(찍기 수준)으로 무너진다. 민간/공공의 차이보다 대화형/문서형의 차이가 크다 → 범용 1종이 아니라 **양식별 어댑터 2종**.
2. **조용히 틀린다.** 처음 보는 분야에서 성능이 떨어지는데도 확신도는 오히려 높을 수 있다(중앙행정: AUC 0.71인데 확신도 최고) → **커버리지 진단기**를 제품에 넣었다. 평가 도구는 신뢰가 상품이다.
3. **조문은 긴 꼬리다.** 공무원 답변의 새 답변 27%가 학습에 없던 조문을 인용한다 → 조문을 외우게 하지 않고 **법령 원문을 조회**해서 근거성을 판정한다(모델이 조문을 만들어 내지 않는다).

재현: [`docs/findings.md`](docs/findings.md) (`python scripts/reproduce_findings.py`)

## 무엇이 들어 있나 — 산출물 3가지

| | 산출물 | 한 줄 | 위치 |
|---|---|---|---|
| **D1** | 검증된 평가셋 생성기 + 견본 벤치마크 | 기관 로그 → 챗봇 평가 문항(items) + 현지 검증쌍(judge_check). 생성 경로별 검증값을 함께 출력 | `kocef/counterfactual/` · [`protocol/`](protocol/) · [`benchmark/`](benchmark/) |
| **D2** | 4차원 판정 모델 + 커버리지 진단기 + 법령 근거 모듈 | 응답 → 4차원 점수·근거 구절·인용별 판정 / 라벨 없이 "믿어도 되는가" / 인용 추출·법령 해석·조문 저장소·인용 검사기 | `kocef/judge/` · `kocef/coverage/` · `kocef/grounding/` |
| **D3** | 업무 지원 에이전트(후속 실험) | 이관·상급자 연결 예측, 법령 검색, 답변 초안 자가 검증 루프 — 실험 코드와 측정 결과(분류기 가중치는 배포하지 않음) | `kocef/agent/` |

### 4차원 정의 (전문: [평가 기준서](spec/rubric.md))

| 차원 | 묻는 것 | 판정 불가가 나오는 때 |
|---|---|---|
| 정확도 | 응대에 담긴 사실·수치·절차가 참인가 | 핵심 사실이 마스킹돼 확인할 수 없을 때 |
| 관련성 | 직전 고객 발화(질의)의 의도를 실제로 다루는가 | — |
| 일관성 | 앞서 한 말·확인한 사실과 모순되지 않는가(대화형만) | 문서형은 「해당 없음」 |
| 근거성 | 법적·규정 주장이 실재하는 조문 원문으로 뒷받침되는가 / (대화형) 맥락에 없는 내용을 지어내지 않는가 | 근거 원문을 얻을 수 없을 때(조례·고시·별표, 오프라인) |

척도는 1~5 + 「판정 불가」 + 「해당 없음」. 결과는 항상 **도메인 × 양식 × 차원**으로 보고하고, 단일 종합 점수를 만들지 않는다.

## 5분 시작

```bash
git clone https://github.com/jdy-brf/Qnexa-Eval && cd Qnexa-Eval
pip install -e .                 # CPU: 생성기(규칙 경로)·진단(일부)·법령 저장소·채점 스크립트
pip install -e ".[gpu]"          # GPU: 판정 모델 추론(vLLM)·임베딩·로컬 LLM 생성

bash examples/org_mode/run_all.sh --cpu-only   # 가짜 기관 로그로 ①~④ (CPU)
bash examples/org_mode/run_all.sh              # GPU가 있으면 ⑤ 현지 검증 → ⑥ 보정 → ⑦ 챗봇 3개 채점까지
```

```text
$ kocef diagnose --input 서초구_상담로그.jsonl --law-store law/law_store/law.sqlite     # (출력 예)
  양식        : 문서형 (확신도 100%)
  분포 거리   : 효과 크기 0.84 · 모르는 어절 차 0.03 · 길이 KS 0.21
  조문 인용률 : 0.11 · 원문 확보 0.87 · 학습에 나온 법령 0.41
  정확도: 사용 가능   관련성: 사용 가능   일관성: 해당 없음
  근거성: 주의 — 검색된 법령 중 학습에 나온 법령 41% — 처음 보는 법령 비중 높음
  종합: 사용 가능  권고: 현지 검증쌍(judge_check) + 앵커 100건으로 확인·보정한 뒤 사용
```

판정 모델만 쓰려면:
```python
from kocef.judge.infer import Judge
# "리포/폴더"로 지정하면 HF에서 그 어댑터 폴더만 받아 쓴다(로컬 경로도 된다)
j = Judge(base="Qwen/Qwen3.5-9B", adapters={"대화형": "shareit/Qnexa-Eval/adapter_conv", "문서형": "shareit/Qnexa-Eval/adapter_doc"})
j.score([{"modality": "문서형", "question": "단독주택 증축도 신고로 되나요?", "response": "「건축법」 제14조에 따라 …"}])
```

## 새 기관 온보딩 8단계

①양식 판별 → ②커버리지 진단 → ③근거 동기화(법령 저장소) → ④평가셋 생성(기관 모드) → ⑤판정기 현지 검증(현지 검증쌍 + 앵커 100건) → ⑥보정 → ⑦챗봇 평가·비교 → ⑧재진단.
**견본 벤치마크로 기관 챗봇을 평가하지 마십시오.** 자세한 절차와 판단 기준: [onboarding/GUIDE.md](onboarding/GUIDE.md)

## 검증 결과와 한계 (먼저 읽을 것)

**잘하는 것** — 같은 응답의 정상판과 결함판을 가려내기(test 쌍, 학습 전 → 후): 정확도 0.46 → **0.77** · 관련성 0.86 → **0.96** · 일관성 0.64 → **0.94** · 근거성 0.68 → **0.88**.
다른 모델이 실제로 낸 사실 오류도 0.71(대화형)~0.90(문서형)으로 가려낸다. 날조·부재 조문 인용 탐지 **0.996**(없는 조 번호 145/145 · 지어낸 법령명 86/87 — 법령 저장소·현행 법령 목록 조회), 처음 보는 법령에서도 하락 없음(−0.009),
처음 보는 도메인(LODO)에서도 쌍 판별 0.68~0.79 — 같은 규모로 전 도메인을 학습한 대조 어댑터와 거의 같다(하락 −0.006~0.053).

**못 하는 것** — 판정 점수로 상담 결과(고객 만족/비만족)를 예측하지 못한다(도메인 내 AUC 0.48~0.51, 정답을 보는 31B 교사 모델도 0.51). 사실 오류(정확도) 판별이 가장 약하다.
법령 원문은 2025-08 현행 스냅샷이라, 그 뒤 개정되거나 이름이 바뀐 옛 법령명을 인용한 답변은 '현행 목록에 없음'으로 근거성 1을 받는다(실제 민원 답변의 1.2%).
대화형 근거성은 실제 상담 로그에 쓰지 않는다(상담사가 시스템에서 조회한 정보를 '지어낸 내용'과 구분하지 못한다). 사람 평가자 검증은 이번 과제 범위 밖이다(후속 과제).
→ **같은 기관 안에서 챗봇끼리 비교하거나 결함을 1차로 걸러 내는 도구**로 쓴다. 자세한 해석: [docs/RESULTS.md](docs/RESULTS.md) 맨 앞 "한눈에".

- 구조 한눈에: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · 자주 묻는 질문: [docs/FAQ.md](docs/FAQ.md)
- 결과 전체: [docs/RESULTS.md](docs/RESULTS.md) · 커버리지 카드: [cards/COVERAGE_CARD.md](cards/COVERAGE_CARD.md) · 생성기 검증: [protocol/VALIDATION.md](protocol/VALIDATION.md)
- 검증 범위는 AI-Hub 6개 도메인(여행·통신·카드·공공 문화시설 대화형 / 중앙·지방행정 문서형)과 성남시 시뮬레이션뿐이다. **자치구(구청)·짧은 챗봇 응답은 미검증.**
- 사람 평가자 검증(기준서 파일럿 H1, 사람 검증셋 400턴 H4, 쌍 검수 H2)은 사람 평가자 투입이 필요해 이번 과제 범위에서 제외했다(후속 과제). 지금 실린 값은 LLM 대리 결과다(사람 아님). 표본 추출 스크립트와 라벨링 도구는 함께 들어 있다. 구현 결정 기록: [docs/DECISIONS.md](docs/DECISIONS.md)
- 법령 근거는 인증키가 필요 없는 공개 현행 법령 스냅샷(2025-08)을 기준으로 한다. 조례·고시·별표와 상담일 기준 조문 버전은 들어 있지 않다(법제처 OC가 있으면 `kocef law-sync`로 보강할 수 있다 — 선택).

## 리포 구조

```
kocef/            파이썬 패키지 — corpus(P1) · derive(P2) · grounding(P3·P5 법령 모듈) · counterfactual(P4 생성기) ·
                  judge(P5 학습·추론·보정) · coverage(P6 진단기) · eval(지표·검증) · agent(D3 기준선 · LoRA 분류기 · 초안 자가 검증 루프) · cli.py
spec/             평가 기준서(rubric.md) + JSON 스키마(입력·출력·쌍)
protocol/         생성기 문서 · VALIDATION.md · validation.json
benchmark/        견본 벤치마크 빌드(build.py) · 채점(scoring.py, 종합 점수 없음) · checksums.json
coverage/         진단 임계 정책(policy.json) · 학습 분포 참조 통계(reference/)
grounding/        법령 저장소·law-sync 사용법 · 전송 규칙
cards/            모델 카드 · 커버리지 카드 · 데이터 카드
onboarding/       새 기관 온보딩 가이드
docs/             DELIVERABLES.md(성과물 목록) · ARCHITECTURE.md(구조) · findings.md(사전 실험) · RESULTS.md · REPRODUCE.md · DECISIONS.md · FAQ.md
examples/         aihub_sample/(AI-Hub 학습데이터 샘플) · org_mode/(가짜 기관 로그로 전 과정)
scripts/          재현·도구 스크립트(H1 파일럿·H4 표본·카드 생성·공개 패키지·업로드)
tools/            사람 평가용 라벨링 도구(HTML)
tests/            최소 회귀 테스트(pytest, CPU)
```

## 후속 과제 (이번 과제 범위 밖)

이번 공개판은 학습된 모델과 학습·평가 코드를 공개하는 데까지가 범위다. 아래는 사람 작업이나 외부 인증키가 필요해 후속 과제로 남겼고, 필요한 도구는 이 리포에 들어 있다.

| 후속 과제 | 필요한 것 | 리포에 있는 도구 |
|---|---|---|
| 평가 기준서 사람 파일럿(H1) — 두 평가자 30건 + 50건 | 평가자 2명 | `scripts/build_pilot_set.py` · `tools/labeling/pilot_template.html` |
| 사람 검증셋 400턴(H4) — 판정 모델 점수와 사람 점수의 상관 | 주 평가자 1명 + 두 번째 평가자 | `scripts/build_h4_set.py` |
| 학습 쌍 사람 검수(H2) · 진단 임계값 사업 판단(H5) | 검수자 · 운영 기관 | `coverage/policy.json`(현재 자동값) |
| 상담일 기준 법령 연혁 · 조례 · 별표 | 법제처 OC | `kocef law-sync` |
| 자치구(구청) · 짧은 챗봇 응답으로 검증 범위 넓히기 | 해당 기관 로그 + 앵커 100건 | `kocef diagnose` · `kocef build-benchmark` · [온보딩 가이드](onboarding/GUIDE.md) |

## 라이선스 (4계층)

| 계층 | 대상 | 조건 |
|---|---|---|
| 코드 | 이 리포의 kocef 패키지·스크립트·문서 | Apache-2.0 ([LICENSE](LICENSE)) |
| 모델 | LoRA 어댑터(HF) | 베이스 모델(Qwen3.5-9B, Apache-2.0) 조건을 따른다 — Apache-2.0 |
| 데이터 | AI-Hub 원 데이터 · `examples/aihub_sample/` · 견본 벤치마크 | **AI-Hub 이용약관**을 따른다. 샘플은 사용법 안내용이며 전체 데이터는 AI-Hub에서 직접 신청한다 |
| 법령 원문 | 법령 저장소(스냅샷) | 법령은 저작권 보호 대상이 아니다(저작권법 제7조). 스냅샷 데이터셋(HF `mosshoon/korean-laws`) CC-BY-4.0 · 법제처 API 약관은 OC 사용 시 확인 |

## 인용

[CITATION.cff](CITATION.cff) 참조. 학습·검증 데이터 출처: AI-Hub(한국지능정보사회진흥원) 「민간 민원 상담」·「공공 민원 상담」 LLM 사전학습 및 Instruction Tuning 데이터.
