# AI-Hub 학습데이터 샘플 (`examples/aihub_sample/`)

판정 모델 학습·검증에 쓴 원본 데이터의 **샘플 버전**이다. 원본과 같은 폴더·zip·JSON 구조라서, 경로만 바꾸면 전체 파이프라인(P1→P4)을 그대로 돌려 볼 수 있다.

## 출처 (반드시 표기)

| 데이터셋 | 제공 | 링크 |
|---|---|---|
| 민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터 (23번) | AI-Hub (한국지능정보사회진흥원, NIA) | https://aihub.or.kr |
| 공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터 (24번) | AI-Hub (한국지능정보사회진흥원, NIA) | https://aihub.or.kr |

- 이 샘플은 위 데이터셋에서 도메인마다 **Training 24대화 + Validation 6대화**를 무작위로 뽑은 것이다(시드 20261103, `scripts/make_aihub_sample.py`).
- 레코드 내용은 원본 그대로다. 원본에서 이미 개인정보가 `▲`·`<DATE>`·`<CHARGE>` 같은 표기로 가려져 있다.
- **이용 조건**: AI-Hub 데이터는 AI-Hub 이용약관을 따른다. 이 샘플은 사용법을 보여 주기 위한 것이며, 전체 데이터는 AI-Hub에서 직접 신청해 받아야 한다. 재배포·상업적 이용 조건은 AI-Hub 약관을 확인하십시오.

## 구성

```
aihub_sample/
├── 23.민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터/3.개방데이터/1.데이터/
│   ├── Training/01.원천데이터/TS_{액티벤처|엘지유플러스|하나카드}.zip          ← 원천 대화
│   ├── Training/02.라벨링데이터/TL_<도메인>_{분류|요약|질의응답}.zip           ← 과업 라벨
│   └── Validation/... (VS_ · VL_ 같은 구조)
├── 24.공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터/... (국립아시아문화전당·중앙행정기관·지방행정기관)
├── sample_manifest.json            도메인·분할별 대화 수
└── preview_one_per_domain.json     도메인별 원천 레코드 1건(압축 없이 바로 보기)
```

| 도메인 | 섹터 | 양식 | 원 데이터 규모(전체) | 샘플 |
|---|---|---|---:|---:|
| 액티벤처(여행) | 민간 | 대화형 | 900 | 30 |
| 엘지유플러스(통신) | 민간 | 대화형 | 3,600 | 30 |
| 하나카드(카드) | 민간 | 대화형 | 6,533 | 30 |
| 국립아시아문화전당 | 공공 | 대화형 | 946 | 30 |
| 중앙행정기관(국토부·고용부·중기부) | 공공 | 문서형 | 4,484 | 30 |
| 지방행정기관(시·도 13곳) | 공공 | 문서형 | 3,702 | 30 (성남시 4건 포함 — 봉인 예시) |

### 레코드 필드

- **원천**(`TS_*.zip`): `source_id`, `source`(기관), `consulting_date`, `consulting_category`, `consulting_turns`, `consulting_length`, `consulting_content`
  - 대화형 `consulting_content`: `상담사: …\n손님: …` (도메인에 따라 고객/손님, 상담원/상담사 표기가 섞여 있다 → P1에서 통일)
  - 문서형 `consulting_content`: `제목 : …\n\nQ : …\n\nA : …`
- **라벨**(`TL_*_{분류|요약|질의응답}.zip`): 원천 필드 + `instructions[].data[]` = `{task_category, instruction, output}`
  - 분류: `상담 주제` · `상담 내용` · `상담 사유` · `상담 요건` · **`상담 결과`**(만족/미흡/추가 상담 필요/해결 불가 — 이 프로젝트의 **앵커**)
  - 요약: 기본 요약 · 주제 중점 요약 · 핵심 정보 추출 요약 · 길이 제한 요약
  - 질의응답: 예/아니요형 · 의문사형 (→ 정확도 확인용 정답)

## 사용법 — 샘플로 파이프라인 돌려 보기 (CPU)

```bash
cd Qnexa-Eval                                # 리포 루트(git clone 한 폴더)
pip install -e .
export KOCEF_AIHUB_ROOT=$PWD/examples/aihub_sample
export KOCEF_WORKDIR=/tmp/kocef_sample_work  # 단계 결과물(01_corpus/ …)이 생기는 곳 — 코드와 섞지 않는다

python -m kocef.corpus.build --skip-guess   # P1 통합 코퍼스: 정리·평가 단위·분할(성남시 봉인)
python -m kocef.derive.build                # P2 파생 라벨: 정확도 정답·정보 명세·앵커
kocef law-store --out $KOCEF_WORKDIR/03_grounding   # 법령 저장소(공개 현행 스냅샷, 최초 1회)
python -m kocef.grounding.build             # P3 인용 추출·법령명 해석·인용 상태
head -n 3 $KOCEF_WORKDIR/01_corpus/units.jsonl
cat $KOCEF_WORKDIR/01_corpus/stats.md
cat $KOCEF_WORKDIR/03_grounding/stats.md
```

- 샘플은 작아서 P1의 통과 기준(평가 단위 80,000 이상 등)은 당연히 넘지 못한다. 형식과 흐름을 확인하는 용도다.
- P4(망가뜨린 응답 쌍)·P5(판정 모델 학습)는 GPU와 오픈웨이트 모델이 필요하다 — `docs/REPRODUCE.md` 참조.
- 압축을 풀지 않고 `zipfile`로 직접 읽는다. JSON은 `utf-8-sig`로 디코딩한다.
