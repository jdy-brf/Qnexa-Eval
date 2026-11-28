# 전체 재현 절차 (P0 → P9)

연구 결과(판정 모델·검증 보고서)를 처음부터 다시 만드는 방법이다. 기관이 **쓰기만** 하려면 `onboarding/GUIDE.md`만 보면 된다.

## 0. 준비

| 항목 | 검증한 환경 |
|---|---|
| GPU | NVIDIA H200 141GB × 1 (학습은 bf16 LoRA — 9B 베이스면 80GB급 GPU로 충분) |
| 파이썬 | 3.12 · torch 2.13(cu130) · transformers 5.19 · peft 0.22 · trl 1.19 · vLLM 0.32 · sentence-transformers |
| 데이터 | AI-Hub 「민간 민원 상담」(23)·「공공 민원 상담」(24) LLM 사전학습 및 Instruction Tuning 데이터 — 직접 신청해 받는다 |
| 모델 | 판정 베이스 후보 Qwen/Qwen3.5-9B · google/gemma-4-12B-it · microsoft/Phi-4-reasoning, 생성·교사 google/gemma-4-31B-it, 임베딩 BAAI/bge-m3 |
| 법령 | 공개 현행 스냅샷(HF `mosshoon/korean-laws`, 2025-08) (인증키 불필요) — 선택: 법제처 OC(`LAW_OC`)가 있으면 `law-sync`로 연혁·조례 보강 |

```bash
pip install -e ".[gpu,train]"
export KOCEF_AIHUB_ROOT=/path/to/aihub      # 23.민간…/ 24.공공… 폴더가 들어 있는 곳
export KOCEF_WORKDIR=/path/to/work          # 단계 결과물 폴더(01_corpus/ … 08_release/)
```

## 단계별 명령

| 단계 | 명령 | 산출 | 소요(H200) |
|---|---|---|---|
| P1 통합 코퍼스 | `python -m kocef.corpus.build` | 01_corpus/ | 2분 |
| P2 파생 라벨·앵커 | `python -m kocef.derive.build` | 02_derived/ (성남시 봉인 holdout_org/) | 1분 |
| P3 근거 코퍼스 | `python -m kocef.grounding.build` | 03_grounding/ (인용·법령 저장소·검색 인덱스) | 3분 |
| P5.0 베이스 선정 | `python -m kocef.judge.select_base` | 05_judge/p50/ | 30분(모델 로딩 포함) |
| P4 망가뜨린 쌍 | `python -m kocef.counterfactual.build --step all` | 04_counterfactual/ | 3~4시간 |
| P5 판정 모델 | `python -m kocef.judge.train --modality 대화형 --out $KOCEF_WORKDIR/05_judge/adapter_conv` · 문서형 동일(`adapter_doc`) | 05_judge/adapter_*/ | 어댑터당 1~2시간 |
| P7-2 LODO 어댑터 | `python -m kocef.judge.train --modality <양식> --exclude-domain <도메인> --no-dpo --max-sft 1500 --out $KOCEF_WORKDIR/05_judge/lodo/<도메인>` × 6 | 05_judge/lodo/ | 6 × 15분 |
| P7 검증 | `python -m kocef.eval.validate --step requests` → `--step judge` → `--step teacher` → `--step score` | 07_validation/results.json | 1~2시간 |
| P6 진단기 | `python -m kocef.coverage.run_p6` | 06_coverage/ | 10분 |
| P7-8 성남시 | `python -m kocef.eval.seongnam --step prepare` → `generate` → `judge` → `postcheck` → `unseal` | 07_validation/holdout_org/ | 1시간 |
| P8 공개 패키지 | `python scripts/build_release.py` | 08_release/ | 5분 |

- 모든 무작위성은 시드 20261103(및 고정된 파생 시드)로 고정한다. 규칙 산출물은 `benchmark/checksums.json`과 해시를 비교할 수 있다(`python benchmark/build.py --verify-only`).
- LLM 생성(P4 정확도·G5·지어낸 약속, 자연 발생 응답, 교사 채점)은 vLLM 시드를 고정해도 하드웨어·버전에 따라 결정적으로 재현되지 않는다. 같은 모델·프롬프트·시드 절차를 제공한다.
- 사전 전이 실험(표 3): `python scripts/reproduce_findings.py` → `docs/findings_output.md`.
- H1 파일럿 도구: `python scripts/build_pilot_set.py`(원래 Windows 경로 기준 — `KOCEF_AIHUB_ROOT`로 바꿔 쓴다) · H4 400턴 도구: `python scripts/build_h4_set.py`.
