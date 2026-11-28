#!/usr/bin/env bash
# 기관 모드 예제 — 과업 라벨 없는 가짜 기관 로그 + 앵커 100건으로
#   ① 양식 판별 → ② 커버리지 진단 → ③ 법령 저장소 → ④ 평가셋 생성 → ⑤ 현지 검증 → ⑥ 보정 → ⑦ 챗봇 채점
# 을 한 번에 돈다. ①~④는 CPU만으로 된다. ⑤~⑦은 GPU(24GB+)와 판정 모델(HF shareit/Qnexa-Eval)이 필요하다.
# 사용: bash examples/org_mode/run_all.sh  [--cpu-only]
set -euo pipefail
cd "$(dirname "$0")"
OUT=out; mkdir -p "$OUT"
HF_REPO="${KOCEF_HF_REPO:-shareit/Qnexa-Eval}"
LAW="${KOCEF_LAW_DIR:-$OUT/law}"
# 판정 모델 어댑터: 기본은 HF 리포에서 받는다. 이미 받아 둔 어댑터를 쓰려면
#   KOCEF_ADAPTERS="conv=/path/adapter_conv doc=/path/adapter_doc" bash run_all.sh
if [ -n "${KOCEF_ADAPTERS:-}" ]; then read -r -a JUDGE <<< "--adapters ${KOCEF_ADAPTERS}"; else JUDGE=(--hf-repo "$HF_REPO"); fi

echo "== 0. 가짜 기관 로그 만들기 (합성 데이터)"
python make_fake_logs.py

echo "== ③ 법령 저장소 (공개 현행 법령 스냅샷 — 키 불필요, 최초 1회 약 2분)"
[ -f "$LAW/law_store/law.sqlite" ] || kocef law-store --out "$LAW"

echo "== ①② 양식 판별 + 커버리지 진단 (문서형 로그)"
kocef diagnose --input fake_logs_document.jsonl --law-store "$LAW/law_store/law.sqlite" --out "$OUT/diagnosis_document.json"
echo "== ①② 양식 판별 + 커버리지 진단 (대화형 로그)"
kocef diagnose --input fake_logs_conversation.jsonl --out "$OUT/diagnosis_conversation.json"

echo "== ④ 평가셋 생성 (기관 모드: 규칙 경로 — 로컬 LLM을 주면 정확도 쌍도 생성: --llm <모델>)"
kocef build-benchmark --input fake_logs_document.jsonl --out "$OUT/bench_doc" --law-store "$LAW/law_store/law.sqlite"
kocef build-benchmark --input fake_logs_conversation.jsonl --out "$OUT/bench_conv"
python make_fake_chatbots.py "$OUT/bench_doc/items.jsonl" > "$OUT/chatbots_doc.jsonl"

if [ "${1:-}" = "--cpu-only" ] || ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "== GPU가 없거나 --cpu-only: ⑤~⑦(판정 모델 필요)은 건너뛴다. 결과: $OUT/"
  exit 0
fi

echo "== ⑤ 판정기 현지 검증 — 현지 검증쌍을 가려내는가"
kocef judge --input "$OUT/bench_doc/judge_check.jsonl" --logs fake_logs_document.jsonl --out "$OUT/check_doc.jsonl" \
  "${JUDGE[@]}" --law-store "$LAW/law_store/law.sqlite"
kocef judge --input "$OUT/bench_conv/judge_check.jsonl" --logs fake_logs_conversation.jsonl --out "$OUT/check_conv.jsonl" "${JUDGE[@]}"

echo "== ⑤⑥ 앵커 대상 로그 채점 → 보정"
kocef judge --input fake_logs_document.jsonl --out "$OUT/scores_doc.jsonl" "${JUDGE[@]}" --law-store "$LAW/law_store/law.sqlite"
kocef judge --input fake_logs_conversation.jsonl --out "$OUT/scores_conv.jsonl" "${JUDGE[@]}"
cat "$OUT/scores_doc.jsonl" "$OUT/scores_conv.jsonl" > "$OUT/scores_all.jsonl"
kocef calibrate --scores "$OUT/scores_all.jsonl" --anchors anchors_100.jsonl --out "$OUT/calibration.json" --method platt

echo "== ⑦ 챗봇 3개 채점·비교 (같은 문항, 같은 잣대)"
kocef evaluate --items "$OUT/bench_doc/items.jsonl" --responses "$OUT/chatbots_doc.jsonl" --calibration "$OUT/calibration.json" \
  "${JUDGE[@]}" --law-store "$LAW/law_store/law.sqlite" --out "$OUT/chatbot_eval.json"
echo "완료: $OUT/"
