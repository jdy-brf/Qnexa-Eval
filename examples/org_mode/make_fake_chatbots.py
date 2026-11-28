#!/usr/bin/env python3
"""가짜 챗봇 3개의 응답(합성) — 같은 문항(items.jsonl)에 답한 것으로 가정한다.
  챗봇A: 기준 응답을 거의 그대로 / 챗봇B: 일반론만 / 챗봇C: 조 번호를 틀리게 인용
사용: python make_fake_chatbots.py out/bench/items.jsonl > out/chatbots.jsonl
"""
import json
import re
import sys

items = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
for it in items:
    ref = it["reference_response"]
    out = {
        "챗봇A": ref,
        "챗봇B": "문의하신 내용은 관련 규정에 따라 처리됩니다. 자세한 사항은 담당 부서에 문의해 주세요.",
        "챗봇C": re.sub(r"제(\d+)조", lambda m: f"제{int(m.group(1)) + 37}조", ref),
    }
    for s, r in out.items():
        print(json.dumps({"item_id": it["item_id"], "system": s, "response": r}, ensure_ascii=False))
