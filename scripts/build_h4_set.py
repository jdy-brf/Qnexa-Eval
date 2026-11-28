#!/usr/bin/env python3
"""H4 사람 검증셋 400턴 — 표본과 라벨링 도구를 만든다(사람이 매길 준비물).

표본: test에서 대화형 240턴(4개 도메인 × 60) + 문서형 160턴(2개 × 80), 도메인마다 만족·비만족 반반, 성남시 제외,
      한 대화에서 한 턴. 두 번째 평가자용 무작위 80턴(20%), 주 평가자 재평가용 40턴(2주 뒤).
평가자는 응답 출처와 판정 모델 점수, 상담 결과를 모른다(도구에 넣지 않는다).
출력: 07_validation/human_400/{h4_samples.jsonl(진행자용), h4_main.html, h4_second.html, h4_recheck.html, README.md}
사용: python -m scripts.build_h4_set  (kocef/ 에서)  또는  python kocef/scripts/build_h4_set.py
"""
from __future__ import annotations

import datetime
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kocef.common import CODE_ROOT, CONV_DOMAINS, DOC_DOMAINS, SEED, read_jsonl, sha1, stage_dir  # noqa: E402

N_CONV, N_DOC = 60, 80


def main():
    out = stage_dir("07_validation/human_400")
    rng = random.Random(SEED + 4)
    dialogs = [d for d in read_jsonl(stage_dir("01_corpus") / "dialogs.jsonl") if d["split"] == "test"]
    units = {}
    for u in read_jsonl(stage_dir("01_corpus") / "units.jsonl"):
        if u["split"] == "test" and u["eligible"]:
            units.setdefault(u["dialog_id"], []).append(u)
    items, man = [], []
    for dom in CONV_DOMAINS + DOC_DOMAINS:
        n = N_CONV if dom in CONV_DOMAINS else N_DOC
        pools = {}
        for sat in (True, False):
            pool = sorted([d for d in dialogs if d["domain"] == dom and (d["상담결과"] == "만족") == sat and d["dialog_id"] in units],
                          key=lambda x: x["dialog_id"])
            rng.shuffle(pool)
            pools[sat] = pool
        k_un = min(n // 2, len(pools[False]))   # 비만족이 모자라면(액티벤처) 만족으로 채운다
        for sat, k in ((False, k_un), (True, n - k_un)):
            for d in pools[sat][:k]:
                us = units[d["dialog_id"]]
                if d["modality"] == "대화형":
                    T = d["turns"]
                    cand = [u for u in us if 0.25 <= u["turn_index"] / len(T) <= 0.85 and u["turn_index"] > 0] or us
                    u = rng.choice(cand)
                    ti = u["turn_index"]
                    item = {"modality": "대화형", "context": [{"spk": t["spk"], "text": t["text"]} for t in T[:ti]],
                            "target": {"spk": "상담사", "text": T[ti]["text"]},
                            "after": [{"spk": t["spk"], "text": t["text"]} for t in T[ti + 1: ti + 3]], "target_index": ti, "n_utts": len(T)}
                else:
                    u = us[0]
                    item = {"modality": "문서형", "doc": {"title": d["doc"]["title"], "q": d["doc"]["q"], "a": d["doc"]["a"]}, "citations": []}
                item.update({"domain": dom, "org": d["org"], "date": d["consulting_date"], "round": 1})
                items.append(item)
                man.append({"unit_id": u["unit_id"], "dialog_id": d["dialog_id"], "domain": dom, "modality": d["modality"],
                            "상담결과": d["상담결과"], "split": "test"})
    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    man = [man[i] for i in order]
    for i, (it, m) in enumerate(zip(items, man), 1):
        it["item_id"] = m["item_id"] = f"H4-{i:03d}"
    second = set(rng.sample([m["item_id"] for m in man], 80))
    recheck = set(rng.sample([m["item_id"] for m in man], 40))
    for m in man:
        m["second_rater"] = m["item_id"] in second
        m["recheck"] = m["item_id"] in recheck
    (out / "h4_samples.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in man) + "\n", encoding="utf-8")
    rubric_md = (CODE_ROOT / "spec" / "rubric.md").read_text(encoding="utf-8")
    tpl = (CODE_ROOT / "tools" / "labeling" / "pilot_template.html").read_text(encoding="utf-8")
    for name, keep in (("h4_main", None), ("h4_second", second), ("h4_recheck", recheck)):
        its = [it for it in items if keep is None or it["item_id"] in keep]
        meta = {"set_id": f"kocef-{name}", "seed": SEED + 4, "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "rubric_version": "1.0", "rubric_md": rubric_md, "samples_sha1": sha1(json.dumps(man, ensure_ascii=False)),
                "counts": {"1": len(its), "2": 0}}
        payload = json.dumps({"meta": meta, "items": its}, ensure_ascii=False)
        payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        (out / f"{name}.html").write_text(tpl.replace("__KOCEF_DATA__", payload), encoding="utf-8")
    (out / "README.md").write_text(
        "# H4 사람 검증셋 400턴 — 준비물 (라벨링 미실시)\n\n"
        "> **외부 공유 금지** — AI-Hub 원 데이터 문장이 들어 있다.\n\n"
        "- `h4_main.html` 주 평가자 400턴 · `h4_second.html` 두 번째 평가자 80턴(사람 간 일치도) · `h4_recheck.html` 주 평가자 2주 뒤 재평가 40턴(자기 일관성)\n"
        "- `h4_samples.jsonl`은 진행자 전용(상담 결과 포함) — 평가자는 열지 않는다.\n"
        "- 하루 2~3시간 이하로 나눠 하고, 기준서(`kocef/spec/rubric.md`)의 경계 사례를 옆에 둔다.\n"
        "- 매긴 JSONL을 `labels/`에 모은 뒤 `python -m kocef.eval.h4_score`로 판정 모델과의 차원별 ρ(95% 신뢰구간)를 낸다.\n"
        "- 2026-11-27 현재 사람 라벨링은 하지 않았다(D-08). P7 보고서의 H4 항목은 LLM 대리 결과이며 사람 검증이 아니다.\n",
        encoding="utf-8")
    print(len(items), "items;", sum(m["modality"] == "대화형" for m in man), "conv;", sum(m["modality"] == "문서형" for m in man), "doc")


if __name__ == "__main__":
    main()
