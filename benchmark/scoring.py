#!/usr/bin/env python3
"""견본 벤치마크 채점 — 판정 모델(또는 다른 판정기)이 망가뜨린 응답 쌍을 가려내는지 잰다.

출력은 **도메인 × 양식 × 차원 표뿐이다. 단일 종합 점수나 단일 순위를 내지 않는다.**
견본 점수는 기관에서의 신뢰도가 아니다(그것은 진단기와 기관 데이터의 현지 검증쌍 + 앵커로 확인한다).

입력
  --pairs  쌍 파일(JSONL): {pair_id, domain, modality, dimension, ...}
  --scores 판정 결과(JSONL): {id: "<pair_id>|good" 또는 "<pair_id>|bad", label: {차원: {status, score}}}
지표: 쌍 판별 정확도 = 망가뜨린 차원에서 좋은 쪽 점수 > 나쁜 쪽(동점 0.5). 나쁜 쪽이 판정불가·해당없음이면 0(결함을 놓침).
사용: python benchmark/scoring.py --pairs pairs.jsonl --scores scores.jsonl [--md out.md]
"""
from __future__ import annotations

import argparse
import collections
import json

DIMS = ["정확도", "관련성", "일관성", "근거성"]


def score_of(lab, d):
    if not lab or d not in lab:
        return None
    x = lab[d]
    return x.get("score") if x.get("status") == "score" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--md")
    a = ap.parse_args()
    labs = {}
    for l in open(a.scores, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            labs[r["id"]] = r.get("label")
    cell = collections.defaultdict(list)
    for l in open(a.pairs, encoding="utf-8"):
        if not l.strip():
            continue
        p = json.loads(l)
        d = p["dimension"]
        g, b = score_of(labs.get(p["pair_id"] + "|good"), d), score_of(labs.get(p["pair_id"] + "|bad"), d)
        if g is None:
            continue
        v = 0.0 if b is None else (1.0 if g > b else 0.5 if g == b else 0.0)
        cell[(p["domain"], p["modality"], d)].append(v)
    doms = sorted({k[:2] for k in cell}, key=lambda x: (x[1], x[0]))
    L = ["| 도메인 | 양식 | " + " | ".join(DIMS) + " |", "|---|---|" + "---:|" * len(DIMS)]
    for dom, mod in doms:
        vals = []
        for d in DIMS:
            xs = cell.get((dom, mod, d))
            vals.append(f"{sum(xs) / len(xs):.3f} (n={len(xs)})" if xs else "—")
        L.append(f"| {dom} | {mod} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("> 값 = 쌍 판별 정확도(망가뜨린 차원에서 좋은 쪽을 더 높게 매긴 비율). 종합 점수는 내지 않는다.")
    out = "\n".join(L)
    print(out)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(out)


if __name__ == "__main__":
    main()
