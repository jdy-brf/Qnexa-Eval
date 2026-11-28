"""P6 — 진단기 검증: 6개 도메인을 하나씩 학습에서 빼고(LODO) 라벨 없이 진단한 판정이 표 3을 재현하는가.

정답지 ① 표 3(사전 전이 실험): 대화형 4곳 사용 가능 / 중앙행정 주의 / 지방행정 사용 불가
정답지 ② 판정 모델 자체의 LODO 성능(P7-2): AUC ≥0.75 사용 가능 · 0.65~0.75 주의 · <0.65 사용 불가 (xdom2.py와 같은 규칙)
임계값(policy.json)은 신호값을 보기 전에 고정했다(H5 자동 대리, D-07). 표 3에 맞추려 조정하지 않는다.
지방행정은 성남시를 뺀 12개 기관으로 구성한다. 진단기를 성남시 데이터로 조정하지 않는다.
실행: python -m kocef.coverage.run_p6   (validate --step score 이후)
"""
from __future__ import annotations

import collections
import json
import random

import numpy as np

from ..common import CODE_ROOT, CONV_DOMAINS, DOC_DOMAINS, DOMAINS, MODALITY, SEED, read_json, read_jsonl, stage_dir, write_json
from .diagnose import WORD, DEFAULT_POLICY, Embedder, detect_modality, distance_effect, ks_length, oov_ratio, verdict

TABLE3 = {"액티벤처": "사용 가능", "엘지유플러스": "사용 가능", "하나카드": "사용 가능", "국립아시아문화전당": "사용 가능",
          "중앙행정기관": "주의", "지방행정기관": "사용 불가"}


def actual_verdict(a):
    if a is None or a != a:
        return None
    return "사용 가능" if a >= 0.75 else ("주의" if a >= 0.65 else "사용 불가")


def actual_verdict_pairs(drop):
    """보조 '실제 성능'(D-21): 같은 쌍에서 같은 규모 대조 어댑터(전 도메인 SFT 1,500) 대비 LODO 어댑터의 판별 하락폭. 0.10은 계획서 P7-6의 '큰 하락' 기준."""
    if drop is None or drop != drop:
        return None
    return "사용 가능" if drop < 0.05 else ("주의" if drop < 0.10 else "사용 불가")


def main():
    rng = random.Random(SEED + 6)
    out = stage_dir("06_coverage")
    pol_path = CODE_ROOT / "coverage" / "policy.json"
    if not pol_path.exists():
        write_json(pol_path, DEFAULT_POLICY)
    policy = read_json(pol_path)
    c = stage_dir("01_corpus")
    dialogs = {d["dialog_id"]: d for d in read_jsonl(c / "dialogs.jsonl") if d["split"] != "holdout_org"}
    units = [u for u in read_jsonl(c / "units.jsonl") if u["split"] != "holdout_org" and u["eligible"]]
    by = collections.defaultdict(list)
    for u in units:
        by[(u["domain"], u["split"])].append(u)
    cites = collections.defaultdict(list)
    for x in read_jsonl(stage_dir("03_grounding") / "citations.jsonl"):
        cites[x["unit_id"]].append(x)
    res7 = read_json(stage_dir("07_validation") / "results.json")
    lodo, stab = res7.get("P7-2_lodo", {}), res7.get("stability", {})
    emb = Embedder()
    from ..grounding.bundle import Grounder
    g = Grounder()
    rows = {}
    for dom, *_ in DOMAINS:
        mod = MODALITY[dom]
        train_doms = [d for d in (CONV_DOMAINS if mod == "대화형" else DOC_DOMAINS) if d != dom]
        tr = [u for d in train_doms for u in by[(d, "train")]]
        ref = [u for d in train_doms for u in by[(d, "dev")]]
        tgt = by[(dom, "test")]
        for L in (tr, ref, tgt):
            rng.shuffle(L)
        tr, ref, tgt = tr[:3000], ref[:600], tgt[:600]
        if emb.m is None:
            emb.fit_fallback([u["response"] for u in tr])
        E_tr, E_ref, E_tgt = (emb.encode([u["response"][:1500] for u in X]) for X in (tr, ref, tgt))
        de, d_tgt, d_ref = distance_effect(E_tr, E_ref, E_tgt)
        vocab = {w for u in [u for d in train_doms for u in by[(d, "train")]] for w in WORD.findall(u["response"])}
        oov_t, oov_r = oov_ratio([u["response"] for u in tgt], vocab), oov_ratio([u["response"] for u in ref], vocab)
        recs = [{"turns": dialogs[u["dialog_id"]].get("turns")} if mod == "대화형" else {"question": u.get("question"), "answer": u["response"]}
                for u in tgt]
        mdet, mconf, _ = detect_modality(recs)
        sig = {"modality": mdet, "modality_confidence": round(mconf, 3), "distance_effect": round(de, 3),
               "oov_target": round(oov_t, 4), "oov_ref": round(oov_r, 4), "oov_diff": round(oov_t - oov_r, 4),
               "ks_length": round(ks_length([u["response"] for u in tgt], [u["response"] for u in ref]), 4),
               "instability_ratio": stab.get(dom, {}).get("ratio"), "instability_target": stab.get(dom, {}).get("target"),
               "instability_ref": stab.get(dom, {}).get("ref"), "has_store": True}
        if mod == "문서형":
            tc = [cites.get(u["unit_id"], []) for u in tgt]
            sig["citation_rate"] = round(float(np.mean([bool(x) for x in tc])), 4)
            art = [c for x in tc for c in x if c["jo"] is not None]
            sig["store_availability"] = round(float(np.mean([c["cite_status"] == "valid" for c in art])), 4) if art else None
            train_laws = {c["law_id"] for d in train_doms for u in by[(d, "train")] for c in cites.get(u["unit_id"], []) if c.get("law_id")}
            hits = []
            for u in tgt[:200]:
                for h in g.index.search(f"{u.get('title', '')} {u.get('question', '')}", k=3):
                    hits.append(h["law_id"] in train_laws)
            sig["law_coverage"] = round(float(np.mean(hits)), 4) if hits else None
        v = verdict(sig, policy, adapter_modality=mod)
        act = actual_verdict((lodo.get(dom) or {}).get("lodo_auc"))
        rows[dom] = {"signals": sig, "diagnosis": v, "overall": v["overall"], "table3": TABLE3[dom], "match_table3": v["overall"] == TABLE3[dom],
                     "actual_lodo_auc": (lodo.get(dom) or {}).get("lodo_auc"), "actual_verdict": act,
                     "match_actual": (v["overall"] == act) if act else None}
        dp = (lodo.get(dom) or {}).get("pair_acc_drop")
        actp = actual_verdict_pairs(dp)
        rows[dom].update({"actual_pair_drop": dp, "actual_verdict_pairs": actp, "match_actual_pairs": (v["overall"] == actp) if actp else None})
        print(dom, json.dumps({k: rows[dom][k] for k in ("overall", "table3", "actual_verdict")}, ensure_ascii=False), sig, flush=True)
    n3 = sum(r["match_table3"] for r in rows.values())
    na = sum(bool(r["match_actual"]) for r in rows.values())
    npr = sum(bool(r.get("match_actual_pairs")) for r in rows.values())
    summary = {"match_table3": f"{n3}/6", "pass_table3(>=5/6)": n3 >= 5, "match_actual": f"{na}/6", "pass_actual(>=5/6)": na >= 5,
               "match_actual_pairs(보조, D-21)": f"{npr}/6",
               "embedder": emb.kind, "policy": policy}
    write_json(out / "diagnosis_lodo.json", {"rows": rows, "summary": summary})
    L = ["# P6 커버리지 진단기 — LODO 재현", "", f"정책 `kocef/coverage/policy.json` (버전 {policy['version']}, 신호를 보기 전에 고정). 임베딩: {emb.kind}.", "",
         "| 빠진 도메인 | 양식 | 분포 거리(효과) | 모르는 어절 차 | 길이 KS | 흔들림 비 | 인용률 | 원문 확보 | 법령 커버리지 | **진단** | 표 3 | 실제 LODO AUC → 판정 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for dom, r in rows.items():
        s = r["signals"]
        f = lambda x: "—" if x is None else x
        L.append(f"| {dom} | {MODALITY[dom]} | {s['distance_effect']} | {s['oov_diff']} | {s['ks_length']} | {f(s['instability_ratio'])} | "
                 f"{f(s.get('citation_rate'))} | {f(s.get('store_availability'))} | {f(s.get('law_coverage'))} | **{r['overall']}** | {r['table3']} | "
                 f"{f(r['actual_lodo_auc'])} → {f(r['actual_verdict'])} |")
    L += ["", f"- 표 3 재현: **{n3}/6** (기준 ≥5/6) · 판정 모델 실제 LODO 성능(앵커 AUC)과 일치: **{na}/6** (기준 ≥5/6)",
          f"- 보조(D-21): 앵커 AUC는 학습 범위 안에서도 0.5 근처라 '실제 성능'을 가르지 못한다. 같은 쌍에서 같은 규모 대조 어댑터 대비 LODO 판별 하락폭"
          f"(<0.05 사용 가능 · <0.10 주의 · 그 이상 사용 불가)으로 본 실제 성능과의 일치: **{npr}/6** — "
          + ", ".join(f"{d} {r.get('actual_pair_drop')}→{r.get('actual_verdict_pairs')}" for d, r in rows.items()), "",
          "## 차원별 진단과 이유", ""]
    for dom, r in rows.items():
        L.append(f"### {dom}")
        for d, x in r["diagnosis"]["dimensions"].items():
            L.append(f"- {d}: **{x['verdict']}** — {'; '.join(x['reasons'])}")
        L.append(f"- 권고: {' / '.join(r['diagnosis']['recommendations'])}")
        L.append("")
    L += ["> 신호를 표 3에 맞추려 억지로 조정하지 않았다(n=6). 불일치는 그대로 보고하고 원인을 report.md에서 논의한다."]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
