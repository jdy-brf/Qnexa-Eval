"""P5.0 — 베이스 모델 선정: 학습 없이 앵커 dev셋으로 세 후보의 판정 성능·형식 준수·속도를 잰다.

후보: Phi-4-reasoning(14B, MIT) · Qwen3.5-9B(Apache-2.0) · Gemma 4 12B(Apache-2.0)
       Qwen3.5·Gemma 4는 사고 모드 켬/끔을 모두 잰다. Phi-4-reasoning은 항상 사고한다.
산출: 05_judge/p50/ (prompts.jsonl, out_<cfg>.jsonl, report.md, selection.json)
실행: python -m kocef.judge.select_base [--configs ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import subprocess
import sys

import numpy as np

from ..common import CONV_DOMAINS, DOC_DOMAINS, SEED, read_jsonl, stage_dir, write_json, write_jsonl
from ..eval.metrics import auc, spearman
from .prompt import aggregate, build_user_prompt, conv_context, messages, parse_output

CONFIGS = {
    "qwen3.5-9b_nothink": ("Qwen/Qwen3.5-9B", "off", 700),
    "qwen3.5-9b_think": ("Qwen/Qwen3.5-9B", "on", 4000),
    "gemma-4-12b_nothink": ("google/gemma-4-12B-it", "off", 700),
    "gemma-4-12b_think": ("google/gemma-4-12B-it", "on", 4000),
    "phi-4-reasoning": ("microsoft/Phi-4-reasoning", "native", 4000),
}
LICENSE = {"Qwen/Qwen3.5-9B": "Apache-2.0", "google/gemma-4-12B-it": "Apache-2.0", "microsoft/Phi-4-reasoning": "MIT"}
OUTCOME_ORD = {"만족": 4, "추가 상담 필요": 3, "해결 불가": 2, "미흡": 1}


def pick_turns(dialog, n=3):
    T = dialog["turns"]
    cand = [i for i, t in enumerate(T) if t["spk"] == "상담사" and len(t["text"].replace(" ", "")) >= 12 and i > 0]
    if not cand:
        return []
    out = []
    for q in (0.3, 0.55, 0.8)[:n]:
        tgt = q * len(T)
        i = min(cand, key=lambda x: abs(x - tgt))
        if i not in out:
            out.append(i)
    return out


def build_sample(seed=SEED, n_conv=40, n_doc=60):
    from ..grounding.bundle import Grounder
    rng = random.Random(seed)
    dialogs = [d for d in read_jsonl(stage_dir("01_corpus") / "dialogs.jsonl") if d["split"] == "dev"]
    by = collections.defaultdict(list)
    for d in dialogs:
        by[(d["domain"], d["상담결과"] == "만족")].append(d)
    rows, meta = [], {}
    g = Grounder()
    for dom in CONV_DOMAINS + DOC_DOMAINS:
        n = n_conv if dom in CONV_DOMAINS else n_doc
        for sat in (True, False):
            pool = sorted(by[(dom, sat)], key=lambda x: x["dialog_id"])
            rng.shuffle(pool)
            for d in pool[: n // 2]:
                meta[d["dialog_id"]] = {"domain": dom, "modality": d["modality"], "outcome": d["상담결과"]}
                if d["modality"] == "대화형":
                    for ti in pick_turns(d):
                        ctx, after = conv_context(d, ti)
                        up = build_user_prompt("대화형", d["turns"][ti]["text"], context=ctx, after=after)
                        rows.append({"id": f"{d['dialog_id']}#t{ti}", "dialog_id": d["dialog_id"], "messages": messages(up)})
                else:
                    doc = d["doc"]
                    ev, hints, _ = g.bundle(doc["a_raw"], doc["q"], doc["title"])
                    up = build_user_prompt("문서형", doc["a"], question=doc["q"], title=doc["title"], evidence=ev,
                                           citations_hint=hints)
                    rows.append({"id": f"{d['dialog_id']}#a", "dialog_id": d["dialog_id"], "messages": messages(up)})
    return rows, meta


def evaluate(out_path, meta):
    outs = list(read_jsonl(out_path))
    per_d = collections.defaultdict(list)
    valid = 0
    for o in outs:
        lab = parse_output(o["text"])
        did = o["id"].split("#")[0]
        if lab is not None:
            valid += 1
            a = aggregate(lab)
            if a is not None:
                per_d[did].append(a)
    res = {"json_valid": round(valid / max(len(outs), 1), 4),
           "mean_out_tokens": round(float(np.mean([o["n_out_tokens"] for o in outs])), 1),
           "truncated": round(float(np.mean([o["finish_reason"] == "length" for o in outs])), 4)}
    for mod in ("대화형", "문서형"):
        ds = [d for d in per_d if meta[d]["modality"] == mod]
        y = [int(meta[d]["outcome"] == "만족") for d in ds]
        s = [float(np.mean(per_d[d])) for d in ds]
        o = [OUTCOME_ORD.get(meta[d]["outcome"], 0) for d in ds]
        res[mod] = {"n_dialogs": len(ds), "auc": round(auc(y, s), 4) if len(set(y)) > 1 else None,
                    "rho": round(spearman(o, s), 4) if len(ds) > 2 else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--py", default=sys.executable)
    args = ap.parse_args()
    out = stage_dir("05_judge/p50")
    pp = out / "prompts.jsonl"
    if not pp.exists():
        rows, meta = build_sample()
        write_jsonl(pp, rows)
        write_json(out / "sample_meta.json", meta)
    meta = json.load(open(out / "sample_meta.json", encoding="utf-8"))
    results = {}
    for name in args.configs:
        model, think, mt = CONFIGS[name]
        op = out / f"out_{name}.jsonl"
        if not op.exists():
            cmd = [args.py, "-m", "kocef.judge.vllm_run", "--model", model, "--inp", str(pp), "--out", str(op),
                   "--think", think, "--max-tokens", str(mt), "--max-model-len", "16384"]
            print("RUN", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        r = evaluate(op, meta)
        r["speed"] = json.load(open(str(op) + ".meta.json"))
        r["license"] = LICENSE[model]
        r["model"], r["think"] = model, think
        results[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    write_json(out / "results.json", results)

    # H3 자동 대리 — 선택 규칙: JSON 준수 ≥ 0.95인 설정 중 (대화형 AUC + 문서형 AUC)/2 최대,
    # 0.02 이내 동률이면 처리 속도(건당 시간)가 빠른 쪽. 라이선스는 모두 허용적(MIT·Apache-2.0).
    def score(r):
        a = [r[m]["auc"] or 0.5 for m in ("대화형", "문서형")]
        return float(np.mean(a))
    ok = {k: v for k, v in results.items() if v["json_valid"] >= 0.95} or results
    best = max(ok, key=lambda k: score(ok[k]))
    near = [k for k in ok if score(ok[best]) - score(ok[k]) <= 0.02]
    sec = lambda k: ok[k]["speed"]["seconds"]
    chosen = min(near, key=sec)
    sel = {"chosen_config": chosen, "base_model": results[chosen]["model"], "think": results[chosen]["think"],
           "rule": "JSON 준수 ≥0.95 → 평균 AUC 최대, 0.02 이내면 더 빠른 설정", "scores": {k: round(score(v), 4) for k, v in results.items()},
           "not_selected_models": sorted({v["model"] for v in results.values()} - {results[chosen]["model"]}),
           "approval": "H3 자동 대리(D-07) — 사람 승인 아님"}
    write_json(out / "selection.json", sel)
    L = ["# P5.0 베이스 선정 (학습 없음, 앵커 dev셋)", "",
         f"표본: 대화형 4도메인 × 40대화(만족 20/비만족 20) × 3턴, 문서형 2도메인 × 60건(30/30). 대화 단위 집계 = 턴별 4차원 평균의 평균.", "",
         "| 설정 | 라이선스 | JSON 준수 | 잘림 | 평균 출력 토큰 | 소요(초) | 대화형 AUC | 대화형 ρ | 문서형 AUC | 문서형 ρ |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in results.items():
        L.append(f"| {k} | {r['license']} | {r['json_valid']} | {r['truncated']} | {r['mean_out_tokens']} | {r['speed']['seconds']} | "
                 f"{r['대화형']['auc']} | {r['대화형']['rho']} | {r['문서형']['auc']} | {r['문서형']['rho']} |")
    L += ["", f"**선정: {chosen}** ({sel['rule']}). 채택되지 않은 모델 {sel['not_selected_models']}은 학습에 쓰지 않는 외부 모델로 "
          "P4 자연 발생 오류 수집과 P7-8 대체 응답기에만 쓴다.", "", "H3(베이스·라이선스 승인)는 사람 대신 위 규칙으로 정했다(D-07)."]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(sel, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
