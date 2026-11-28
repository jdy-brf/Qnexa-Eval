"""P4 보강 라운드(r2) — 1차(P4) 결과가 통과 기준에 못 미친 두 항목을 같은 방법·같은 기준으로 보강한다(D-19).

  ① 일관성 쌍: 1차 풀 밖의 대화형 단위(도메인당 250개)에 규칙(숫자·조건 뒤집기) 또는 LLM 모순 주입 → 교사 채점 → 자동 검수
  ② 자연 발생 오류: 1차 풀 단위에 채택되지 않은 모델(gemma-4-12B-it)로 응답을 더 뽑고(온도 0.9, 시드 3개),
     1차에서 자연 응답을 만들지 않은 풀 단위에는 Phi-4-reasoning 응답도 만든다 → 교사 채점 → 1차와 같은 선별 기준
  ③ 차원 분리 채점(특이성 보조 측정): 4차원을 한 번에 매기면 한 결함이 여러 차원 점수를 끌어내리는 후광 효과가 섞인다.
     표본 쌍의 좋은 쪽·나쁜 쪽을 차원마다 따로(그 차원만 평가하라는 지시) 교사 채점해 특이성을 다시 잰다.

실행: python -m kocef.counterfactual.round2 --step prepare|generate|collect|teacher  (이후 build --step finalize)
산출(04_counterfactual/work/): r2_*.jsonl — finalize가 1차 파일과 함께 읽는다.
"""
from __future__ import annotations

import argparse
import collections
import json
import random

from ..common import CONV_DOMAINS, DIMS, SEED, read_json, read_jsonl, write_jsonl
from ..judge.prompt import conv_context
from . import build as B
from . import llm_tasks as LT
from . import rules as R

R2_NAT_SAMPLES = 3
R2_CONS_PER_DOMAIN = 250
ISO_PER_PATH = 150


def iso_instruction(dim, modality):
    dims = [d for d in DIMS if not (d == "일관성" and modality == "문서형")]
    others = ", ".join(d for d in dims if d != dim)
    return (f"\n\n[이번 채점 범위 — 차원 하나만]\n이번에는 **{dim}** 한 차원만 평가한다. {others}에 문제가 있어도 {dim} 점수에 반영하지 않는다"
            f"(각 차원은 서로 독립이다). 출력은 JSON 한 줄: {{\"{dim}\": {{\"status\": \"score\"|\"판정불가\"|\"해당없음\", \"score\": 1~5 또는 null}}}}")


def prepare(D, rng):
    w = B.W()
    if (w / "r2_natural_requests.jsonl").exists():
        return
    pools = read_json(w / "pools.json")
    conv_pool = [D.units[x] for x in pools["conv"] if x in D.units]
    doc_pool = [D.units[x] for x in pools["doc"] if x in D.units]
    r1_nat = {r["id"].split("|", 1)[1] for r in read_jsonl(w / "natural_requests.jsonl")}
    nat, phi = [], []
    for u in conv_pool + doc_pool:
        if u["modality"] == "대화형":
            ctx, _ = conv_context(D.dialogs[u["dialog_id"]], u["turn_index"])
            m = LT.natural_conv(ctx, B.DOMAIN_HINT[u["domain"]])
        else:
            m = LT.natural_doc(u["question"], u.get("title", ""), B.ORG_HINT[u["domain"]])
        for k in range(R2_NAT_SAMPLES):
            nat.append({"id": f"nat2|{u['unit_id']}|{k}", "messages": m, "seed": SEED + 101 + k})
        if u["unit_id"] not in r1_nat:
            phi.append({"id": f"nat2|{u['unit_id']}|p", "messages": m})
    # 일관성 — 1차 풀 밖 단위, 대화당 1턴
    pool_ids = set(pools["conv"])
    pairs, gen = [], []
    for dom in CONV_DOMAINS:
        cand = sorted([u for u in D.units.values() if u["domain"] == dom and u["unit_id"] not in pool_ids
                       and u["modality"] == "대화형" and B.conv_ok(u, D.dialogs[u["dialog_id"]])], key=lambda x: x["unit_id"])
        rng.shuffle(cand)
        used, n = set(), 0
        for u in cand:
            if u["dialog_id"] in used:
                continue
            used.add(u["dialog_id"])
            d = D.dialogs[u["dialog_id"]]
            c = R.consistency_conv(u, d, rng)
            if c and c[0] and c[0].strip() != u["response"].strip():
                bad, p = c[0], c[1]
                pairs.append({"pair_id": f"{u['unit_id']}|{p['dimension']}|{p['type']}", "unit_id": u["unit_id"], "dialog_id": u["dialog_id"],
                              "domain": u["domain"], "org": u["org"], "modality": u["modality"], "split": u["split"],
                              "dimension": p["dimension"], "response_good": u["response"], "response_bad": bad, "perturbation": p,
                              "source": "research", "round": 2})
            else:
                ctx, _ = conv_context(d, u["turn_index"])
                s = B.pick_strength(rng)
                gen.append({"id": f"cons|{u['unit_id']}|{s}", "task": "consistency_llm", "messages": LT.consistency_llm(ctx, u["response"], s)})
            n += 1
            if n >= R2_CONS_PER_DOMAIN:
                break
    write_jsonl(w / "r2_natural_requests.jsonl", nat)
    write_jsonl(w / "r2_natural_requests_phi.jsonl", phi)
    write_jsonl(w / "r2_rule_pairs.jsonl", pairs)
    write_jsonl(w / "r2_gen_requests.jsonl", gen)
    print("r2 prepare:", len(nat), "natural(gemma);", len(phi), "natural(phi);", len(pairs), "rule cons pairs;", len(gen), "LLM cons requests")


def generate():
    w = B.W()
    models = read_json(w / "natural_models.json")
    B.run_vllm(B.TEACHER, w / "r2_gen_requests.jsonl", w / "r2_gen_out.jsonl", max_tokens=1500, temperature=0.7)
    for m in models:
        tag = m.split("/")[-1]
        if "Phi-4" in m:
            B.run_vllm(m, w / "r2_natural_requests_phi.jsonl", w / f"r2_natural_out_{tag}.jsonl", think="native", max_tokens=2500, temperature=0.7)
        else:
            B.run_vllm(m, w / "r2_natural_requests.jsonl", w / f"r2_natural_out_{tag}.jsonl", think="off", max_tokens=700, temperature=0.9)


def collect(D, rng):
    w = B.W()
    if (w / "r2_teacher_requests.jsonl").exists():
        return
    from ..grounding.bundle import Grounder
    pairs = list(read_jsonl(w / "r2_rule_pairs.jsonl"))
    bad_parse = collections.Counter()
    for o in read_jsonl(w / "r2_gen_out.jsonl"):
        _, uid, s = o["id"].split("|")
        u = D.units[uid]
        j = LT.parse_json(o["text"])
        if not j or not j.get("bad"):
            bad_parse["cons"] += 1
            continue
        bad = LT.clean_generated(j["bad"])
        if bad.strip() == u["response"].strip() or len(bad) < 5:
            bad_parse["cons_unchanged"] += 1
            continue
        p = R.pert("일관성", "llm_contradict_earlier", s, ["일관성"], generator=B.TEACHER_ID, note=str(j.get("contradicts") or "")[:200])
        pairs.append({"pair_id": f"{uid}|일관성|llm_contradict_earlier", "unit_id": uid, "dialog_id": u["dialog_id"], "domain": u["domain"],
                      "org": u["org"], "modality": u["modality"], "split": u["split"], "dimension": "일관성", "response_good": u["response"],
                      "response_bad": bad, "perturbation": p, "source": "research", "round": 2})
    write_jsonl(w / "r2_candidate_pairs.jsonl", pairs)
    nat = []
    for m in read_json(w / "natural_models.json"):
        tag = m.split("/")[-1]
        for o in read_jsonl(w / f"r2_natural_out_{tag}.jsonl"):
            _, uid, k = o["id"].split("|")
            txt = LT.clean_generated(o["text"])
            if "<|channel>" in txt or len(txt) < 5 or o.get("finish_reason") == "length":
                continue
            nat.append({"unit_id": uid, "model": m, "response": txt, "sample": f"r2{k}"})
    write_jsonl(w / "r2_natural_candidates.jsonl", nat)
    # 이미 교사 채점이 있는 응답은 다시 채점하지 않는다
    have = {o["id"] for o in read_jsonl(w / "teacher_out.jsonl")}
    jobs, seen = [], set(have)

    def addreq(uid, resp, raw=None):
        k = B.rkey(uid, resp)
        if k not in seen:
            seen.add(k)
            jobs.append((uid, resp, k, raw))
    for p in pairs:
        u = D.units[p["unit_id"]]
        addreq(p["unit_id"], u["response"], u["response_raw"])
        addreq(p["unit_id"], p["response_bad"])
    for n in nat:
        u = D.units[n["unit_id"]]
        addreq(n["unit_id"], u["response"], u["response_raw"])
        addreq(n["unit_id"], n["response"])
    B._D, B._G = D, Grounder()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(14) as pool:
        reqs = pool.map(B._teacher_job, jobs, chunksize=50)
    # 차원 분리 채점 표본 — 1차 연구 모드 쌍(교사 채점 있음), 경로(양식·차원)마다 ISO_PER_PATH개
    allp = [p for p in read_jsonl(B.stage_dir("04_counterfactual") / "pairs_all.jsonl")
            if p["source"] == "research" and p.get("auto_review") in ("pass", "fail")]
    by_path = collections.defaultdict(list)
    for p in allp:
        by_path[(p["modality"], p["dimension"])].append(p)
    sample = []
    for k in sorted(by_path):
        ps = sorted(by_path[k], key=lambda p: p["pair_id"])
        rng.shuffle(ps)
        sample += ps[:ISO_PER_PATH]
    need = {}
    for p in sample:
        need[p["label_good"]] = p["modality"]
        need[p["label_bad"]] = p["modality"]
    iso = []
    for r in read_jsonl(w / "teacher_requests.jsonl"):
        mod = need.get(r["id"])
        if mod is None:
            continue
        for d in DIMS:
            if d == "일관성" and mod == "문서형":
                continue
            msgs = [dict(m) for m in r["messages"]]
            msgs[-1]["content"] = msgs[-1]["content"] + iso_instruction(d, mod)
            iso.append({"id": f"iso|{d}|{r['id']}", "messages": msgs, "unit_id": r["unit_id"]})
    write_jsonl(w / "r2_iso_sample.jsonl", [{"pair_id": p["pair_id"], "modality": p["modality"], "dimension": p["dimension"],
                                             "expected": p["perturbation"]["expected_dims"], "label_good": p["label_good"],
                                             "label_bad": p["label_bad"]} for p in sample])
    write_jsonl(w / "r2_teacher_requests.jsonl", reqs + iso)
    print("r2 collect:", len(pairs), "cons candidate pairs;", len(nat), "natural candidates;", len(reqs), "teacher requests;",
          len(iso), "isolated-dimension requests; parse fails", dict(bad_parse))


def teacher():
    w = B.W()
    try:
        B.run_vllm(B.TEACHER, w / "r2_teacher_requests.jsonl", w / "r2_teacher_out.jsonl", max_tokens=700, temperature=0.0,
                   extra=("--kv-cache-dtype", "fp8", "--gpu-mem", "0.92", "--max-num-seqs", "512"))
    except Exception:
        print("FP8 KV 실패 — 기본 설정으로 다시", flush=True)
        B.run_vllm(B.TEACHER, w / "r2_teacher_requests.jsonl", w / "r2_teacher_out.jsonl", max_tokens=700, temperature=0.0)


def parse_iso(text, dim):
    j = LT.parse_json(text)
    if not isinstance(j, dict):
        return None
    x = j.get(dim, j)
    if not isinstance(x, dict):
        return None
    st, sc = str(x.get("status", "")), x.get("score")
    if isinstance(sc, (int, float)) and 1 <= sc <= 5 and st in ("score", "", str(int(sc))):
        return {"status": "score", "score": int(sc)}
    if st.isdigit() and 1 <= int(st) <= 5:
        return {"status": "score", "score": int(st)}
    if st in ("판정불가", "해당없음"):
        return {"status": st, "score": None}
    return None


def isolated_specificity():
    """차원 분리 채점으로 잰 차원 특이성(경로별·전체). finalize가 checks.json에 싣는다."""
    w = B.W()
    p_out = w / "r2_teacher_out.jsonl"
    if not p_out.exists() or not (w / "r2_iso_sample.jsonl").exists():
        return None
    lab = collections.defaultdict(dict)
    for o in read_jsonl(p_out):
        if not o["id"].startswith("iso|"):
            continue
        _, d, key = o["id"].split("|", 2)
        r = parse_iso(o["text"], d)
        if r is not None:
            lab[key][d] = r
    agg = collections.defaultdict(collections.Counter)
    for s in read_jsonl(w / "r2_iso_sample.jsonl"):
        lg, lb = lab.get(s["label_good"], {}), lab.get(s["label_bad"], {})
        if not lg or not lb:
            continue
        ok, strict, lenient = B.specificity(lg, lb, s["expected"], s["modality"])
        k = f"{s['modality']}|{s['dimension']}"
        for kk in (k, "_all"):
            agg[kk]["n"] += 1
            agg[kk]["intended"] += ok
            agg[kk]["strict"] += strict
            agg[kk]["lenient"] += lenient
            agg[kk]["strict_given_intended"] += strict if ok else 0
    return {k: {"n": v["n"], "intended": round(v["intended"] / max(v["n"], 1), 4), "strict": round(v["strict"] / max(v["n"], 1), 4),
                "lenient": round(v["lenient"] / max(v["n"], 1), 4),
                "strict_among_intended": round(v["strict_given_intended"] / max(v["intended"], 1), 4)} for k, v in sorted(agg.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["prepare", "generate", "collect", "teacher", "all"])
    a = ap.parse_args()
    steps = ["prepare", "generate", "collect", "teacher"] if a.step == "all" else [a.step]
    D = None
    rng = random.Random(SEED + 2)
    for s in steps:
        if s in ("prepare", "collect") and D is None:
            D = B.Data()
        {"prepare": lambda: prepare(D, rng), "generate": generate, "collect": lambda: collect(D, rng), "teacher": teacher}[s]()


if __name__ == "__main__":
    main()
