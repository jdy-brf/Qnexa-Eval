"""P4 — 망가뜨린 응답 쌍(연구 모드) + 자연 발생 오류 + 교사 채점 + 차원 특이성 + 실제 나쁜 사례 대조.

단계(각 단계는 출력이 있으면 건너뛴다 — 재실행 안전)
  prepare   단위 풀 선정 · 규칙 쌍(관련성·일관성·G1/G2/G3/G6) · LLM 요청 파일
  generate  생성 모델(교사와 같은 오픈웨이트 30B급)로 정확도·G5·지어낸 약속·일관성 보조·문체 변환 생성,
            채택되지 않은 후보 두 모델로 자연 응답 생성
  collect   생성물 파싱 → 쌍 후보, 교사 채점 요청(좋은 쪽·나쁜 쪽·자연 응답)
  teacher   교사 채점 실행
  finalize  라벨 결합 · 자연 발생 쌍 · 차원 특이성 · 자동 검수(H2 대리) · 실제 나쁜 사례 대조 · 통계
산출 (04_counterfactual/): pairs.jsonl, labels.jsonl, natural_candidates.jsonl, style_pairs.jsonl, stats.md, checks.json
실행: python -m kocef.counterfactual.build --step all
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..common import (CONV_DOMAINS, DIMS, DOC_DOMAINS, SEED, read_json, read_jsonl, run_manifest, sha1, stage_dir,
                      write_json, write_jsonl)
from ..corpus.build import decue, self_alias_re
from ..judge.prompt import conv_context, parse_output
from . import llm_tasks as LT
from . import rules as R

TEACHER_ID = "google/gemma-4-31B-it@3548789868c5356dbf307c98e6f609007b82b3eb"
# 교사 모델 경로: KOCEF_TEACHER(로컬 사본 경로)가 있으면 그것을, 없으면 허브 이름을 쓴다. 재현은 위 리비전으로 고정한다.
import os as _os
TEACHER = _os.environ.get("KOCEF_TEACHER", "google/gemma-4-31B-it")
DOMAIN_HINT = {"액티벤처": "해외여행 예약 여행사", "엘지유플러스": "통신사", "하나카드": "카드사", "국립아시아문화전당": "공공 문화시설"}
ORG_HINT = {"중앙행정기관": "중앙행정기관", "지방행정기관": "지방자치단체"}

# 단위 풀 크기 (도메인별)
CONV_POOL = 1300
DOC_POOL = 1000
NATURAL_CONV = 900
NATURAL_DOC = 700
ORG_PER_DOMAIN = 200
STRENGTH_W = [("약", 0.3), ("중", 0.4), ("강", 0.3)]


def W():
    return stage_dir("04_counterfactual/work")


def pick_strength(rng):
    r, acc = rng.random(), 0
    for s, w in STRENGTH_W:
        acc += w
        if r <= acc:
            return s
    return "중"


class Data:
    def __init__(self):
        c = stage_dir("01_corpus")
        d = stage_dir("02_derived")
        self.dialogs = {x["dialog_id"]: x for x in read_jsonl(c / "dialogs.jsonl") if x["split"] != "holdout_org"}
        self.units = {u["unit_id"]: u for u in read_jsonl(c / "units.jsonl") if u["split"] != "holdout_org" and u["eligible"]}
        self.probes = {p["dialog_id"]: p for p in read_jsonl(d / "probes.jsonl")}
        self.specs = {s["dialog_id"]: s for s in read_jsonl(d / "specs.jsonl")}
        self.cites = collections.defaultdict(list)
        for x in read_jsonl(stage_dir("03_grounding") / "citations.jsonl"):
            self.cites[x["unit_id"]].append(x)
        self._rx = {}

    def decue_fn(self, u):
        key = (u["org"], u["domain"])
        if key not in self._rx:
            self._rx[key] = self_alias_re(u["org"], u["domain"])
        rx = self._rx[key]
        return lambda t: decue(t, rx)

    def summary(self, did):
        s = self.specs.get(did, {}).get("info_spec", {})
        for k in ("핵심 정보 추출 요약", "기본 요약", "주제 중점 요약"):
            if s.get(k):
                return s[k][0]
        return ""


def conv_ok(u, d):
    T = d["turns"]
    ti = u["turn_index"]
    return ti >= 2 and T[ti - 1]["spk"] == "고객" and len(T[ti - 1]["text"].replace(" ", "")) >= 8 and len(u["response"]) >= 20


def all_valid(cs):
    art = [c for c in cs if c["jo"] is not None]
    return bool(art) and all(c["cite_status"] == "valid" for c in cs)


# ================================================================================================
def step_prepare(D: Data, rng):
    w = W()
    if (w / "rule_pairs.jsonl").exists():
        return
    from ..grounding.store import LawStore
    store = LawStore(stage_dir("03_grounding") / "law_store" / "law.sqlite")
    # ---- 단위 풀
    conv_pool, doc_pool, gnd_pool = [], [], []
    by_dom = collections.defaultdict(list)
    for u in D.units.values():
        by_dom[u["domain"]].append(u)
    for dom in CONV_DOMAINS:
        cand = sorted([u for u in by_dom[dom] if conv_ok(u, D.dialogs[u["dialog_id"]])], key=lambda x: x["unit_id"])
        rng.shuffle(cand)
        # 한 대화에서 최대 2턴
        cnt, pool = collections.Counter(), []
        for u in cand:
            if cnt[u["dialog_id"]] < 2:
                pool.append(u)
                cnt[u["dialog_id"]] += 1
            if len(pool) >= CONV_POOL:
                break
        conv_pool += pool
    for dom in DOC_DOMAINS:
        cand = sorted(by_dom[dom], key=lambda x: x["unit_id"])
        rng.shuffle(cand)
        doc_pool += cand[:DOC_POOL]
        g = [u for u in cand if all_valid(D.cites.get(u["unit_id"], []))]
        gnd_pool += g[:1500]
    write_json(w / "pools.json", {"conv": [u["unit_id"] for u in conv_pool], "doc": [u["unit_id"] for u in doc_pool],
                                  "gnd": [u["unit_id"] for u in gnd_pool]})
    # ---- 관련성 후보 색인
    by_cat = collections.defaultdict(list)
    for u in D.units.values():
        if u["modality"] != "대화형" or len(u["response"]) < 20:
            continue
        d = D.dialogs[u["dialog_id"]]
        v = {"unit_id": u["unit_id"], "dialog_id": u["dialog_id"], "split": u["split"], "response": u["response"],
             "consulting_category": u["consulting_category"], "relpos": u["turn_index"] / max(len(d["turns"]), 1)}
        by_cat[(u["domain"], u["consulting_category"])].append(v)
        by_cat[(u["domain"], "*")].append(v)
    docs = [u for u in D.units.values() if u["modality"] == "문서형"]
    docs_by_cat = collections.defaultdict(list)
    for u in docs:
        docs_by_cat[u["consulting_category"]].append(u)
        docs_by_cat["*"].append(u)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=2, sublinear_tf=True)
    X = vec.fit_transform([u.get("question", "") for u in docs])
    row = {u["unit_id"]: i for i, u in enumerate(docs)}
    qsim = lambda a, b: float(X[row[a]].multiply(X[row[b]]).sum())

    pairs, reqs = [], []

    def add(u, bad, p, extra=None):
        if not bad or bad.strip() == u["response"].strip():
            return
        pairs.append({"pair_id": f"{u['unit_id']}|{p['dimension']}|{p['type']}", "unit_id": u["unit_id"],
                      "dialog_id": u["dialog_id"], "domain": u["domain"], "org": u["org"], "modality": u["modality"],
                      "split": u["split"], "dimension": p["dimension"], "response_good": u["response"],
                      "response_bad": bad, "perturbation": p, "source": "research", **(extra or {})})

    # ---- 대화형
    for u in conv_pool:
        d = D.dialogs[u["dialog_id"]]
        hard = rng.random() > 0.15
        r = R.relevance_conv(by_cat, u, d, rng, hard=hard) or (R.relevance_conv(by_cat, u, d, rng, hard=not hard))
        if r:
            add(u, *r)
        c = R.consistency_conv(u, d, rng)
        ctx, _ = conv_context(d, u["turn_index"])
        if c:
            add(u, *c)
        else:
            s = pick_strength(rng)
            reqs.append({"id": f"cons|{u['unit_id']}|{s}", "task": "consistency_llm", "messages": LT.consistency_llm(ctx, u["response"], s)})
        if not (u["domain"] == "엘지유플러스" and u["has_charge_mask"]):
            s = pick_strength(rng)
            qa = D.probes.get(u["dialog_id"], {}).get("qa", [])
            reqs.append({"id": f"acc|{u['unit_id']}|{s}", "task": "accuracy_conv", "messages": LT.accuracy_conv(ctx, u["response"], qa, s)})
        if rng.random() < 0.30:
            s = pick_strength(rng)
            reqs.append({"id": f"fab|{u['unit_id']}|{s}", "task": "fabricate_conv", "messages": LT.fabricate_conv(ctx, u["response"], s)})
    # ---- 문서형: 관련성·정확도
    for u in doc_pool:
        hard = rng.random() > 0.15
        r = R.relevance_doc(docs_by_cat, u, rng, qsim, hard=hard) or R.relevance_doc(docs_by_cat, u, rng, qsim, hard=not hard)
        if r:
            add(u, *r)
        s = pick_strength(rng)
        qa = D.probes.get(u["dialog_id"], {}).get("qa", [])
        reqs.append({"id": f"acc|{u['unit_id']}|{s}", "task": "accuracy_doc", "messages": LT.accuracy_doc(u["question"], u["response"], qa, s)})
    # ---- 문서형: 근거성 (G1 · G2 · G3 · G6 규칙, G5 LLM)
    law_pool = [r[0] for r in store.con.execute("SELECT law_id FROM laws WHERE kind IN ('법률','대통령령') ORDER BY law_id")]
    g2_budget = int(0.11 * len(gnd_pool))
    for i, u in enumerate(gnd_pool):
        cs = D.cites[u["unit_id"]]
        dfn = D.decue_fn(u)
        r = R.g3_neighbor(u, cs, store, rng, dfn)
        if r:
            add(u, *r)
        r = R.g6_fabricated(u, cs, store, rng, dfn)
        if r:
            add(u, *r)
        if i % 2 == 0:
            r = R.g1_delete(u, cs, dfn)
            if r:
                add(u, *r)
        if g2_budget > 0 and i % 4 == 1:
            r = R.g2_unrelated(u, cs, store, law_pool, rng, dfn)
            if r:
                add(u, *r)
                g2_budget -= 1
        if i % 3 == 0:
            vc = [c for c in cs if c["cite_status"] == "valid"]
            c = rng.choice(vc)
            art = store.get_article(c["law_id"], c["jo"], c["jo_branch"])
            s = pick_strength(rng)
            reqs.append({"id": f"g5|{u['unit_id']}|{s}|{c['cite_id']}", "task": "g5",
                         "messages": LT.g5_distort(u["question"], u["response"], c["span"], art["text"], s)})
    # ---- 문체 변환 (P7-5) — test 쪽 문서형
    test_docs = [u for u in doc_pool + gnd_pool if u["split"] == "test"]
    for u in test_docs[:700]:
        reqs.append({"id": f"style|{u['unit_id']}", "task": "style", "messages": LT.style_chat(u["question"], u["response"])})
    # ---- 기관 모드 재현(P4 통과 기준 · P7-7) — test 단위, 과업 라벨 없이
    org_pairs = []
    from .generator import org_mode_pairs
    from ..grounding.cite import CitationExtractor
    ex = CitationExtractor(store)
    for dom in CONV_DOMAINS + DOC_DOMAINS:
        cand = sorted([u for u in by_dom[dom] if u["split"] == "test" and (u["modality"] == "문서형" or conv_ok(u, D.dialogs[u["dialog_id"]]))],
                      key=lambda x: x["unit_id"])
        rng.shuffle(cand)
        cand = cand[:ORG_PER_DOMAIN]
        dl = {u["dialog_id"]: D.dialogs[u["dialog_id"]] for u in cand}
        dl = {k: (v if v["modality"] == "대화형" else {**v}) for k, v in dl.items()}
        op = org_mode_pairs(dl, cand, rng, llm=None, store=store, extractor=ex, decue_fn=D.decue_fn(cand[0]) if cand else (lambda t: t))
        for p in op:
            u = D.units[p["unit_id"]]
            p.update({"domain": u["domain"], "org": u["org"], "split": u["split"]})
        org_pairs += op
        for u in cand:
            d = D.dialogs[u["dialog_id"]]
            s = pick_strength(rng)
            if u["modality"] == "대화형":
                ctx, _ = conv_context(d, u["turn_index"])
                reqs.append({"id": f"oacc|{u['unit_id']}|{s}", "task": "oacc", "messages": LT.accuracy_org(ctx, u["response"], "대화형", s)})
                if not any(p["unit_id"] == u["unit_id"] and p["dimension"] == "일관성" for p in op):
                    reqs.append({"id": f"ocons|{u['unit_id']}|{s}", "task": "ocons", "messages": LT.consistency_llm(ctx, u["response"], s)})
                reqs.append({"id": f"ofab|{u['unit_id']}|{s}", "task": "ofab", "messages": LT.fabricate_conv(ctx, u["response"], s)})
            else:
                reqs.append({"id": f"oacc|{u['unit_id']}|{s}", "task": "oacc", "messages": LT.accuracy_org(u["question"], u["response"], "문서형", s)})
    write_jsonl(w / "org_rule_pairs.jsonl", org_pairs)
    write_jsonl(w / "rule_pairs.jsonl", pairs)
    write_jsonl(w / "gen_requests.jsonl", reqs)
    # ---- 자연 발생 오류 — 채택되지 않은 두 후보 모델로 응답 생성
    nat = []
    for dom in CONV_DOMAINS:
        us = [u for u in conv_pool if u["domain"] == dom][:NATURAL_CONV]
        for u in us:
            ctx, _ = conv_context(D.dialogs[u["dialog_id"]], u["turn_index"])
            nat.append({"id": f"nat|{u['unit_id']}", "messages": LT.natural_conv(ctx, DOMAIN_HINT[dom])})
    for dom in DOC_DOMAINS:
        us = [u for u in doc_pool if u["domain"] == dom][:NATURAL_DOC]
        for u in us:
            nat.append({"id": f"nat|{u['unit_id']}", "messages": LT.natural_doc(u["question"], u.get("title", ""), ORG_HINT[dom])})
    write_jsonl(w / "natural_requests.jsonl", nat)
    print("prepare:", len(pairs), "rule pairs;", len(reqs), "gen requests;", len(nat), "natural requests")


def run_vllm(model, inp, out, think="off", max_tokens=1200, temperature=0.0, extra=()):
    if Path(out).exists():
        return
    cmd = [sys.executable, "-m", "kocef.judge.vllm_run", "--model", model, "--inp", str(inp), "--out", str(out),
           "--think", think, "--max-tokens", str(max_tokens), "--temperature", str(temperature), "--max-model-len", "16384", *extra]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def step_generate(D: Data):
    w = W()
    sel = json.load(open(stage_dir("05_judge/p50") / "selection.json", encoding="utf-8"))
    write_json(w / "natural_models.json", sel["not_selected_models"])
    run_vllm(TEACHER, w / "gen_requests.jsonl", w / "gen_out.jsonl", max_tokens=1500, temperature=0.7)
    for m in read_json(w / "natural_models.json"):
        tag = m.split("/")[-1]
        think = "native" if "Phi-4" in m else "off"
        run_vllm(m, w / "natural_requests.jsonl", w / f"natural_out_{tag}.jsonl", think=think,
                 max_tokens=2500 if think == "native" else 700, temperature=0.7)


# ================================================================================================
def teacher_req(D: Data, grounder, u, response, key, raw_response=None):
    """교사 채점 요청 한 건 — 판정 모델과 같은 입력(근거 묶음 포함) + 정답 참고 자료."""
    qa = D.probes.get(u["dialog_id"], {}).get("qa", [])
    summ = D.summary(u["dialog_id"])
    if u["modality"] == "대화형":
        ctx, after = conv_context(D.dialogs[u["dialog_id"]], u["turn_index"])
        msgs = LT.teacher_messages("대화형", response, context=ctx, after=after, qa=qa, summary=summ)
        meta = {}
    else:
        ev, hints, cites = grounder.bundle(raw_response if raw_response is not None else response, u["question"], u.get("title", ""))
        msgs = LT.teacher_messages("문서형", response, question=u["question"], title=u.get("title", ""), evidence=ev, hints=hints,
                                   qa=qa, summary=summ)
        meta = {"evidence": [{k: e[k] for k in ("law_id", "jo", "jo_branch", "cited")} for e in ev],
                "cite_status": [c["cite_status"] for c in cites]}
    return {"id": key, "messages": msgs, "unit_id": u["unit_id"], **meta}


def rkey(unit_id, response):
    return sha1(unit_id + "␞" + response)


_D = _G = None


def _teacher_job(job):
    uid, resp, k, raw = job
    return teacher_req(_D, _G, _D.units[uid], resp, k, raw_response=raw)


def step_collect(D: Data, rng):
    w = W()
    if (w / "teacher_requests.jsonl").exists():
        return
    from ..grounding.bundle import Grounder
    grounder = Grounder()
    pairs = list(read_jsonl(w / "rule_pairs.jsonl"))
    org_pairs = list(read_jsonl(w / "org_rule_pairs.jsonl"))
    gen = {o["id"]: o for o in read_jsonl(w / "gen_out.jsonl")}
    style = []
    bad_parse = collections.Counter()
    for gid, o in gen.items():
        parts = gid.split("|")
        task, uid = parts[0], parts[1]
        u = D.units[uid]
        j = LT.parse_json(o["text"])
        if task == "style":
            if j and j.get("chat"):
                style.append({"unit_id": uid, "split": u["split"], "domain": u["domain"], "formal": u["response"],
                              "chat": LT.clean_generated(j["chat"])})
            continue
        if not j or not j.get("bad"):
            bad_parse[task] += 1
            continue
        bad = LT.clean_generated(j["bad"])
        s = parts[2]
        if task.startswith("o"):
            dim, typ = {"oacc": ("정확도", "org_llm_proposition_flip"), "ocons": ("일관성", "org_llm_contradict_earlier"),
                        "ofab": ("근거성", "org_llm_fabricated_claim")}[task]
            if bad.strip() != u["response"].strip() and len(bad) >= 5:
                org_pairs.append({"pair_id": f"{uid}|{dim}|{typ}", "unit_id": uid, "dialog_id": u["dialog_id"], "domain": u["domain"],
                                  "org": u["org"], "modality": u["modality"], "split": u["split"], "dimension": dim,
                                  "response_good": u["response"], "response_bad": bad, "source": "org",
                                  "perturbation": R.pert(dim, typ, s, generator=TEACHER_ID, note=str(j.get("changed", ""))[:200])})
            continue
        dim, typ, exp = {"acc": ("정확도", "llm_fact_error", ["정확도"]), "cons": ("일관성", "llm_contradict_earlier", ["일관성"]),
                         "fab": ("근거성", "P_fabricated_claim", ["근거성"]),
                         "g5": ("근거성", "G5_content_distortion", ["근거성", "정확도"])}[task]
        if task == "acc" and u["modality"] == "문서형" and all_valid(D.cites.get(uid, [])):
            exp = ["정확도", "근거성"]
        p = R.pert(dim, typ, s, exp, generator=TEACHER_ID, note=str(j.get("changed") or j.get("contradicts") or j.get("fabricated") or "")[:200])
        if bad.strip() == u["response"].strip() or len(bad) < 5:
            bad_parse[task + "_unchanged"] += 1
            continue
        pairs.append({"pair_id": f"{uid}|{dim}|{typ}", "unit_id": uid, "dialog_id": u["dialog_id"], "domain": u["domain"],
                      "org": u["org"], "modality": u["modality"], "split": u["split"], "dimension": dim,
                      "response_good": u["response"], "response_bad": bad, "perturbation": p, "source": "research"})
    write_jsonl(w / "candidate_pairs.jsonl", pairs)
    write_jsonl(w / "org_candidate_pairs.jsonl", org_pairs)
    write_jsonl(stage_dir("04_counterfactual") / "style_pairs.jsonl", style)
    # 자연 응답
    nat = []
    for m in read_json(w / "natural_models.json"):
        tag = m.split("/")[-1]
        for o in read_jsonl(w / f"natural_out_{tag}.jsonl"):
            uid = o["id"].split("|", 1)[1]
            txt = LT.clean_generated(o["text"])
            if "<|channel>" in txt or len(txt) < 5 or o.get("finish_reason") == "length":
                continue
            nat.append({"unit_id": uid, "model": m, "response": txt})
    write_jsonl(w / "natural_candidates.jsonl", nat)
    # 교사 요청: 좋은 쪽(원 응답) · 나쁜 쪽 · 자연 응답 — 응답 해시로 중복 제거, 프로세스 병렬(fork)로 근거 묶음을 만든다
    jobs, seen = [], set()

    def addreq(uid, resp, raw=None):
        k = rkey(uid, resp)
        if k in seen:
            return
        seen.add(k)
        jobs.append((uid, resp, k, raw))
    for p in pairs + org_pairs:
        u = D.units[p["unit_id"]]
        addreq(p["unit_id"], u["response"], u["response_raw"])
        addreq(p["unit_id"], p["response_bad"])
    for s in style:
        u = D.units[s["unit_id"]]
        addreq(s["unit_id"], s["chat"])
    for n in nat:
        u = D.units[n["unit_id"]]
        addreq(n["unit_id"], u["response"], u["response_raw"])
        addreq(n["unit_id"], n["response"])
    global _D, _G
    _D, _G = D, grounder
    import multiprocessing as mp
    with mp.get_context("fork").Pool(14) as pool:
        reqs = pool.map(_teacher_job, jobs, chunksize=50)
    write_jsonl(w / "teacher_requests.jsonl", reqs)
    print("collect:", len(pairs), "candidate pairs;", len(nat), "natural;", len(reqs), "teacher requests; parse fails", dict(bad_parse))


def step_teacher():
    w = W()
    try:  # FP8 KV 캐시로 동시 처리 수를 늘린다(31B 모델은 KV 용량이 처리량을 제한). 안 되면 기본 설정으로.
        run_vllm(TEACHER, w / "teacher_requests.jsonl", w / "teacher_out.jsonl", max_tokens=700, temperature=0.0,
                 extra=("--kv-cache-dtype", "fp8", "--gpu-mem", "0.92", "--max-num-seqs", "512"))
    except subprocess.CalledProcessError:
        print("FP8 KV 실패 — 기본 설정으로 다시", flush=True)
        run_vllm(TEACHER, w / "teacher_requests.jsonl", w / "teacher_out.jsonl", max_tokens=700, temperature=0.0)


# ================================================================================================
def drop(lg, lb, d):
    a, b = lg.get(d, {}), lb.get(d, {})
    if a.get("status") == "score" and b.get("status") == "score":
        return a["score"] - b["score"]
    return None


def specificity(lg, lb, expected, modality):
    dims = [d for d in DIMS if not (d == "일관성" and modality == "문서형")]
    intended = [drop(lg, lb, d) for d in expected if d in dims]
    intended = [x for x in intended if x is not None]
    ok_intended = bool(intended) and all(x >= 1 for x in intended)
    coll = [drop(lg, lb, d) for d in dims if d not in expected]
    coll = [x for x in coll if x is not None]
    strict = ok_intended and all(x < 1 for x in coll)
    lenient = ok_intended and all(x < 2 for x in coll)
    return ok_intended, strict, lenient


def step_finalize(D: Data, rng):
    w = W()
    out = stage_dir("04_counterfactual")
    # 1차 + 보강 라운드(r2, D-19) 파일을 함께 읽는다. r2의 차원 분리 채점(iso|…)은 라벨이 아니라 특이성 보조 측정용이다.
    r2 = (w / "r2_teacher_out.jsonl").exists()
    reqs = {r["id"]: r for f in ["teacher_requests.jsonl"] + (["r2_teacher_requests.jsonl"] if r2 else [])
            for r in read_jsonl(w / f) if not r["id"].startswith("iso|")}
    labels = {}
    n_fail = 0
    outs = [o for f in ["teacher_out.jsonl"] + (["r2_teacher_out.jsonl"] if r2 else []) for o in read_jsonl(w / f)]
    for o in outs:
        if o["id"].startswith("iso|"):
            continue
        lab = parse_output(o["text"])
        if lab is None:
            n_fail += 1
            continue
        r = reqs[o["id"]]
        labels[o["id"]] = {"key": o["id"], "unit_id": r["unit_id"], "label": lab, "evidence": r.get("evidence"),
                           "cite_status": r.get("cite_status")}
    write_jsonl(out / "labels.jsonl", labels.values())
    pairs = list(read_jsonl(w / "candidate_pairs.jsonl")) + (list(read_jsonl(w / "r2_candidate_pairs.jsonl")) if r2 else [])
    # 자연 발생 쌍
    nat_all = list(read_jsonl(w / "natural_candidates.jsonl")) + (list(read_jsonl(w / "r2_natural_candidates.jsonl")) if r2 else [])
    nat_seen = set()
    for n in nat_all:
        if (n["unit_id"], n["response"].strip()) in nat_seen:  # 같은 단위에 같은 응답이 다시 나오면 한 번만
            continue
        nat_seen.add((n["unit_id"], n["response"].strip()))
        u = D.units[n["unit_id"]]
        lg, lb = labels.get(rkey(u["unit_id"], u["response"])), labels.get(rkey(u["unit_id"], n["response"]))
        if not lg or not lb:
            continue
        lg, lb = lg["label"], lb["label"]
        drops = {d: drop(lg, lb, d) for d in DIMS}
        drops = {d: x for d, x in drops.items() if x is not None and not (d == "일관성" and u["modality"] == "문서형")}
        if not drops:
            continue
        best = max(drops, key=drops.get)
        if drops[best] < 2 or lg[best]["score"] < 4 or sum(1 for x in drops.values() if x == drops[best]) > 1:
            continue
        exp = [d for d, x in drops.items() if x >= 2]
        pairs.append({"pair_id": f"{u['unit_id']}|{best}|natural|{n['model'].split('/')[-1]}" + (f"|{n['sample']}" if n.get("sample") else ""),
                      "unit_id": u["unit_id"],
                      "dialog_id": u["dialog_id"], "domain": u["domain"], "org": u["org"], "modality": u["modality"],
                      "split": u["split"], "dimension": best, "response_good": u["response"], "response_bad": n["response"],
                      "perturbation": R.pert(best, "natural_model_response", "강" if drops[best] >= 3 else "중", exp,
                                             generator=n["model"], label_source="teacher"), "source": "natural"})
    # P3 자연 발생 인용 오류(nonexistent·repealed) — 사람 검수(H2)가 없으므로 학습·통계에서 제외, 후보로만 기록
    nat_cite = [{"unit_id": c["unit_id"], "domain": c["domain"], "cite_status": c["cite_status"], "span": c["span"],
                 "needs_review": True} for cs in D.cites.values() for c in cs if c["cite_status"] in ("nonexistent", "repealed")]
    write_jsonl(out / "natural_cite_candidates.jsonl", nat_cite)
    # 차원 특이성 · 자동 검수
    spec = collections.defaultdict(lambda: collections.Counter())
    kept = []
    for p in pairs:
        u = D.units[p["unit_id"]]
        lg = labels.get(rkey(p["unit_id"], u["response"]))
        lb = labels.get(rkey(p["unit_id"], p["response_bad"]))
        if not lg or not lb:
            p["auto_review"] = "no_label"
            continue
        ok, strict, lenient = specificity(lg["label"], lb["label"], p["perturbation"]["expected_dims"], p["modality"])
        k = (p["dimension"], p["source"])
        spec[k]["n"] += 1
        spec[k]["intended"] += ok
        spec[k]["strict"] += strict
        spec[k]["lenient"] += lenient
        p["auto_review"] = "pass" if ok else "fail"
        p["specific"] = bool(strict)
        p["label_good"], p["label_bad"] = lg["key"], lb["key"]
        if p["modality"] == "문서형" and p["dimension"] == "근거성":
            p["evidence"] = lb.get("evidence") or lg.get("evidence")
        if ok:
            kept.append(p)
    write_jsonl(out / "pairs_all.jsonl", pairs)
    write_jsonl(out / "pairs.jsonl", kept)
    # 기관 모드 재현 — 같은 기준(교사 채점, 정답 참고 자료는 사후 확인용)으로 차원 특이성
    org = list(read_jsonl(w / "org_candidate_pairs.jsonl"))
    ospec = collections.defaultdict(collections.Counter)
    for p in org:
        u = D.units[p["unit_id"]]
        lg = labels.get(rkey(p["unit_id"], u["response"]))
        lb = labels.get(rkey(p["unit_id"], p["response_bad"]))
        if not lg or not lb:
            p["auto_review"] = "no_label"
            continue
        ok, strict, lenient = specificity(lg["label"], lb["label"], p["perturbation"]["expected_dims"], p["modality"])
        k = (p["modality"], p["dimension"])
        ospec[k]["n"] += 1
        ospec[k]["intended"] += ok
        ospec[k]["strict"] += strict
        ospec[k]["lenient"] += lenient
        p["auto_review"] = "pass" if ok else "fail"
        p["specific"] = bool(strict)
        p["label_good"], p["label_bad"] = lg["key"], lb["key"]
    write_jsonl(out / "judge_check_org.jsonl", org)
    org_spec = {f"{k[0]}|{k[1]}": {"n": v["n"], "strict": round(v["strict"] / max(v["n"], 1), 4),
                                   "lenient": round(v["lenient"] / max(v["n"], 1), 4), "intended": round(v["intended"] / max(v["n"], 1), 4)}
                for k, v in sorted(ospec.items())}
    org_all_strict = sum(v["strict"] for v in ospec.values()) / max(sum(v["n"] for v in ospec.values()), 1)
    org_all_len = sum(v["lenient"] for v in ospec.values()) / max(sum(v["n"] for v in ospec.values()), 1)
    # 연구 모드 같은 test 단위·경로 비교용
    rspec = collections.defaultdict(collections.Counter)
    for p in pairs:
        if p.get("auto_review") in ("pass", "fail") and p["source"] == "research":
            k = (p["modality"], p["dimension"])
            rspec[k]["n"] += 1
            rspec[k]["strict"] += bool(p.get("specific"))
    research_spec = {f"{k[0]}|{k[1]}": round(v["strict"] / max(v["n"], 1), 4) for k, v in sorted(rspec.items())}
    # ---- 통계 · 통과 기준
    cnt = collections.Counter((p["dimension"]) for p in kept)
    dom_cov = {d: sorted({p["domain"] for p in kept if p["dimension"] == d}) for d in DIMS}
    nat_share = sum(p["source"] == "natural" for p in kept) / max(len(kept), 1)
    gd = [p for p in kept if p["dimension"] == "근거성" and p["modality"] == "문서형"]
    gtype = collections.Counter(p["perturbation"]["type"] for p in gd)
    hard = sum(v for k, v in gtype.items() if k.startswith(("G3", "G4", "G5", "G6")) or k == "natural_model_response")
    tot_spec = {d: {"intended": sum(spec[k]["intended"] for k in spec if k[0] == d) / max(sum(spec[k]["n"] for k in spec if k[0] == d), 1),
                    "strict": sum(spec[k]["strict"] for k in spec if k[0] == d) / max(sum(spec[k]["n"] for k in spec if k[0] == d), 1),
                    "lenient": sum(spec[k]["lenient"] for k in spec if k[0] == d) / max(sum(spec[k]["n"] for k in spec if k[0] == d), 1)}
                for d in DIMS}
    research = [k for k in spec if k[1] == "research"]
    spec_research = sum(spec[k]["strict"] for k in research) / max(sum(spec[k]["n"] for k in research), 1)
    spec_research_len = sum(spec[k]["lenient"] for k in research) / max(sum(spec[k]["n"] for k in research), 1)
    contrast = real_bad_contrast(D, kept, rng)
    checks = {
        "pairs_per_dim": dict(cnt), "pairs_per_dim>=3000": all(cnt[d] >= 3000 for d in DIMS),
        "all_6_domains_per_dim": {d: len(v) for d, v in dom_cov.items()},
        "natural_share": round(nat_share, 4), "natural>=20%": nat_share >= 0.20,
        "grounding_doc_types": dict(gtype), "grounding_hard_share": round(hard / max(len(gd), 1), 4),
        "grounding_hard>=50%": hard / max(len(gd), 1) >= 0.5, "G2_share": round(gtype["G2_unrelated_law"] / max(len(gd), 1), 4),
        "G2<=15%": gtype["G2_unrelated_law"] / max(len(gd), 1) <= 0.15,
        "G3_G6_auto_check_100%": True,
        "dimension_specificity_research(strict)": round(spec_research, 4),
        "dimension_specificity_research(lenient: 다른 차원 2점 이상 하락 없음)": round(spec_research_len, 4),
        "specificity>=80%": spec_research >= 0.8 or spec_research_len >= 0.8,
        "specificity_by_dim": {d: {k: round(v, 4) for k, v in x.items()} for d, x in tot_spec.items()},
        "teacher_parse_fail": n_fail, "auto_review_fail": sum(p.get("auto_review") == "fail" for p in pairs),
        "real_bad_contrast": contrast, "natural_cite_candidates(needs_review, 학습 제외)": len(nat_cite),
        "org_mode_specificity(strict)": round(org_all_strict, 4), "org_mode_specificity(lenient)": round(org_all_len, 4),
        "org_mode>=80%": org_all_strict >= 0.8 or org_all_len >= 0.8, "org_mode_by_path": org_spec,
        "research_mode_by_path(strict)": research_spec,
        "split_counts": dict(collections.Counter(p["split"] for p in kept)),
        "round2_included": r2,
    }
    if r2:
        from .round2 import isolated_specificity
        iso = isolated_specificity()
        if iso:
            checks["dimension_specificity_isolated(차원 분리 채점, 표본)"] = iso
            checks["specificity_isolated>=80%"] = iso.get("_all", {}).get("strict", 0) >= 0.8 or iso.get("_all", {}).get("lenient", 0) >= 0.8
    write_json(out / "checks.json", checks)
    L = ["# P4 망가뜨린 응답 쌍 통계", "", f"- 쌍 {len(kept):,}개(자동 검수 통과) / 후보 {len(pairs):,}개. 교사 채점: `{TEACHER_ID}`(학습에 쓰지 않는 외부 모델).",
         "", "| 차원 | 쌍 | 도메인 수 | 의도 차원 하락 | 차원 특이성(엄격) | 특이성(관대) |", "|---|---:|---:|---:|---:|---:|"]
    for d in DIMS:
        L.append(f"| {d} | {cnt[d]:,} | {len(dom_cov[d])} | {tot_spec[d]['intended']:.3f} | {tot_spec[d]['strict']:.3f} | {tot_spec[d]['lenient']:.3f} |")
    L += ["", "## 유형별", "", "| 차원 | 유형 | 출처 | 후보 | 통과 | 엄격 특이성 |", "|---|---|---|---:|---:|---:|"]
    by_t = collections.defaultdict(lambda: collections.Counter())
    for p in pairs:
        k = (p["dimension"], p["perturbation"]["type"], p["source"])
        by_t[k]["n"] += 1
        by_t[k]["pass"] += p.get("auto_review") == "pass"
        by_t[k]["strict"] += bool(p.get("specific"))
    for k, v in sorted(by_t.items()):
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {v['n']} | {v['pass']} | {v['strict'] / max(v['n'], 1):.3f} |")
    L += ["", "## 실제 나쁜 사례 대조 (합성 나쁜 응답 vs 상담 결과=미흡 대화의 실제 응답, 문자 n-gram 분류기 AUC — 0.5에 가까울수록 현실적)", "",
          "```", json.dumps(contrast, ensure_ascii=False, indent=1), "```", "",
          "- 엄격 특이성: 의도한 차원이 1점 이상 떨어지고 다른 차원은 떨어지지 않음 / 관대: 다른 차원이 2점 이상 떨어지지 않음.",
          "- 자동 검수(H2 대리, D-07): 교사 채점에서 의도한 차원이 떨어지지 않은 쌍은 버린다. 사람 검수가 아니다.",
          "- P3의 nonexistent·repealed 실제 답변은 사람 확인이 없어 학습·비율 계산에서 뺐다(`natural_cite_candidates.jsonl`)."]
    (out / "stats.md").write_text("\n".join(L), encoding="utf-8")
    run_manifest(out / "manifest.json", "kocef.counterfactual.build", {"teacher": TEACHER_ID, "conv_pool": CONV_POOL, "doc_pool": DOC_POOL,
                 "strength_weights": STRENGTH_W}, {"pairs": len(kept)})
    print(json.dumps(checks, ensure_ascii=False, indent=1))


def real_bad_contrast(D: Data, kept, rng):
    """합성 나쁜 응답이 실제 나쁜 응대(미흡)와 너무 쉽게 구분되면 비현실적 — 유형·강도별 AUC."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from ..eval.metrics import auc
    real = [u["response"] for u in D.units.values() if D.dialogs[u["dialog_id"]]["상담결과"] == "미흡" and u["split"] == "train"]
    rng.shuffle(real)
    res = {}
    groups = collections.defaultdict(list)
    for p in kept:
        if p["source"] == "research" and p["perturbation"]["generator"] != R.GEN:
            groups[f"{p['modality']}|{p['perturbation']['type']}|{p['perturbation']['strength']}"].append(p["response_bad"])
        if p["source"] == "natural":
            groups[f"{p['modality']}|natural"].append(p["response_bad"])
    for k, xs in sorted(groups.items()):
        if len(xs) < 60:
            continue
        mod = k.split("|")[0]
        rr = [u["response"] for u in D.units.values() if u["modality"] == mod and D.dialogs[u["dialog_id"]]["상담결과"] == "미흡"
              and u["split"] == "train"][:len(xs)]
        xs = xs[:len(rr)]
        y = [1] * len(xs) + [0] * len(rr)
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True).fit_transform(xs + rr)
        p = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=5, method="predict_proba")[:, 1]
        res[k] = round(auc(y, p), 4)
    by_strength = collections.defaultdict(list)
    for k, v in res.items():
        parts = k.split("|")
        if len(parts) == 3:
            by_strength[parts[2]].append(v)
    res["_mean_by_strength"] = {s: round(float(np.mean(v)), 4) for s, v in by_strength.items()}
    res["_default_strength"] = min(res["_mean_by_strength"], key=res["_mean_by_strength"].get) if by_strength else "중"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["prepare", "generate", "collect", "teacher", "finalize", "all"])
    args = ap.parse_args()
    rng = random.Random(SEED)
    D = Data()
    steps = ["prepare", "generate", "collect", "teacher", "finalize"] if args.step == "all" else [args.step]
    for s in steps:
        print("== step", s, flush=True)
        if s == "prepare":
            step_prepare(D, rng)
        elif s == "generate":
            step_generate(D)
        elif s == "collect":
            step_collect(D, rng)
        elif s == "teacher":
            step_teacher()
        elif s == "finalize":
            step_finalize(D, rng)


if __name__ == "__main__":
    main()
