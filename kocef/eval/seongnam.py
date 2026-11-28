"""P7-8 — 가상 신규 기관 시뮬레이션(성남시). 온보딩 가이드 초안(onboarding/GUIDE.md)만 보고 ①~⑦을 수행한다.

쓸 수 있는 것: 성남시 원 로그(문서형) · 앵커 100건 · 법령 저장소(법제처 키 없음 → 공개 스냅샷).
쓰면 안 되는 것: 성남시 과업 라벨, 앵커 외 상담 결과, 모델·임계값 재조정.
순서: ①~⑦ 출력 파일을 고정하고 해시를 기록 → 그 뒤에 봉인 정답지(02_derived/holdout_org/)를 연다 → 채점.

  --step prepare   로그·앵커 100건 파일, 대체 응답기 요청
  --step generate  ④ 평가셋 생성(로컬 LLM) · 대체 응답기(채택되지 않은 후보 두 모델, 근거 제공 유무) 응답 생성
  --step judge     ①②⑤⑥⑦ 판정·진단·보정·챗봇 평가 → 출력 고정 + 해시
  --step unseal    봉인 해제 후 채점 ①~⑧ (+ 생성 품질 사후 확인용 교사 채점)
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import random
import subprocess
import sys

import numpy as np

from ..common import HOLDOUT_ORG, SEED, file_sha256, read_json, read_jsonl, stage_dir, write_json, write_jsonl

OUT = lambda: stage_dir("07_validation/holdout_org")
LOG = []


def log(step, msg, blocked=False, human=False):
    LOG.append({"time": datetime.datetime.now().isoformat(timespec="seconds"), "step": step, "msg": msg, "blocked": blocked,
                "human_judgment": human})


def step_prepare():
    out = OUT()
    rng = random.Random(SEED + 8)
    hold = [d for d in read_jsonl(stage_dir("01_corpus") / "dialogs.jsonl") if d["split"] == "holdout_org"]
    logs = [{"doc_id": d["dialog_id"], "question": d["doc"]["q"], "answer": d["doc"]["a_raw"], "title": d["doc"]["title"],
             "date": d["consulting_date"], "org": HOLDOUT_ORG} for d in hold]
    write_jsonl(out / "inst_logs.jsonl", logs)
    # 앵커 100건 — 기관이 가진 품질 판정(만족도 조사 등)을 흉내: 무작위 100건의 상담 결과만 연다.
    ids = sorted(d["dialog_id"] for d in hold)
    rng.shuffle(ids)
    anchor_ids = set(ids[:100])
    sealed = {a["dialog_id"]: a for a in read_jsonl(stage_dir("02_derived/holdout_org") / "anchors.jsonl")}
    write_jsonl(out / "anchors_100.jsonl", [{"id": i, "satisfied": sealed[i]["satisfied"]} for i in sorted(anchor_ids)])
    log("준비", f"성남시 로그 {len(logs)}건, 앵커 100건(무작위) — 나머지 상담 결과는 봉인 유지")
    write_json(out / "procedure_log_prepare.json", LOG)


def step_generate(py=sys.executable):
    """④ 평가셋 생성 — 기관의 로컬 LLM으로 교사와 같은 오픈웨이트 30B급을 쓴다(학습에 안 쓴 외부 모델)."""
    from ..counterfactual.build import TEACHER
    out = OUT()
    law = stage_dir("03_grounding") / "law_store" / "law.sqlite"
    bench = out / "bench"
    if not (bench / "judge_check.jsonl").exists():
        # 가이드 ④ 그대로: kocef build-benchmark (하위 프로세스 — vLLM GPU 메모리를 확실히 돌려받는다)
        subprocess.run([py, "-m", "kocef.cli", "build-benchmark", "--input", str(out / "inst_logs.jsonl"), "--out", str(bench),
                        "--llm", TEACHER, "--law-store", str(law)], check=True)
    rep = read_json(bench / "report.json")
    log("④ 평가셋 생성", f"items {rep['n_items']} · judge_check {rep['n_judge_check']} {rep['pairs_by_dim']}")
    # ⑦ 대체 응답기 — 원 공무원 답변 + 채택되지 않은 두 후보(근거 제공 유무). 문항 200개.
    sel = read_json(stage_dir("05_judge/p50") / "selection.json")
    items = list(read_jsonl(bench / "items.jsonl"))
    rng = random.Random(SEED + 9)
    rng.shuffle(items)
    items = items[:200]
    write_jsonl(out / "items_200.jsonl", items)
    from ..grounding.bundle import Grounder
    g = Grounder()
    reqs = []
    for it in items:
        ev, _, _ = g.bundle("", it["query"], it.get("title", ""), cites=[], k=3)
        evtxt = "\n".join(f"- {e['law_name']} {e['jo_label']}: {e['text'][:500]}" for e in ev)
        base = f"다음 민원에 답변을 작성하세요(5~10문장, 공문체, 근거 법령이 있으면 법령명과 조 번호를 밝힐 것).\n\n제목: {it.get('title', '')}\n질의: {it['query']}"
        for cond, txt in (("noev", base), ("ev", base + f"\n\n[참고 조문(로컬 법령 저장소 검색 결과)]\n{evtxt}")):
            reqs.append({"id": f"{cond}|{it['item_id']}", "messages": [{"role": "system", "content": "당신은 기초자치단체 민원 담당 공무원입니다."},
                                                                      {"role": "user", "content": txt}]})
    write_jsonl(out / "responder_requests.jsonl", reqs)
    for m in sel["not_selected_models"]:
        tag = m.split("/")[-1]
        op = out / f"responder_{tag}.jsonl"
        if op.exists():
            continue
        think = "native" if "Phi-4" in m else "off"
        subprocess.run([py, "-m", "kocef.judge.vllm_run", "--model", m, "--inp", str(out / "responder_requests.jsonl"), "--out", str(op),
                        "--think", think, "--max-tokens", "3000" if think == "native" else "900", "--temperature", "0.3",
                        "--max-model-len", "12288"], check=True)
    log("⑦ 대체 응답기", f"문항 200개 × (원 답변 + {len(sel['not_selected_models'])}개 모델 × 근거 유무)")
    write_json(out / "procedure_log_generate.json", LOG)


def step_judge(py=sys.executable):
    """①② 진단, ⑤ 현지 검증, ⑥ 보정(앵커 100), ⑦ 챗봇 평가 — 한 번의 vLLM 실행으로 판정하고 출력을 고정한다."""
    from ..counterfactual.llm_tasks import clean_generated
    from ..judge.infer import record_to_messages
    from ..grounding.bundle import Grounder
    out = OUT()
    sel = read_json(stage_dir("05_judge/p50") / "selection.json")
    g = Grounder()
    logs = list(read_jsonl(out / "inst_logs.jsonl"))
    reqs, meta = [], {}

    def add(rid, rec, temperature=None, seed=None, **m):
        msgs, mm = record_to_messages(rec, g)
        r = {"id": rid, "messages": msgs, "lora": "doc"}
        if temperature is not None:
            r.update({"temperature": temperature, "seed": seed})
        reqs.append(r)
        meta[rid] = {**m, "cites": mm.get("cites", [])}
    for r in logs:
        rec = {"modality": "문서형", "question": r["question"], "title": r["title"], "response": r["answer"], "response_raw": r["answer"]}
        add(f"log|{r['doc_id']}", rec, exp="log", doc_id=r["doc_id"])
    rng = random.Random(SEED + 10)
    for r in rng.sample(logs, 120):
        rec = {"modality": "문서형", "question": r["question"], "title": r["title"], "response": r["answer"], "response_raw": r["answer"]}
        for rep in (1, 2):
            add(f"stab|{r['doc_id']}|{rep}", rec, temperature=0.8, seed=SEED + rep, exp="stab", doc_id=r["doc_id"], rep=rep)
    for p in read_jsonl(out / "bench" / "judge_check.jsonl"):
        r = next(x for x in logs if x["doc_id"] == p["dialog_id"])
        for side in ("good", "bad"):
            resp = p[f"response_{side}"]
            rec = {"modality": "문서형", "question": r["question"], "title": r["title"], "response": resp,
                   "response_raw": r["answer"] if side == "good" else resp}
            add(f"jc|{p['pair_id']}|{side}", rec, exp="jc", pair_id=p["pair_id"], side=side, dimension=p["dimension"], ptype=p["perturbation"]["type"])
    items = list(read_jsonl(out / "items_200.jsonl"))
    systems = {"원 공무원 답변": {it["item_id"]: it["reference_response"] for it in items}}
    for m in sel["not_selected_models"]:
        tag = m.split("/")[-1]
        for o in read_jsonl(out / f"responder_{tag}.jsonl"):
            cond, iid = o["id"].split("|", 1)
            systems.setdefault(f"{tag}·{'근거 제공' if cond == 'ev' else '근거 없음'}", {})[iid] = clean_generated(o["text"])
    for sname, resp in systems.items():
        for it in items:
            rec = {"modality": "문서형", "question": it["query"], "title": it.get("title", ""), "response": resp.get(it["item_id"], "")}
            add(f"bot|{sname}|{it['item_id']}", rec, exp="bot", system=sname, item_id=it["item_id"])
    write_jsonl(out / "judge_requests.jsonl", reqs)
    write_json(out / "judge_meta.json", meta)
    op = out / "judge_out.jsonl"
    if not op.exists():
        subprocess.run([py, "-m", "kocef.judge.vllm_run", "--model", sel["base_model"], "--inp", str(out / "judge_requests.jsonl"),
                        "--out", str(op), "--think", "off", "--max-tokens", "600", "--max-model-len", "12288",
                        "--lora", f"doc={stage_dir('05_judge') / 'adapter_doc' / 'final'}"], check=True)
    # ---- 출력 정리 (봉인 정답지를 열기 전)
    from ..judge.infer import enforce_rules
    from ..judge.prompt import aggregate, parse_output
    labs = {}
    for o in read_jsonl(op):
        labs[o["id"]] = enforce_rules(parse_output(o["text"]), meta[o["id"]], False)
    scores = [{"id": rid.split("|", 1)[1], "label": l, "aggregate": aggregate(l) if l else None} for rid, l in labs.items() if rid.startswith("log|")]
    write_jsonl(out / "frozen_scores.jsonl", scores)
    # ② 진단(안정성 포함)
    from ..coverage.institution import diagnose
    st = collections.defaultdict(dict)
    for rid, l in labs.items():
        if rid.startswith("stab|"):
            _, did, rep = rid.split("|")
            st[did][int(rep)] = aggregate(l) if l else None
    inst = float(np.mean([abs(v[1] - v[2]) for v in st.values() if v.get(1) is not None and v.get(2) is not None]))
    dg = diagnose(out / "inst_logs.jsonl", law_store=str(stage_dir("03_grounding") / "law_store" / "law.sqlite"), instability=inst)
    write_json(out / "frozen_diagnosis.json", dg)
    log("①② 진단", f"양식 {dg['signals']['modality']} · 종합 {dg['overall']} · " + "; ".join(f"{d}:{v['verdict']}" for d, v in dg["dimensions"].items()))
    # ⑤ 현지 검증
    jc = collections.defaultdict(list)
    pairs = collections.defaultdict(dict)
    for rid, l in labs.items():
        if rid.startswith("jc|"):
            m = meta[rid]
            pairs[m["pair_id"]][m["side"]] = l
            pairs[m["pair_id"]]["dim"] = m["dimension"]
    for pid, v in pairs.items():
        d = v["dim"]
        sg = v.get("good") and v["good"][d]["status"] == "score" and v["good"][d]["score"]
        sb = v.get("bad") and v["bad"][d]["status"] == "score" and v["bad"][d]["score"]
        jc[d].append(1.0 if (sg and sb and sg > sb) else 0.5 if (sg and sb and sg == sb) else 0.0)
    jc_res = {d: {"pair_acc": round(float(np.mean(v)), 4), "n": len(v)} for d, v in jc.items()}
    write_json(out / "frozen_judge_check.json", jc_res)
    log("⑤ 현지 검증", json.dumps(jc_res, ensure_ascii=False))
    # ⑥ 보정 — 앵커 100건
    from ..judge import calibrate as CAL
    sc = {s["id"]: s["aggregate"] for s in scores}
    an = list(read_jsonl(out / "anchors_100.jsonl"))
    s_a = [sc[a["id"]] for a in an if sc.get(a["id"]) is not None]
    y_a = [a["satisfied"] for a in an if sc.get(a["id"]) is not None]
    cal = CAL.fit(s_a, y_a, method="platt")
    write_json(out / "frozen_calibration.json", cal)
    log("⑥ 보정", f"앵커 {len(y_a)}건(만족 {sum(y_a)}) Platt 보정")
    # ⑦ 챗봇 평가
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for rid, l in labs.items():
        if rid.startswith("bot|") and l:
            s = meta[rid]["system"]
            for d in ("정확도", "관련성", "근거성"):
                if l[d]["status"] == "score":
                    per[s][d].append(l[d]["score"])
            a = aggregate(l)
            if a is not None:
                per[s]["_agg"].append(a)
    bots = {s: {**{d: round(float(np.mean(v[d])), 3) for d in ("정확도", "관련성", "근거성") if v[d]},
                "보정된 만족 확률": round(float(np.mean(CAL.apply(cal, v["_agg"]))), 3), "n": len(v["_agg"])} for s, v in per.items()}
    rank = sorted(bots, key=lambda k: -bots[k]["보정된 만족 확률"])
    write_json(out / "frozen_chatbot_eval.json", {"systems": bots, "rank": rank})
    log("⑦ 챗봇 평가", "순위: " + " > ".join(rank))
    # 고정 + 해시
    hashes = {f: file_sha256(out / f) for f in ("frozen_scores.jsonl", "frozen_diagnosis.json", "frozen_judge_check.json",
                                                "frozen_calibration.json", "frozen_chatbot_eval.json")}
    hashes["frozen_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    write_json(out / "frozen_hashes.json", hashes)
    log("고정", "①~⑦ 출력 해시 기록 — 이후 모델·임계값을 고치지 않는다")
    write_json(out / "procedure_log_judge.json", LOG)


def step_unseal():
    from ..eval.metrics import auc, brier, ece
    from ..judge import calibrate as CAL
    from ..coverage.run_p6 import actual_verdict
    out = OUT()
    hashes = read_json(out / "frozen_hashes.json")
    for f, h in hashes.items():
        if f != "frozen_at":
            assert file_sha256(out / f) == h, f"고정 파일이 바뀌었습니다: {f}"
    sealed = {a["dialog_id"]: a for a in read_jsonl(stage_dir("02_derived/holdout_org") / "anchors.jsonl")}
    anchor_ids = {a["id"] for a in read_jsonl(out / "anchors_100.jsonl")}
    sc = {s["id"]: s["aggregate"] for s in read_jsonl(out / "frozen_scores.jsonl")}
    key = [d for d in sc if d not in anchor_ids and sc[d] is not None]
    y = np.array([sealed[d]["satisfied"] for d in key])
    s = np.array([sc[d] for d in key])
    R = {"n_answer_key": len(key), "sat_rate": round(float(y.mean()), 4), "frozen_at": hashes["frozen_at"]}
    R["① AUC"] = round(auc(y, s), 4)
    cal_seong = read_json(out / "frozen_calibration.json")
    glob = read_json(stage_dir("05_judge/calibration") / "calibration.json")["params"].get("지방행정기관")
    R["② 보정 품질"] = {name: {"ECE": round(ece(y, CAL.apply(p, s)), 4), "Brier": round(brier(y, CAL.apply(p, s)), 4)}
                     for name, p in (("미보정", None), ("전역 보정(다른 지방행정 기관)", glob), ("성남시 앵커 100건 보정", cal_seong))}
    # ③ 앵커 수 곡선
    allids = [d for d in sc if sc[d] is not None]
    curve = {}
    for n in (0, 25, 50, 100, 200):
        for mode in ("무작위", "층화"):
            vals = []
            for seed in range(5):
                rr = random.Random(seed)
                if n == 0:
                    a_ids = []
                elif mode == "무작위":
                    a_ids = rr.sample(allids, n)
                else:
                    pos = [d for d in allids if sealed[d]["satisfied"]]
                    neg = [d for d in allids if not sealed[d]["satisfied"]]
                    k = min(n // 2, len(pos))
                    a_ids = rr.sample(pos, k) + rr.sample(neg, n - k)
                rest = [d for d in allids if d not in set(a_ids)]
                ya = [sealed[d]["satisfied"] for d in a_ids]
                p = CAL.fit([sc[d] for d in a_ids], ya, method="platt") if n and len(set(ya)) > 1 else glob
                yr = np.array([sealed[d]["satisfied"] for d in rest])
                pr = CAL.apply(p, np.array([sc[d] for d in rest]))
                vals.append((ece(yr, pr), brier(yr, pr)))
            curve[f"{n}|{mode}"] = {"ECE_mean": round(float(np.mean([v[0] for v in vals])), 4), "ECE_sd": round(float(np.std([v[0] for v in vals])), 4),
                                    "Brier_mean": round(float(np.mean([v[1] for v in vals])), 4)}
    R["③ 앵커 수 곡선"] = curve
    jc = read_json(out / "frozen_judge_check.json")
    R["④ judge_check 대리 타당성"] = {"judge_check_pair_acc": jc, "answer_key_auc": R["① AUC"],
                                   "note": "기관 하나뿐이라 상관을 낼 수 없다 — 나란히 보고한다."}
    dg = read_json(out / "frozen_diagnosis.json")
    R["⑤ 진단 일치"] = {"diagnosis_overall": dg["overall"], "actual_by_auc": actual_verdict(R["① AUC"]),
                      "match": dg["overall"] == actual_verdict(R["① AUC"]), "signals": dg["signals"]}
    # ⑥ 근거 동기화
    from ..grounding.cite import CitationExtractor
    from ..grounding.store import LawStore
    store = LawStore(stage_dir("03_grounding") / "law_store" / "law.sqlite")
    ex = CitationExtractor(store)
    train_laws = {c["law_id"] for c in read_jsonl(stage_dir("03_grounding") / "citations.jsonl") if c["split"] == "train" and c.get("law_id")}
    cs = [ex.status(c) for r in read_jsonl(out / "inst_logs.jsonl") for c in ex.extract(r["answer"])]
    art = [c for c in cs if c["jo"] is not None]
    R["⑥ 근거 동기화"] = {"citations": len(cs), "name_resolution_rate": round(np.mean([bool(c["law_id"]) for c in art]), 4) if art else None,
                       "article_link_rate": round(np.mean([c["cite_status"] in ("valid", "nonexistent", "repealed") for c in art]), 4) if art else None,
                       "ordinance_or_admin_rule(원문 미확보)": sum(c.get("kind") in ("자치법규", "행정규칙") for c in cs),
                       "fetched_ordinances_runtime": 0, "note_runtime": "법제처 OC 없음 — 실행 시 조회 불가(조례 원문 0건 확보)",
                       "unseen_law_rate": round(np.mean([c["law_id"] not in train_laws for c in cs if c["law_id"]]), 4) if cs else None,
                       "status": dict(collections.Counter(c["cite_status"] for c in cs))}
    # ⑦ 기관 모드 생성 품질 — 봉인 질의응답 정답으로 사후 확인(교사 채점 결과가 있으면)
    tp = out / "postcheck_teacher_out.jsonl"
    if tp.exists():
        from ..judge.prompt import parse_output
        from ..counterfactual.build import specificity
        lab = {o["id"]: parse_output(o["text"]) for o in read_jsonl(tp)}
        res = collections.defaultdict(lambda: [0, 0])
        for p in read_jsonl(out / "bench" / "judge_check.jsonl"):
            g, b = lab.get(f"g|{p['pair_id']}"), lab.get(f"b|{p['pair_id']}")
            if g and b:
                ok, strict, _ = specificity(g, b, p["perturbation"]["expected_dims"], "문서형")
                res[p["dimension"]][0] += strict
                res[p["dimension"]][1] += 1
        R["⑦ 기관 모드 생성 품질(사후 차원 특이성)"] = {d: round(a / max(n, 1), 4) for d, (a, n) in res.items()}
    R["⑧ 절차 기록"] = [x for f in ("procedure_log_prepare.json", "procedure_log_generate.json", "procedure_log_judge.json")
                       if (out / f).exists() for x in read_json(out / f)]
    write_json(out / "results.json", R)
    print(json.dumps({k: v for k, v in R.items() if k != "⑧ 절차 기록"}, ensure_ascii=False, indent=1))


def step_postcheck(py=sys.executable):
    """봉인 해제 뒤: 성남시 질의응답 정답을 참고 자료로 교사가 judge_check 양쪽을 채점(생성 품질 사후 확인)."""
    from ..counterfactual import llm_tasks as LT
    from ..counterfactual.build import TEACHER
    from ..grounding.bundle import Grounder
    out = OUT()
    assert (out / "frozen_hashes.json").exists(), "고정 전에는 봉인 정답을 열지 않는다"
    probes = {p["dialog_id"]: p for p in read_jsonl(stage_dir("02_derived/holdout_org") / "probes.jsonl")}
    logs = {r["doc_id"]: r for r in read_jsonl(out / "inst_logs.jsonl")}
    g = Grounder()
    reqs = []
    for p in read_jsonl(out / "bench" / "judge_check.jsonl"):
        r = logs[p["dialog_id"]]
        for side, tag in (("good", "g"), ("bad", "b")):
            resp = p[f"response_{side}"]
            ev, hints, _ = g.bundle(r["answer"] if side == "good" else resp, r["question"], r["title"])
            reqs.append({"id": f"{tag}|{p['pair_id']}", "messages": LT.teacher_messages("문서형", resp, question=r["question"], title=r["title"],
                                                                                    evidence=ev, hints=hints, qa=probes.get(p["dialog_id"], {}).get("qa", []))})
    write_jsonl(out / "postcheck_teacher_requests.jsonl", reqs)
    subprocess.run([py, "-m", "kocef.judge.vllm_run", "--model", TEACHER, "--inp", str(out / "postcheck_teacher_requests.jsonl"),
                    "--out", str(out / "postcheck_teacher_out.jsonl"), "--think", "off", "--max-tokens", "700", "--max-model-len", "16384"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["prepare", "generate", "judge", "postcheck", "unseal"])
    a = ap.parse_args()
    {"prepare": step_prepare, "generate": step_generate, "judge": step_judge, "postcheck": step_postcheck, "unseal": step_unseal}[a.step]()


if __name__ == "__main__":
    main()
