"""P5 통과 기준 · P6 신호(안정성) · P7 검증(P7-1~P7-7) — 판정 요청 생성 → 일괄 판정(vLLM, 베이스 1벌 + 어댑터 8개) → 지표.

  --step requests : 07_validation/work/requests.jsonl (+ meta.jsonl)
  --step judge    : vLLM 일괄 판정 (어댑터: conv, doc, lodo_<도메인> × 6)
  --step teacher  : H4 표본 400턴 교사 판정(사람 검증 대리, D-08)
  --step score    : 지표·보정·보고서 → 07_validation/report.md, results.json, 05_judge/calibration/, kocef/protocol/validation.json
모든 수치는 도메인 × 양식 × 차원으로 보고한다(전체 평균 하나로 요약하지 않는다).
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

from ..common import (CODE_ROOT, CONV_DOMAINS, DIMS, DOC_DOMAINS, DOMAINS, MODALITY, SEED, read_json, read_jsonl, stage_dir,
                      write_json, write_jsonl)
from ..judge.prompt import aggregate, build_user_prompt, conv_context, messages, parse_output
from .metrics import auc, bootstrap_ci, brier, ece, partial_spearman, spearman, within_group_auc

OUTCOME_ORD = {"만족": 4, "추가 상담 필요": 3, "해결 불가": 2, "미흡": 1}
ADP = {"대화형": "conv", "문서형": "doc"}
TURNS_TEST, TURNS_DEV = 6, 4


def W():
    return stage_dir("07_validation/work")


def spread(idx, k):
    if len(idx) <= k:
        return idx
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[int(round(i * (len(idx) - 1) / (k - 1)))] for i in range(k)]


class Ctx:
    def __init__(self):
        c = stage_dir("01_corpus")
        self.dialogs = {d["dialog_id"]: d for d in read_jsonl(c / "dialogs.jsonl") if d["split"] != "holdout_org"}
        self.units = {u["unit_id"]: u for u in read_jsonl(c / "units.jsonl") if u["split"] != "holdout_org"}
        self.by_dialog = collections.defaultdict(list)
        for u in self.units.values():
            if u["eligible"]:
                self.by_dialog[u["dialog_id"]].append(u)
        from ..grounding.bundle import Grounder
        self.g = Grounder()

    def msgs(self, u, response=None, raw=None):
        response = u["response"] if response is None else response
        if u["modality"] == "대화형":
            ctx, after = conv_context(self.dialogs[u["dialog_id"]], u["turn_index"])
            return messages(build_user_prompt("대화형", response, context=ctx, after=after)), []
        ev, hints, cites = self.g.bundle(raw if raw is not None else response, u["question"], u.get("title", ""))
        return (messages(build_user_prompt("문서형", response, question=u["question"], title=u.get("title", ""), evidence=ev,
                                           citations_hint=hints)), [c["cite_status"] for c in cites], [bool(c.get("name_absent")) for c in cites])


def pilot_units(C):
    """H1 파일럿 80건(07_validation/pilot_h1/pilot_samples.jsonl) → 우리 평가 단위. 턴 위치는 원 발화 목록 기준이므로 합친 턴으로 옮긴다."""
    from ..common import DOMAIN_SHORT
    out = []
    p = stage_dir("07_validation/pilot_h1") / "pilot_samples.jsonl"
    if not p.exists():
        return out
    for m in read_jsonl(p):
        did = f"{DOMAIN_SHORT[m['domain']]}:{m['split'][0]}:{m['source_id']}"
        d = C.dialogs.get(did)
        if d is None:
            continue
        if d["modality"] == "문서형":
            u = C.units.get(f"{did}#a")
        else:
            ti = next((i for i, t in enumerate(d["turns"]) if m["turn_index"] in t["utt_idx"]), None)
            u = C.units.get(f"{did}#t{ti}")
        if u:
            out.append((m["item_id"], u))
    return out


_C = None


def _doc_job(args):
    uid, response, raw = args
    return _C.msgs(_C.units[uid], response, raw)


def step_requests(C: Ctx):
    global _C
    _C = C
    rng = random.Random(SEED + 7)
    reqs, meta = [], []

    def add(rid, u, lora, response=None, raw=None, temperature=None, seed=None, **m):
        r = {"id": rid, "messages": None, "lora": lora, "_job": (u["unit_id"], response, raw)}
        if temperature is not None:
            r["temperature"] = temperature
        if seed is not None:
            r["seed"] = seed
        reqs.append(r)
        meta.append({"id": rid, "unit_id": u["unit_id"], "dialog_id": u["dialog_id"], "domain": u["domain"], "org": u["org"],
                     "modality": u["modality"], "cite_status": [], "response": response if response is not None else u["response"],
                     "has_charge_mask": u.get("has_charge_mask", False), **m})

    def dialog_units(split, k_conv):
        out = []
        for did, d in C.dialogs.items():
            if d["split"] != split or did not in C.by_dialog:
                continue
            us = sorted(C.by_dialog[did], key=lambda x: x["turn_index"])
            if d["modality"] == "대화형":
                us = [u for u in us if u["turn_index"] > 0]
                out += spread(us, k_conv)
            else:
                out += us[:1]
        return out
    # 1·2 앵커 대조 (test · dev)
    for split, k, exp in (("test", TURNS_TEST, "anchor_test"), ("dev", TURNS_DEV, "anchor_dev")):
        for u in dialog_units(split, k):
            add(f"{exp}|{u['unit_id']}", u, ADP[u["modality"]], raw=u["response_raw"], exp=exp)
    # 3 test 쌍 (P7-4b · P7-6 · G 유형) · 4 기관 모드 쌍 (P7-7)
    seen = set()
    for fn, exp in (("pairs.jsonl", "pairs_test"), ("judge_check_org.jsonl", "org_pairs")):
        for p in read_jsonl(stage_dir("04_counterfactual") / fn):
            if p["split"] != "test":
                continue
            u = C.units[p["unit_id"]]
            for side, resp in (("good", p["response_good"]), ("bad", p["response_bad"])):
                rid = f"{exp}|{p['pair_id']}|{side}"
                if rid in seen:
                    continue
                seen.add(rid)
                add(rid, u, ADP[u["modality"]], response=resp, raw=u["response_raw"] if side == "good" else None, exp=exp,
                    pair_id=p["pair_id"], side=side, dimension=p["dimension"], ptype=p["perturbation"]["type"],
                    expected=p["perturbation"]["expected_dims"], source=p["source"], auto_review=p.get("auto_review"))
    # 5 문체 변환 (P7-5)
    for s in read_jsonl(stage_dir("04_counterfactual") / "style_pairs.jsonl"):
        if s["split"] != "test":
            continue
        u = C.units[s["unit_id"]]
        add(f"style|{s['unit_id']}|formal", u, "doc", raw=u["response_raw"], exp="style", style="formal")
        add(f"style|{s['unit_id']}|chat", u, "doc", response=s["chat"], exp="style", style="chat")
    # 6 양식 전이 (P7-3) — 반대 양식 어댑터
    test_conv = [u for u in dialog_units("test", 4) if u["modality"] == "대화형"]
    test_doc = [u for u in dialog_units("test", 1) if u["modality"] == "문서형"]
    rng.shuffle(test_conv)
    rng.shuffle(test_doc)
    conv_dlg = sorted({u["dialog_id"] for u in test_conv})
    rng.shuffle(conv_dlg)
    keep = set(conv_dlg[:300])
    for u in [u for u in test_conv if u["dialog_id"] in keep]:
        add(f"xmod|{u['unit_id']}", u, "doc", raw=u["response_raw"], exp="xmod")
    for u in test_doc[:400]:
        add(f"xmod|{u['unit_id']}", u, "conv", raw=u["response_raw"], exp="xmod")
    # 7 베이스 zero-shot (개선 폭)
    zs_pairs = [p for p in read_jsonl(stage_dir("04_counterfactual") / "pairs.jsonl") if p["split"] == "test"]
    rng.shuffle(zs_pairs)
    for p in zs_pairs[:800]:
        u = C.units[p["unit_id"]]
        for side, resp in (("good", p["response_good"]), ("bad", p["response_bad"])):
            add(f"zs_pairs|{p['pair_id']}|{side}", u, None, response=resp, raw=u["response_raw"] if side == "good" else None,
                exp="zs_pairs", pair_id=p["pair_id"], side=side, dimension=p["dimension"], ptype=p["perturbation"]["type"],
                expected=p["perturbation"]["expected_dims"])
    zs_dlg = sorted({u["dialog_id"] for u in dialog_units("test", 1)})
    rng.shuffle(zs_dlg)
    zs_keep = set(zs_dlg[:900])
    for u in dialog_units("test", TURNS_TEST):
        if u["dialog_id"] in zs_keep:
            add(f"zs_anchor|{u['unit_id']}", u, None, raw=u["response_raw"], exp="zs_anchor")
    # 7b H1 파일럿 80건 — 평가자 B: 베이스 zero-shot (평가자 A는 교사 모델, step_teacher)
    for iid, u in pilot_units(C):
        add(f"pilot_zs|{iid}", u, None, raw=u["response_raw"], exp="pilot_zs", item_id=iid)
    # 8 H4 400턴
    for m in read_jsonl(stage_dir("07_validation/human_400") / "h4_samples.jsonl"):
        u = C.units[m["unit_id"]]
        add(f"h4|{u['unit_id']}", u, ADP[u["modality"]], raw=u["response_raw"], exp="h4", item_id=m["item_id"])
    # 8b 본 어댑터의 분포 내 흔들림 기준값(기관 진단용 참조) — dev, 온도 0.8로 두 번
    for mod, doms in (("대화형", CONV_DOMAINS), ("문서형", DOC_DOMAINS)):
        ref_d = sorted([did for did, d in C.dialogs.items() if d["domain"] in doms and d["split"] == "dev" and did in C.by_dialog])
        rng.shuffle(ref_d)
        for did in ref_d[:200]:
            us = sorted(C.by_dialog[did], key=lambda x: x["turn_index"])
            us = spread([x for x in us if x["turn_index"] > 0], 1) if mod == "대화형" else us[:1]
            for u in us:
                for rep in (1, 2):
                    add(f"stab_main|{mod}|{u['unit_id']}|{rep}", u, ADP[mod], raw=u["response_raw"], temperature=0.8, seed=SEED + rep,
                        exp="stab_main", fold=mod, grp="ref", rep=rep)
    # 9 LODO (P7-2) · 10 안정성 (P6)
    lodo_dir = stage_dir("05_judge/lodo")
    for dom, *_ in DOMAINS:
        if not (lodo_dir / dom / "final").exists():
            continue
        lo = f"lodo_{dom}"
        dl = sorted([did for did, d in C.dialogs.items() if d["domain"] == dom and d["split"] == "test" and did in C.by_dialog])
        rng.shuffle(dl)
        n = 250 if MODALITY[dom] == "대화형" else 500
        for did in dl[:n]:
            us = sorted(C.by_dialog[did], key=lambda x: x["turn_index"])
            us = spread([u for u in us if u["turn_index"] > 0], 6) if MODALITY[dom] == "대화형" else us[:1]
            for u in us:
                add(f"lodo|{dom}|{u['unit_id']}", u, lo, raw=u["response_raw"], exp="lodo", fold=dom)
        lp = [p for p in zs_pairs if p["domain"] == dom][:400]
        ctrl = f"ctrl_{'conv' if MODALITY[dom] == '대화형' else 'doc'}"
        has_ctrl = (lodo_dir / f"_ctrl_{MODALITY[dom]}" / "final").exists()
        for p in lp:
            u = C.units[p["unit_id"]]
            for side, resp in (("good", p["response_good"]), ("bad", p["response_bad"])):
                add(f"lodo_pairs|{dom}|{p['pair_id']}|{side}", u, lo, response=resp, raw=u["response_raw"] if side == "good" else None,
                    exp="lodo_pairs", fold=dom, pair_id=p["pair_id"], side=side, dimension=p["dimension"], expected=p["perturbation"]["expected_dims"])
                if has_ctrl:  # 같은 쌍을 같은 규모 대조 어댑터(전 도메인)로 — D-21
                    add(f"lodo_pairs_ctrl|{dom}|{p['pair_id']}|{side}", u, ctrl, response=resp, raw=u["response_raw"] if side == "good" else None,
                        exp="lodo_pairs_ctrl", fold=dom, pair_id=p["pair_id"], side=side, dimension=p["dimension"],
                        expected=p["perturbation"]["expected_dims"])
        # 안정성: 대상(빠진 도메인 test) vs 분포 내 참조(학습 도메인 dev), 온도 0.8로 두 번
        tgt = [u for did in dl[:120] for u in spread([x for x in sorted(C.by_dialog[did], key=lambda x: x["turn_index"]) if x["turn_index"] > 0], 1)] \
            if MODALITY[dom] == "대화형" else [C.by_dialog[did][0] for did in dl[:120]]
        same_mod = [d for d in (CONV_DOMAINS if MODALITY[dom] == "대화형" else DOC_DOMAINS) if d != dom]
        ref_d = sorted([did for did, d in C.dialogs.items() if d["domain"] in same_mod and d["split"] == "dev" and did in C.by_dialog])
        rng.shuffle(ref_d)
        ref = [u for did in ref_d[:120] for u in (spread([x for x in sorted(C.by_dialog[did], key=lambda x: x["turn_index"]) if x["turn_index"] > 0], 1)
                                                 if MODALITY[dom] == "대화형" else C.by_dialog[did][:1])]
        for grp, us in (("target", tgt), ("ref", ref)):
            for u in us:
                for rep in (1, 2):
                    add(f"stab|{dom}|{grp}|{u['unit_id']}|{rep}", u, lo, raw=u["response_raw"], temperature=0.8, seed=SEED + rep,
                        exp="stab", fold=dom, grp=grp, rep=rep)
    # 판정 입력 만들기 — 대화형은 바로, 문서형은 교사 요청 재사용(같은 근거 묶음) 또는 프로세스 병렬
    from ..counterfactual.build import rkey
    from ..judge.data import load_teacher_inputs
    cache = {**load_teacher_inputs("대화형"), **load_teacher_inputs("문서형")}
    todo = []
    for i, (r, m) in enumerate(zip(reqs, meta)):
        uid, response, raw = r.pop("_job")
        u = C.units[uid]
        resp = u["response"] if response is None else response
        hit = cache.get(rkey(uid, resp))
        if u["modality"] == "대화형":
            r["messages"] = hit or C.msgs(u, response, raw)[0]
        elif hit is not None:
            r["messages"] = hit
            cs = C.g.check(raw if raw is not None else resp)
            m["cite_status"], m["cite_absent"] = [c["cite_status"] for c in cs], [bool(c.get("name_absent")) for c in cs]
        else:
            todo.append((i, (uid, response, raw)))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(14) as pool:
        res = pool.map(_doc_job, [j for _, j in todo], chunksize=40)
    for (i, _), (msgs, cst, cab) in zip(todo, res):
        reqs[i]["messages"] = msgs
        meta[i]["cite_status"], meta[i]["cite_absent"] = cst, cab
    write_jsonl(W() / "requests.jsonl", reqs)
    write_jsonl(W() / "meta.jsonl", meta)
    print("requests", len(reqs), collections.Counter(m["exp"] for m in meta))


def step_judge(py=sys.executable):
    sel = read_json(stage_dir("05_judge/p50") / "selection.json")
    base = sel["base_model"]
    out = W() / "judge_out.jsonl"
    if out.exists():
        return
    cmd = [py, "-m", "kocef.judge.vllm_run", "--model", base, "--inp", str(W() / "requests.jsonl"), "--out", str(out),
           "--think", "off", "--max-tokens", "600", "--max-model-len", "12288",
           "--lora", f"conv={stage_dir('05_judge') / 'adapter_conv' / 'final'}", "--lora", f"doc={stage_dir('05_judge') / 'adapter_doc' / 'final'}"]
    for dom, *_ in DOMAINS:
        p = stage_dir("05_judge/lodo") / dom / "final"
        if p.exists():
            cmd += ["--lora", f"lodo_{dom}={p}"]
    for mod, tag in (("대화형", "conv"), ("문서형", "doc")):
        p = stage_dir("05_judge/lodo") / f"_ctrl_{mod}" / "final"
        if p.exists():
            cmd += ["--lora", f"ctrl_{tag}={p}"]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def step_teacher(py=sys.executable):
    """H4 400턴 교사 판정 — 사람 평가자 대리(정답 참고 자료를 보는 평가자). 사람 검증이 아니다(D-08)."""
    from ..counterfactual import llm_tasks as LT
    from ..counterfactual.build import TEACHER
    out = W() / "teacher_h4_out.jsonl"
    if out.exists():
        return
    C = Ctx()
    probes = {p["dialog_id"]: p for p in read_jsonl(stage_dir("02_derived") / "probes.jsonl")}
    specs = {s["dialog_id"]: s for s in read_jsonl(stage_dir("02_derived") / "specs.jsonl")}
    reqs = []
    for m in read_jsonl(stage_dir("07_validation/human_400") / "h4_samples.jsonl"):
        u = C.units[m["unit_id"]]
        qa = probes.get(u["dialog_id"], {}).get("qa", [])
        sm = next(iter(specs.get(u["dialog_id"], {}).get("info_spec", {}).values()), [""])
        sm = sm[0] if sm else ""
        if u["modality"] == "대화형":
            ctx, after = conv_context(C.dialogs[u["dialog_id"]], u["turn_index"])
            msgs = LT.teacher_messages("대화형", u["response"], context=ctx, after=after, qa=qa, summary=sm)
        else:
            ev, hints, _ = C.g.bundle(u["response_raw"], u["question"], u.get("title", ""))
            msgs = LT.teacher_messages("문서형", u["response"], question=u["question"], title=u.get("title", ""), evidence=ev,
                                       hints=hints, qa=qa, summary=sm)
        reqs.append({"id": f"h4|{u['unit_id']}", "messages": msgs})
    for iid, u in pilot_units(C):
        if u["modality"] == "대화형":
            ctx, after = conv_context(C.dialogs[u["dialog_id"]], u["turn_index"])
            msgs = LT.teacher_messages("대화형", u["response"], context=ctx, after=after,
                                       qa=probes.get(u["dialog_id"], {}).get("qa", []))
        else:
            ev, hints, _ = C.g.bundle(u["response_raw"], u["question"], u.get("title", ""))
            msgs = LT.teacher_messages("문서형", u["response"], question=u["question"], title=u.get("title", ""), evidence=ev,
                                       hints=hints, qa=probes.get(u["dialog_id"], {}).get("qa", []))
        reqs.append({"id": f"pilot|{iid}", "messages": msgs})
    write_jsonl(W() / "teacher_h4_requests.jsonl", reqs)
    subprocess.run([py, "-m", "kocef.judge.vllm_run", "--model", TEACHER, "--inp", str(W() / "teacher_h4_requests.jsonl"),
                    "--out", str(out), "--think", "off", "--max-tokens", "700", "--max-model-len", "16384"], check=True)


# ================================================================================================
def dim_score(lab, d):
    if not lab:
        return None
    x = lab.get(d, {})
    return x.get("score") if x.get("status") == "score" else None


def pair_acc(rows, dim_key="dimension"):
    """쌍 판별: 망가뜨린 차원에서 좋은 쪽 점수 > 나쁜 쪽(동점 0.5). 둘 다 점수가 있는 쌍만."""
    vals, cover = [], 0
    for g, b, dim in rows:
        sg, sb = dim_score(g, dim), dim_score(b, dim)
        if sg is None or sb is None:
            # 나쁜 쪽이 판정불가·해당없음이면 결함을 못 잡은 것으로 본다(보수적)
            if sg is not None and sb is None:
                vals.append(0.0)
            continue
        cover += 1
        vals.append(1.0 if sg > sb else (0.5 if sg == sb else 0.0))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals), cover


def step_score():
    meta = {m["id"]: m for m in read_jsonl(W() / "meta.jsonl")}
    outs = {}
    from ..judge.infer import enforce_rules
    n_bad_json = collections.Counter()
    for o in read_jsonl(W() / "judge_out.jsonl"):
        m = meta[o["id"]]
        lab = parse_output(o["text"])
        if lab is None:
            n_bad_json[m["exp"]] += 1
        cab = m.get("cite_absent") or [False] * len(m.get("cite_status", []))
        lab = enforce_rules(lab, {"cites": [{"cite_status": s, "name_absent": a} for s, a in zip(m.get("cite_status", []), cab)]}, False)
        outs[o["id"]] = lab
    by_exp = collections.defaultdict(list)
    for rid, m in meta.items():
        by_exp[m["exp"]].append((m, outs.get(rid)))
    anchors = {a["dialog_id"]: a for a in read_jsonl(stage_dir("02_derived") / "anchors.jsonl")}
    R = {"json_invalid": dict(n_bad_json), "json_valid_rate": round(1 - sum(n_bad_json.values()) / max(len(outs), 1), 4)}

    # ---- P7-1 앵커 대조 (+ 집계 방식은 dev에서 고른다)
    def dialog_scores(rows, how="mean"):
        per = collections.defaultdict(list)
        for m, lab in rows:
            a = aggregate(lab) if lab else None
            if a is not None:
                per[m["dialog_id"]].append(a)
        f = {"mean": np.mean, "min": np.min, "p25": lambda x: np.percentile(x, 25), "last": lambda x: x[-1]}[how]
        return {d: float(f(v)) for d, v in per.items() if v}
    how_choice = {}
    for mod in ("대화형", "문서형"):
        best, bv = "mean", -1
        for how in (("mean", "min", "p25", "last") if mod == "대화형" else ("mean",)):
            ds = dialog_scores([r for r in by_exp["anchor_dev"] if r[0]["modality"] == mod], how)
            y = [anchors[d]["satisfied"] for d in ds]
            v = within_group_auc(y, list(ds.values()), [anchors[d]["domain"] for d in ds])
            how_choice.setdefault(mod, {})[how] = round(v, 4)
            if v > bv:
                best, bv = how, v
        how_choice[mod]["chosen"] = best
    R["aggregation_dev"] = how_choice
    anchor = {}
    cal_params = {}
    from ..judge import calibrate as CAL
    dev_scores = {}
    for mod in ("대화형", "문서형"):
        how = how_choice[mod]["chosen"]
        dev_scores.update(dialog_scores([r for r in by_exp["anchor_dev"] if r[0]["modality"] == mod], how))
    test_scores = {}
    for mod in ("대화형", "문서형"):
        test_scores.update(dialog_scores([r for r in by_exp["anchor_test"] if r[0]["modality"] == mod], how_choice[mod]["chosen"]))
    for dom, *_ in DOMAINS:
        ds = [d for d in test_scores if anchors[d]["domain"] == dom]
        y = np.array([anchors[d]["satisfied"] for d in ds])
        s = np.array([test_scores[d] for d in ds])
        o = np.array([OUTCOME_ORD.get(anchors[d]["outcome"], 0) for d in ds])
        dd = [d for d in dev_scores if anchors[d]["domain"] == dom]
        cal_params[dom] = CAL.fit([dev_scores[d] for d in dd], [anchors[d]["satisfied"] for d in dd]) if len(dd) >= 30 else None
        p_cal = CAL.apply(cal_params[dom], s)
        p_unc = CAL.apply(None, s)
        anchor[dom] = {"n": int(len(ds)), "sat_rate": round(float(y.mean()), 4) if len(y) else None,
                       "auc": round(auc(y, s), 4), "auc_ci": [round(x, 4) for x in bootstrap_ci(auc, y, s, n=500)],
                       "rho": round(spearman(o, s), 4), "rho_ci": [round(x, 4) for x in bootstrap_ci(spearman, o, s, n=500)],
                       "ece_uncal": round(ece(y, p_unc), 4), "ece_cal": round(ece(y, p_cal), 4),
                       "brier_uncal": round(brier(y, p_unc), 4), "brier_cal": round(brier(y, p_cal), 4)}
    for mod in ("대화형", "문서형"):
        ds = [d for d in test_scores if MODALITY[anchors[d]["domain"]] == mod]
        y = [anchors[d]["satisfied"] for d in ds]
        s = [test_scores[d] for d in ds]
        o = [OUTCOME_ORD.get(anchors[d]["outcome"], 0) for d in ds]
        g = [anchors[d]["domain"] for d in ds]
        anchor[f"_{mod}"] = {"within_domain_auc": round(within_group_auc(y, s, g), 4),
                             "partial_rho(도메인 통제)": round(partial_spearman(o, s, g), 4), "pooled_auc": round(auc(y, s), 4),
                             "pooled_rho": round(spearman(o, s), 4)}
    # 지방행정 기관별 라벨 분포 진단
    org_diag = collections.defaultdict(lambda: {"n": 0, "sat": 0, "score": []})
    for d, sc in test_scores.items():
        a = anchors[d]
        if a["domain"] == "지방행정기관":
            org_diag[a["org"]]["n"] += 1
            org_diag[a["org"]]["sat"] += a["satisfied"]
            org_diag[a["org"]]["score"].append(sc)
    anchor["_지방행정_기관별"] = {o: {"n": v["n"], "sat_rate": round(v["sat"] / v["n"], 3), "mean_score": round(float(np.mean(v["score"])), 3)}
                              for o, v in sorted(org_diag.items(), key=lambda x: -x[1]["n"]) if v["n"] >= 5}
    ds = [d for d in test_scores if anchors[d]["domain"] == "지방행정기관"]
    anchor["_지방행정_기관통제"] = {"partial_rho(기관 통제)": round(partial_spearman([OUTCOME_ORD[anchors[d]["outcome"]] for d in ds],
                                                                            [test_scores[d] for d in ds], [anchors[d]["org"] for d in ds]), 4),
                               "within_org_auc": round(within_group_auc([anchors[d]["satisfied"] for d in ds], [test_scores[d] for d in ds],
                                                                        [anchors[d]["org"] for d in ds]), 4)}
    R["P7-1_anchor"] = anchor
    write_json(stage_dir("05_judge/calibration") / "calibration.json",
               {"method": "도메인별 — dev 앵커 300건 이상이면 isotonic, 아니면 Platt", "score": "4차원 집계(대화 단위: "
                + json.dumps({m: how_choice[m]["chosen"] for m in how_choice}, ensure_ascii=False) + ")", "params": cal_params})

    # ---- 근거 span 실재율 · 판정불가 비율
    span_ok = span_n = 0
    unk = collections.defaultdict(lambda: [0, 0])
    for m, lab in by_exp["anchor_test"]:
        if not lab:
            continue
        resp = "".join(m["response"].split())
        for d in DIMS:
            for sp in lab[d].get("span", []):
                span_n += 1
                span_ok += "".join(str(sp).split()) in resp
        key = "엘지유플러스 금액마스킹" if m["has_charge_mask"] and m["domain"] == "엘지유플러스" else (
            "엘지유플러스 기타" if m["domain"] == "엘지유플러스" else "기타 대화형" if m["modality"] == "대화형" else "문서형")
        unk[key][0] += lab["정확도"]["status"] == "판정불가"
        unk[key][1] += 1
    gnd_unavail = collections.defaultdict(lambda: [0, 0])
    for m, lab in by_exp["anchor_test"]:
        if lab and m["modality"] == "문서형":
            k = "인용 원문 미확보 포함" if any(s in ("text_unavailable", "unresolved") for s in m["cite_status"]) else (
                "인용 전부 확보" if m["cite_status"] else "인용 없음")
            gnd_unavail[k][0] += lab["근거성"]["status"] == "판정불가"
            gnd_unavail[k][1] += 1
    R["span_in_response_rate"] = round(span_ok / max(span_n, 1), 4)
    R["unknown_rate_accuracy"] = {k: round(a / max(b, 1), 4) for k, (a, b) in unk.items()}
    R["unknown_rate_grounding_doc"] = {k: round(a / max(b, 1), 4) for k, (a, b) in gnd_unavail.items()}
    # 실제 상담 응답(앵커 test)에 준 점수 분포 — 천장 효과·차원별 쓰임새 진단
    dist = collections.defaultdict(collections.Counter)
    for m, lab in by_exp["anchor_test"]:
        for d in DIMS:
            if lab and d in lab:
                st = lab[d]["status"]
                dist[f"{m['modality']}|{d}"][str(lab[d]["score"]) if st == "score" else st] += 1
    R["real_response_score_dist"] = {k: {"n": sum(v.values()), **{s: round(c / sum(v.values()), 4) for s, c in sorted(v.items())}}
                                     for k, v in sorted(dist.items())}

    # ---- 쌍 판별 (P7-4b) · 유형별 · 법령 노출 층화 (P7-6)
    def pairs_of(exp, filt=lambda m: True):
        g, b = {}, {}
        for m, lab in by_exp[exp]:
            if not filt(m):
                continue
            (g if m["side"] == "good" else b)[m["pair_id"]] = (m, lab)
        return [(g[k][0], g[k][1], b[k][1]) for k in g if k in b]
    pr = pairs_of("pairs_test")
    pair_res = {}
    for dom, *_ in DOMAINS:
        for d in DIMS:
            rows = [(lg, lb, m["dimension"]) for m, lg, lb in pr if m["domain"] == dom and m["dimension"] == d]
            if rows:
                a, n, cov = pair_acc(rows)
                pair_res[f"{dom}|{MODALITY[dom]}|{d}"] = {"pair_acc": round(a, 4), "n": n}
    R["P7-4b_pairs_by_domain_dim"] = pair_res
    types = collections.defaultdict(list)
    for m, lg, lb in pr:
        types[f"{m['modality']}|{m['dimension']}|{m['ptype']}"].append((lg, lb, m["dimension"]))
    R["pairs_by_type"] = {k: {"pair_acc": round(pair_acc(v)[0], 4), "n": len(v)} for k, v in sorted(types.items())}
    g6 = [(lg, lb) for m, lg, lb in pr if m["ptype"].startswith("G6")]
    R["G6_detection_rate(나쁜 쪽 근거성 ≤2)"] = round(np.mean([dim_score(lb, "근거성") is not None and dim_score(lb, "근거성") <= 2 for _, lb in g6]), 4) if g6 else None
    # 유형별: 없는 조 번호(저장소 조회로 확정) vs 지어낸 법령명(오프라인 스냅샷에선 '해석 실패'로만 남는다, D-22)
    g6t = collections.defaultdict(list)
    for m, lg, lb in pr:
        if m["ptype"].startswith("G6"):
            g6t[m["ptype"]].append(dim_score(lb, "근거성") is not None and dim_score(lb, "근거성") <= 2)
    R["G6_detection_by_type"] = {k: {"rate": round(float(np.mean(v)), 4), "n": len(v), "missed": int(len(v) - sum(v))} for k, v in sorted(g6t.items())}
    # 법령 노출 층화: 학습(train) 쌍·인용에 나온 조문/법령
    seen_art, seen_law = set(), set()
    for c in read_jsonl(stage_dir("03_grounding") / "citations.jsonl"):
        if c["split"] == "train" and c.get("law_id"):
            seen_law.add(c["law_id"])
            if c.get("jo"):
                seen_art.add((c["law_id"], c["jo"], c.get("jo_branch", 0)))
    cites_by_unit = collections.defaultdict(list)
    for c in read_jsonl(stage_dir("03_grounding") / "citations.jsonl"):
        cites_by_unit[c["unit_id"]].append(c)
    strata = collections.defaultdict(list)
    for m, lg, lb in pr:
        if m["dimension"] != "근거성" or m["modality"] != "문서형":
            continue
        cs = [c for c in cites_by_unit.get(m["unit_id"], []) if c["cite_status"] == "valid"]
        if not cs:
            continue
        if any(c["law_id"] not in seen_law for c in cs):
            k = "③ 처음 보는 법령"
        elif any((c["law_id"], c["jo"], c.get("jo_branch", 0)) not in seen_art for c in cs):
            k = "② 본 법령의 처음 보는 조문"
        else:
            k = "① 학습에서 본 조문"
        strata[k].append((lg, lb, "근거성"))
    st_res = {}
    for k, rows in sorted(strata.items()):
        a, n, _ = pair_acc(rows)
        accs = np.array([1.0 if (dim_score(g, "근거성") or 0) > (dim_score(b, "근거성") or 0) else
                         (0.5 if dim_score(g, "근거성") == dim_score(b, "근거성") else 0.0) for g, b, _ in rows])
        st_res[k] = {"pair_acc": round(a, 4), "n": n, "ci": [round(x, 4) for x in bootstrap_ci(np.mean, accs, n=500)]}
    R["P7-6_law_exposure"] = st_res
    if "① 학습에서 본 조문" in st_res and "③ 처음 보는 법령" in st_res:
        R["P7-6_drop(①−③)"] = round(st_res["① 학습에서 본 조문"]["pair_acc"] - st_res["③ 처음 보는 법령"]["pair_acc"], 4)

    # ---- P7-7 기관 모드 vs 연구 모드 (같은 test 단위)
    po = pairs_of("org_pairs")
    test_units_org = {m["unit_id"] for m, _, _ in po}
    p77 = {}
    for mod in ("대화형", "문서형"):
        for d in DIMS:
            r_rows = [(lg, lb, d) for m, lg, lb in pr if m["modality"] == mod and m["dimension"] == d and m["source"] == "research"]
            r_same = [(lg, lb, d) for m, lg, lb in pr if m["modality"] == mod and m["dimension"] == d and m["source"] == "research"
                      and m["unit_id"] in test_units_org]
            o_all = [(lg, lb, d) for m, lg, lb in po if m["modality"] == mod and m["dimension"] == d]
            o_pass = [(lg, lb, d) for m, lg, lb in po if m["modality"] == mod and m["dimension"] == d and m.get("auto_review") == "pass"]
            if not r_rows and not o_all:
                continue
            ra, oa = pair_acc(r_rows)[0], pair_acc(o_all)[0]
            p77[f"{mod}|{d}"] = {"research": round(ra, 4), "research_n": len(r_rows), "research_same_units": round(pair_acc(r_same)[0], 4) if r_same else None,
                                 "org_all": round(oa, 4), "org_n": len(o_all), "org_auto_pass": round(pair_acc(o_pass)[0], 4) if o_pass else None,
                                 "diff(org_all−research)": round(oa - ra, 4) if ra == ra and oa == oa else None}
    R["P7-7_org_vs_research"] = p77
    # 도메인별 기관 모드 판별력 vs 앵커 ρ (한 표에 나란히, 상관 계수는 내지 않는다)
    R["P7-7_by_domain"] = {dom: {"org_pair_acc": round(pair_acc([(lg, lb, m["dimension"]) for m, lg, lb in po if m["domain"] == dom])[0], 4),
                                 "anchor_rho": anchor[dom]["rho"]} for dom, *_ in DOMAINS}

    # ---- P7-5 문체 불변성
    sty = collections.defaultdict(dict)
    for m, lab in by_exp["style"]:
        sty[m["unit_id"]][m["style"]] = lab
    st = {}
    for d in ("정확도", "관련성", "근거성"):
        diffs = [abs(dim_score(v["formal"], d) - dim_score(v["chat"], d)) for v in sty.values()
                 if "formal" in v and "chat" in v and dim_score(v.get("formal"), d) is not None and dim_score(v.get("chat"), d) is not None]
        st[d] = {"mean_abs_diff": round(float(np.mean(diffs)), 4) if diffs else None, "within_1": round(float(np.mean([x <= 1 for x in diffs])), 4) if diffs else None,
                 "n": len(diffs)}
    R["P7-5_style_invariance"] = st

    # ---- P7-3 양식 전이 (같은 표본의 제 양식 어댑터 결과와 비교)
    xm = dialog_scores(by_exp["xmod"], "mean")
    own = {d: test_scores[d] for d in xm if d in test_scores}
    p73 = {}
    for mod in ("대화형", "문서형"):
        ds = [d for d in xm if MODALITY[anchors[d]["domain"]] == mod and d in own]
        y = [anchors[d]["satisfied"] for d in ds]
        g = [anchors[d]["domain"] for d in ds]
        p73[f"{mod} 시험"] = {"own_adapter_auc": round(within_group_auc(y, [own[d] for d in ds], g), 4),
                            "other_adapter_auc": round(within_group_auc(y, [xm[d] for d in ds], g), 4), "n": len(ds)}
    R["P7-3_modality_transfer"] = p73

    # ---- 베이스 zero-shot 대비 개선
    zp = pairs_of("zs_pairs")
    imp = {}
    pr_map = {m["pair_id"]: (lg, lb) for m, lg, lb in pr}
    for d in DIMS:
        z = [(lg, lb, d) for m, lg, lb in zp if m["dimension"] == d]
        t = [(pr_map[m["pair_id"]][0], pr_map[m["pair_id"]][1], d) for m, _, _ in zp if m["dimension"] == d and m["pair_id"] in pr_map]
        imp[d] = {"zero_shot_pair_acc": round(pair_acc(z)[0], 4), "trained_pair_acc(same pairs)": round(pair_acc(t)[0], 4), "n": len(z)}
    zs_scores = dialog_scores(by_exp["zs_anchor"], "mean")
    for mod in ("대화형", "문서형"):
        ds = [d for d in zs_scores if MODALITY[anchors[d]["domain"]] == mod and d in test_scores]
        y = [anchors[d]["satisfied"] for d in ds]
        g = [anchors[d]["domain"] for d in ds]
        imp[f"anchor_{mod}"] = {"zero_shot_within_auc": round(within_group_auc(y, [zs_scores[d] for d in ds], g), 4),
                                "trained_within_auc(same dialogs)": round(within_group_auc(y, [test_scores[d] for d in ds], g), 4), "n": len(ds)}
    R["improvement_vs_zero_shot"] = imp

    # ---- P7-2 LODO
    lodo = {}
    lodo_scores = collections.defaultdict(lambda: collections.defaultdict(list))
    for m, lab in by_exp["lodo"]:
        a = aggregate(lab) if lab else None
        if a is not None:
            lodo_scores[m["fold"]][m["dialog_id"]].append(a)
    for dom, ds in lodo_scores.items():
        how = how_choice[MODALITY[dom]]["chosen"]
        f = {"mean": np.mean, "min": np.min, "p25": lambda x: np.percentile(x, 25), "last": lambda x: x[-1]}[how]
        sc = {d: float(f(v)) for d, v in ds.items()}
        y = [anchors[d]["satisfied"] for d in sc]
        lp = pairs_of("lodo_pairs", lambda m, dom=dom: m["fold"] == dom)
        own_same = [test_scores[d] for d in sc if d in test_scores]
        y_same = [anchors[d]["satisfied"] for d in sc if d in test_scores]
        lodo[dom] = {"modality": MODALITY[dom], "lodo_auc": round(auc(y, list(sc.values())), 4), "n_dialogs": len(sc),
                     "in_domain_auc(same dialogs, 본 어댑터)": round(auc(y_same, own_same), 4) if own_same else None,
                     "lodo_pair_acc": round(pair_acc([(lg, lb, m["dimension"]) for m, lg, lb in lp])[0], 4) if lp else None}
        # 같은 쌍을 본 어댑터(그 도메인을 보고 학습)로 채점한 판별 — 참고(학습 규모가 달라 하락폭에 규모 차이가 섞인다)
        same = [(pr_map[m["pair_id"]][0], pr_map[m["pair_id"]][1], m["dimension"]) for m, _, _ in lp if m["pair_id"] in pr_map]
        if same:
            lodo[dom]["in_domain_pair_acc(same pairs, 본 어댑터)"] = round(pair_acc(same)[0], 4)
        # 같은 쌍을 같은 규모 대조 어댑터(SFT 1,500, 그 도메인 포함)로 — LODO 하락폭(보조 '실제 성능', D-21)
        lc = pairs_of("lodo_pairs_ctrl", lambda m, dom=dom: m["fold"] == dom)
        if lc:
            lodo[dom]["ctrl_pair_acc(same pairs, 같은 규모·도메인 포함)"] = round(pair_acc([(lg, lb, m["dimension"]) for m, lg, lb in lc])[0], 4)
            if lodo[dom]["lodo_pair_acc"] is not None:
                lodo[dom]["pair_acc_drop"] = round(lodo[dom]["ctrl_pair_acc(same pairs, 같은 규모·도메인 포함)"] - lodo[dom]["lodo_pair_acc"], 4)
    if lodo:
        conv = [v["lodo_auc"] for k, v in lodo.items() if v["modality"] == "대화형"]
        doc = [v["lodo_auc"] for k, v in lodo.items() if v["modality"] == "문서형"]
        lodo["_대화형_평균"] = round(float(np.mean(conv)), 4) if conv else None
        lodo["_문서형_평균"] = round(float(np.mean(doc)), 4) if doc else None
    R["P7-2_lodo"] = lodo

    # ---- 안정성 (P6 신호)
    stab = collections.defaultdict(lambda: collections.defaultdict(dict))
    for m, lab in by_exp["stab"]:
        stab[(m["fold"], m["grp"])][m["unit_id"]][m["rep"]] = aggregate(lab) if lab else None
    stab_res = {}
    for (dom, grp), v in stab.items():
        diffs = [abs(x[1] - x[2]) for x in v.values() if x.get(1) is not None and x.get(2) is not None]
        stab_res.setdefault(dom, {})[grp] = round(float(np.mean(diffs)), 4) if diffs else None
    for dom, v in stab_res.items():
        if v.get("target") is not None and v.get("ref"):
            v["ratio"] = round(v["target"] / max(v["ref"], 1e-6), 4)
    R["stability"] = stab_res
    sm = collections.defaultdict(lambda: collections.defaultdict(dict))
    for m, lab in by_exp["stab_main"]:
        sm[m["fold"]][m["unit_id"]][m["rep"]] = aggregate(lab) if lab else None
    R["stability_main_ref"] = {mod: round(float(np.mean([abs(x[1] - x[2]) for x in v.values() if x.get(1) is not None and x.get(2) is not None])), 4)
                               for mod, v in sm.items()}

    # ---- H4 대리 (교사 판정과의 상관, 사람 아님)
    tp = W() / "teacher_h4_out.jsonl"
    if tp.exists():
        tlab = {o["id"]: parse_output(o["text"]) for o in read_jsonl(tp)}
        h4 = {}
        jl = {m["unit_id"]: lab for m, lab in by_exp["h4"]}
        for d in DIMS:
            xs, ys = [], []
            for uid, lab in jl.items():
                t = tlab.get(f"h4|{uid}")
                a, b = dim_score(lab, d), dim_score(t, d)
                if a is not None and b is not None:
                    xs.append(a)
                    ys.append(b)
            if len(xs) >= 10:
                h4[d] = {"rho": round(spearman(xs, ys), 4), "ci": [round(x, 4) for x in bootstrap_ci(spearman, np.array(xs), np.array(ys), n=500)],
                         "n": len(xs)}
        vals = [v["rho"] for v in h4.values() if v["rho"] == v["rho"]]
        h4["_4차원_평균_rho"] = round(float(np.mean(vals)), 4) if vals else None
        h4["_note"] = "LLM 대리(교사 모델, 정답 참고 자료 사용) — 사람 판정이 아니다. 계획서 ρ≥0.70(사람 400턴)은 판정 보류(D-08)."
        R["P7-4_h4_proxy"] = h4
        # 상한 점검(D-20): 정답 참고 자료를 보는 교사 모델의 턴 점수도 상담 결과(만족)를 가려내는가 — 같은 400턴, 판정 모델과 나란히
        ceil = {}
        for name, labs in (("teacher(정답 참고)", {uid: tlab.get(f"h4|{uid}") for uid in jl}), ("판정 모델", jl)):
            y, s, g = [], [], []
            for m, _ in by_exp["h4"]:
                lab = labs.get(m["unit_id"])
                a = anchors.get(m["dialog_id"])
                v = aggregate(lab) if lab else None
                if v is None or not a or a.get("satisfied") is None:
                    continue
                y.append(a["satisfied"])
                s.append(v)
                g.append(m["domain"])
            if len(set(y)) == 2:
                ceil[name] = {"n": len(y), "within_domain_auc": round(within_group_auc(y, s, g), 4), "pooled_auc": round(auc(y, s), 4)}
        R["anchor_ceiling_teacher_vs_judge"] = ceil
    if tp.exists():
        from .metrics import krippendorff_alpha_ordinal
        za = {m["item_id"]: lab for m, lab in by_exp["pilot_zs"]}
        h1 = {}
        for d in DIMS:
            A, B, st_same, within1, n = [], [], 0, 0, 0
            for iid, lb in za.items():
                la = tlab.get(f"pilot|{iid}")
                if not la or not lb:
                    continue
                n += 1
                sa, sb = la[d]["status"], lb[d]["status"]
                st_same += sa == sb
                a, b = dim_score(la, d), dim_score(lb, d)
                A.append(a if a is not None else np.nan)
                B.append(b if b is not None else np.nan)
                if a is not None and b is not None:
                    within1 += abs(a - b) <= 1
            both = sum(1 for x, y in zip(A, B) if x == x and y == y)
            h1[d] = {"alpha_ordinal": round(krippendorff_alpha_ordinal(np.array([A, B])), 4), "within_1": round(within1 / max(both, 1), 4),
                     "status_agree": round(st_same / max(n, 1), 4), "n": n}
        h1["_note"] = "H1 LLM 대리 — 평가자 A=교사 모델(gemma-4-31B-it), B=베이스 zero-shot. 사람 두 평가자 일치도가 아니다(D-06). 기준: α≥0.67 · ±1 일치≥85% · 상태 일치≥90%."
        R["H1_pilot_proxy"] = h1
    write_json(stage_dir("07_validation") / "results.json", R)
    print(json.dumps({k: R[k] for k in ("json_valid_rate", "aggregation_dev", "P7-2_lodo") if k in R}, ensure_ascii=False, indent=1))
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["requests", "judge", "teacher", "score"])
    a = ap.parse_args()
    if a.step == "requests":
        step_requests(Ctx())
    elif a.step == "judge":
        step_judge()
    elif a.step == "teacher":
        step_teacher()
    else:
        step_score()


if __name__ == "__main__":
    main()
