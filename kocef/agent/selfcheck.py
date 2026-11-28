"""P9 ③ (후속, 여력 시) — 답변 초안 자가 검증 루프: 초안 → 판정 모델(D2) 채점 → 기준 미달이면 평가를 반영해 다시 쓰기.

목표(계획서 P9): 자가 검증 루프 적용 시 초안 4차원 평균 0.5점 이상 개선.
- 문항: 공공 문서형 test(중앙·지방행정, 성남시 제외)에서 200개. 입력은 제목·질의와 로컬 법령 저장소 검색 조문(상위 3개)뿐이다
  — 과거 답변의 인용을 재사용하거나 모델이 조문을 만들지 않게 한다(계획서 법령 규칙).
- 초안·재작성 모델: 판정 모델 베이스 선정에서 채택되지 않은 외부 모델(gemma-4-12B-it). 판정 모델과 다르다.
- 기준 미달: 적용되는 차원 중 하나라도 3점 이하이거나, 인용 검사기가 없는 조문·현행 목록에 없는 법령명을 찾은 경우. 한 번만 다시 쓴다.
- 개선 측정: ⑴ 판정 모델(루프가 쓰는 채점기 — 자기 채점이라 부풀 수 있다) ⑵ 교사 모델(gemma-4-31B-it, 정답 참고 자료를 봄,
  루프에 쓰지 않은 독립 채점). 문서형은 일관성이 해당 없으므로 정확도·관련성·근거성 평균이다.
실행: python -m kocef.agent.selfcheck --step all → 07_validation/agent_selfcheck/
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys

import numpy as np

from ..common import SEED, read_json, read_jsonl, stage_dir, write_json, write_jsonl

DOC_DIMS = ("정확도", "관련성", "근거성")
N_ITEMS = 200


def OUT():
    p = stage_dir("07_validation") / "agent_selfcheck"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _drafter():
    return read_json(stage_dir("05_judge/p50") / "selection.json")["not_selected_models"][0]


def _draft_messages(it, evtxt, prev=None, feedback=None):
    base = (f"다음 민원에 답변을 작성하세요(5~10문장, 공문체). 근거 법령은 아래 참고 조문에 있는 것만 법령명과 조 번호로 밝히고, "
            f"참고 조문에 없으면 법령을 지어내지 말고 일반 안내로 답하세요.\n\n제목: {it.get('title', '')}\n질의: {it['question']}"
            f"\n\n[참고 조문(로컬 법령 저장소 검색 결과)]\n{evtxt}")
    msgs = [{"role": "system", "content": "당신은 민원 담당 공무원입니다."}, {"role": "user", "content": base}]
    if prev is not None:
        msgs += [{"role": "assistant", "content": prev},
                 {"role": "user", "content": "아래는 위 답변을 점검한 결과입니다. 지적된 부분을 고쳐 답변 전체를 다시 쓰세요. "
                                             "참고 조문 밖의 조문을 만들지 말고, 답변만 쓰세요.\n\n" + feedback}]
    return msgs


def _feedback(lab, cites):
    lines = []
    for d in DOC_DIMS:
        x = (lab or {}).get(d, {})
        if x.get("status") == "score" and x["score"] <= 3:
            sp = " / ".join(str(s) for s in x.get("span", [])[:3])
            what = {"정확도": "사실·안내 내용이 맞지 않거나 불확실함", "관련성": "질의에 직접 답하지 않음",
                    "근거성": "근거 조문과 맞지 않거나 근거 없이 단정함"}[d]
            lines.append(f"- {d} {x['score']}점: {what}" + (f" (문제 구절: {sp})" if sp else ""))
    for c in cites:
        if c.get("cite_status") in ("nonexistent", "repealed"):
            lines.append(f"- 인용 검사: '{c.get('law_name') or c.get('law_name_raw')} 제{c.get('jo')}조'는 현행 법령에 없는 조문입니다.")
        elif c.get("cite_status") == "unresolved" and c.get("name_absent"):
            lines.append(f"- 인용 검사: '{c.get('law_name_raw')}'는 현행 법령 목록에 없는 법령명입니다.")
    return "\n".join(lines)


def _needs_fix(lab, cites):
    if lab is None:
        return True
    low = any(lab.get(d, {}).get("status") == "score" and lab[d]["score"] <= 3 for d in DOC_DIMS)
    bad_cite = any(c.get("cite_status") in ("nonexistent", "repealed") or (c.get("cite_status") == "unresolved" and c.get("name_absent"))
                   for c in cites)
    return low or bad_cite


def _mean(lab):
    xs = [lab[d]["score"] for d in DOC_DIMS if lab and lab.get(d, {}).get("status") == "score"]
    return float(np.mean(xs)) if xs else None


def _vllm(model, inp, out, py, lora=None, temperature=0.0, max_tokens=900, max_len=12288):
    if out.exists():
        return
    cmd = [py, "-m", "kocef.judge.vllm_run", "--model", model, "--inp", str(inp), "--out", str(out), "--think", "off",
           "--max-tokens", str(max_tokens), "--temperature", str(temperature), "--max-model-len", str(max_len)]
    if lora:
        cmd += ["--lora", lora]
    subprocess.run(cmd, check=True)


def step_prepare():
    from ..grounding.bundle import Grounder
    units = [u for u in read_jsonl(stage_dir("01_corpus") / "units.jsonl")
             if u["modality"] == "문서형" and u["split"] == "test" and u["domain"] in ("중앙행정기관", "지방행정기관") and u.get("eligible", True)]
    rng = random.Random(SEED + 31)
    rng.shuffle(units)
    g = Grounder()
    items = []
    for u in units[:N_ITEMS]:
        ev, _, _ = g.bundle("", u["question"], u.get("title", ""), cites=[], k=3)
        evtxt = "\n".join(f"- {e['law_name']} {e['jo_label']}: {e['text'][:500]}" for e in ev) or "(검색 결과 없음)"
        items.append({"item_id": u["unit_id"], "dialog_id": u["dialog_id"], "domain": u["domain"], "title": u.get("title", ""),
                      "question": u["question"], "evtxt": evtxt})
    write_jsonl(OUT() / "items.jsonl", items)
    write_jsonl(OUT() / "draft_requests.jsonl", [{"id": it["item_id"], "messages": _draft_messages(it, it["evtxt"])} for it in items])
    print("items", len(items))


def _judge(texts, tag, py):
    """texts: {item_id: 응답} → 판정 모델(문서형 어댑터) 라벨 + 인용 검사 결과."""
    from ..grounding.bundle import Grounder
    from ..judge.infer import enforce_rules, record_to_messages
    from ..judge.prompt import parse_output
    items = {it["item_id"]: it for it in read_jsonl(OUT() / "items.jsonl")}
    g = Grounder()
    reqs, metas = [], {}
    for iid, resp in texts.items():
        it = items[iid]
        msgs, meta = record_to_messages({"modality": "문서형", "question": it["question"], "title": it["title"], "response": resp}, g)
        reqs.append({"id": iid, "messages": msgs, "lora": "doc"})
        metas[iid] = meta
    write_jsonl(OUT() / f"judge_{tag}_requests.jsonl", reqs)
    sel = read_json(stage_dir("05_judge/p50") / "selection.json")
    op = OUT() / f"judge_{tag}_out.jsonl"
    _vllm(sel["base_model"], OUT() / f"judge_{tag}_requests.jsonl", op, py, lora=f"doc={stage_dir('05_judge') / 'adapter_doc' / 'final'}",
          max_tokens=600)
    return {o["id"]: (enforce_rules(parse_output(o["text"]), metas[o["id"]], False), metas[o["id"]]["cites"]) for o in read_jsonl(op)}


def _clean(t):
    from ..counterfactual.llm_tasks import clean_generated
    return clean_generated(t or "").strip()


def step_loop(py=sys.executable):
    items = {it["item_id"]: it for it in read_jsonl(OUT() / "items.jsonl")}
    _vllm(_drafter(), OUT() / "draft_requests.jsonl", OUT() / "draft_out.jsonl", py, temperature=0.3)
    drafts = {o["id"]: _clean(o["text"]) for o in read_jsonl(OUT() / "draft_out.jsonl")}
    j1 = _judge(drafts, "draft", py)
    fix = {iid: _feedback(*j1[iid]) for iid in drafts if _needs_fix(*j1[iid])}
    write_jsonl(OUT() / "rewrite_requests.jsonl", [{"id": iid, "messages": _draft_messages(items[iid], items[iid]["evtxt"], drafts[iid], fb or
                                                                                         "- 판정 결과를 읽지 못했습니다. 질의에 직접 답하고 근거를 분명히 하세요.")}
                                                    for iid, fb in fix.items()])
    _vllm(_drafter(), OUT() / "rewrite_requests.jsonl", OUT() / "rewrite_out.jsonl", py, temperature=0.3)
    rew = {o["id"]: _clean(o["text"]) for o in read_jsonl(OUT() / "rewrite_out.jsonl")}
    j2 = _judge(rew, "rewrite", py)
    final = {iid: (rew[iid] if iid in rew else drafts[iid]) for iid in drafts}
    write_jsonl(OUT() / "loop.jsonl", [{"item_id": iid, "draft": drafts[iid], "rewritten": iid in rew, "final": final[iid],
                                        "judge_draft": j1[iid][0], "judge_final": (j2[iid][0] if iid in rew else j1[iid][0]),
                                        "feedback": fix.get(iid)} for iid in drafts])


def step_teacher(py=sys.executable):
    """독립 채점 — 초안과 최종 답변을 교사 모델이 정답 참고 자료와 함께 채점한다(루프에는 쓰지 않음)."""
    from ..counterfactual import llm_tasks as LT
    from ..counterfactual.build import TEACHER
    from ..grounding.bundle import Grounder
    items = {it["item_id"]: it for it in read_jsonl(OUT() / "items.jsonl")}
    probes = {p["dialog_id"]: p for p in read_jsonl(stage_dir("02_derived") / "probes.jsonl")}
    g = Grounder()
    reqs = []
    for r in read_jsonl(OUT() / "loop.jsonl"):
        it = items[r["item_id"]]
        for side in ("draft", "final"):
            if side == "final" and not r["rewritten"]:
                continue
            ev, hints, _ = g.bundle(r[side], it["question"], it["title"])
            reqs.append({"id": f"{side}|{r['item_id']}", "messages": LT.teacher_messages(
                "문서형", r[side], question=it["question"], title=it["title"], evidence=ev, hints=hints,
                qa=probes.get(it["dialog_id"], {}).get("qa", []))})
    write_jsonl(OUT() / "teacher_requests.jsonl", reqs)
    _vllm(TEACHER, OUT() / "teacher_requests.jsonl", OUT() / "teacher_out.jsonl", py, max_tokens=700, max_len=16384)  # 교사 실행과 같은 설정


def step_score():
    from ..judge.infer import enforce_rules
    from ..judge.prompt import parse_output
    from ..grounding.bundle import Grounder
    g = Grounder()
    loop = list(read_jsonl(OUT() / "loop.jsonl"))
    tout = {o["id"]: o["text"] for o in read_jsonl(OUT() / "teacher_out.jsonl")}

    def teacher(side, r):
        lab = parse_output(tout.get(f"{side}|{r['item_id']}"))
        return enforce_rules(lab, {"cites": g.check(r[side])}, False)
    rows = []
    for r in loop:
        td = teacher("draft", r)
        tf = teacher("final", r) if r["rewritten"] else td
        rows.append({"rewritten": r["rewritten"], "j_d": _mean(r["judge_draft"]), "j_f": _mean(r["judge_final"]),
                     "t_d": _mean(td), "t_f": _mean(tf), "t_dims_d": {d: (td or {}).get(d, {}).get("score") for d in DOC_DIMS},
                     "t_dims_f": {d: (tf or {}).get(d, {}).get("score") for d in DOC_DIMS}})

    def gain(a, b, sub):
        xs = [(x[a], x[b]) for x in sub if x[a] is not None and x[b] is not None]
        if not xs:
            return None
        d = np.array([y - x for x, y in xs])
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        return {"before": round(float(np.mean([x for x, _ in xs])), 3), "after": round(float(np.mean([y for _, y in xs])), 3),
                "gain": round(float(d.mean()), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                "n": len(xs)}
    rw = [x for x in rows if x["rewritten"]]
    per_dim = {}
    for d in DOC_DIMS:
        xs = [(x["t_dims_d"][d], x["t_dims_f"][d]) for x in rw if x["t_dims_d"][d] is not None and x["t_dims_f"][d] is not None]
        if xs:
            per_dim[d] = {"before": round(float(np.mean([a for a, _ in xs])), 3), "after": round(float(np.mean([b for _, b in xs])), 3), "n": len(xs)}
    R = {"note": "P9 ③ 자가 검증 루프(초안 → 판정 모델 채점 → 기준 미달이면 1회 재작성). 공공 문서형 test 200문항, 성남시 제외. "
                 "판정 모델 기준은 루프가 쓰는 채점기라 부풀 수 있어 교사 모델(독립, 정답 참고) 기준을 함께 싣는다.",
         "drafter": _drafter(), "n_items": len(rows), "rewritten_rate": round(len(rw) / max(len(rows), 1), 3),
         "전체 문항 — 판정 모델": gain("j_d", "j_f", rows), "전체 문항 — 교사 모델(독립)": gain("t_d", "t_f", rows),
         "다시 쓴 문항 — 판정 모델": gain("j_d", "j_f", rw), "다시 쓴 문항 — 교사 모델(독립)": gain("t_d", "t_f", rw),
         "다시 쓴 문항 — 교사 모델 차원별": per_dim, "target": "초안 4차원 평균 +0.5점 이상(문서형은 정확도·관련성·근거성 평균)"}
    write_json(OUT() / "results.json", R)
    b = read_json(stage_dir("07_validation") / "agent_baseline.json")
    b["④ 자가 검증 루프(초안 개선)"] = {k: R[k] for k in ("drafter", "n_items", "rewritten_rate", "전체 문항 — 판정 모델", "전체 문항 — 교사 모델(독립)",
                                                     "다시 쓴 문항 — 교사 모델(독립)", "target")}
    write_json(stage_dir("07_validation") / "agent_baseline.json", b)
    print(json.dumps(R, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["prepare", "loop", "teacher", "score", "all"])
    a = ap.parse_args()
    for s in (["prepare", "loop", "teacher", "score"] if a.step == "all" else [a.step]):
        {"prepare": step_prepare, "loop": step_loop, "teacher": step_teacher, "score": step_score}[s]()


if __name__ == "__main__":
    main()
