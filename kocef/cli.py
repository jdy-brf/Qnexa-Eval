"""kocef 명령줄 — 기관 온보딩 8단계를 그대로 따른다.

  kocef diagnose        ①② 양식 판별 + 커버리지 진단 (라벨 불필요)
  kocef law-store       ③  공개 현행 법령 스냅샷으로 로컬 법령 저장소 구축 (키 불필요)
  kocef law-sync        ③  법제처 Open API로 저장소 보강 (LAW_OC 필요)
  kocef build-benchmark ④  기관 로그 → 챗봇 평가 문항(items) + 현지 검증쌍(judge_check) + 실행 리포트
  kocef judge           ⑤  응답·검증쌍 채점 (검증쌍이면 차원별 판별 정확도 출력)
  kocef calibrate       ⑥  앵커(품질 판정 100건 내외)로 점수 보정
  kocef evaluate        ⑦  챗봇 응답을 같은 문항·같은 잣대로 채점·비교
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

DEFAULT_HF_REPO = "shareit/Qnexa-Eval"


def _adapters(args):
    """--adapters conv=PATH doc=PATH | --hf-repo REPO (HF에서 받아 adapter_conv/·adapter_doc/ 사용)."""
    ad = {}
    for spec in args.adapters or []:
        k, p = spec.split("=", 1)
        ad[{"conv": "대화형", "doc": "문서형", "대화형": "대화형", "문서형": "문서형"}[k]] = p
    if not ad and getattr(args, "hf_repo", None):
        from huggingface_hub import snapshot_download
        # 배포 어댑터만 받는다(experiments/의 실험용 어댑터는 받지 않는다)
        root = Path(snapshot_download(args.hf_repo, allow_patterns=["adapter_conv/*", "adapter_doc/*", "calibration/*"]))
        ad = {"대화형": str(root / "adapter_conv"), "문서형": str(root / "adapter_doc")}
    return ad


def _base(args, adapters):
    if args.base:
        return args.base
    for p in adapters.values():
        cfg = Path(p) / "adapter_config.json"
        if cfg.exists():
            return json.load(open(cfg))["base_model_name_or_path"]
    return "Qwen/Qwen3.5-9B"


def _grounder(law_store):
    if not law_store:
        return None
    from .grounding.bundle import Grounder
    return Grounder(Path(law_store).parent.parent if Path(law_store).is_file() else Path(law_store).parent)


def cmd_diagnose(a):
    from .coverage.institution import diagnose
    rep = diagnose(a.input, adapter_modality=a.adapter_modality, law_store=a.law_store, policy_path=a.policy,
                   instability=a.instability)
    s = rep["signals"]
    print(f"  양식        : {s['modality']} (확신도 {s['modality_confidence']:.0%})")
    print(f"  분포 거리   : 효과 크기 {s.get('distance_effect')} · 모르는 어절 차 {s.get('oov_diff')} · 길이 KS {s.get('ks_length')}")
    if s["modality"] == "문서형":
        print(f"  조문 인용률 : {s.get('citation_rate')} · 원문 확보 {s.get('store_availability')} · 학습에 나온 법령 {s.get('law_coverage')}")
    for d, v in rep["dimensions"].items():
        print(f"  {d}: {v['verdict']} — {'; '.join(v['reasons'])}")
    print(f"  종합: {rep['overall']}  권고: {' / '.join(rep['recommendations'])}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_law_store(a):
    from .grounding.search import ArticleIndex
    from .grounding.store import SNAPSHOT_REPO, LawStore
    from huggingface_hub import snapshot_download
    out = Path(a.out)
    raw = Path(snapshot_download(SNAPSHOT_REPO, repo_type="dataset", local_dir=str(out / "law_raw" / "hf_snapshot")))
    store = LawStore(out / "law_store" / "law.sqlite")
    if store.stats()["laws"] == 0:
        print(store.build_from_snapshot(next(raw.glob("data/*.parquet"))))
    idx = out / "law_store" / "article_index.pkl"
    if not idx.exists():
        ArticleIndex().build(store).save(idx)
    print("법령 저장소:", out / "law_store" / "law.sqlite", store.stats())


def cmd_law_sync(a):
    import os
    from .grounding.lawapi import LawAPI
    from .grounding.store import LawStore, norm_name, split_articles
    if not os.environ.get("LAW_OC"):
        sys.exit("LAW_OC 환경변수가 없습니다. open.law.go.kr에서 OC를 발급받고 서버 공인 IP를 등록하세요(오프라인 모드는 law-store 사용).")
    out = Path(a.out)
    api = LawAPI(out / "law_raw" / "api", out / "fetch_log.jsonl")
    store = LawStore(out / "law_store" / "law.sqlite")
    names = list(a.names or [])
    for nm in names:
        res = api.search_law(nm) or {}
        laws = (res.get("LawSearch") or {}).get("law") or []
        laws = laws if isinstance(laws, list) else [laws]
        hit = next((x for x in laws if norm_name(x.get("법령명한글", "")) == norm_name(nm) or norm_name(x.get("법령약칭명", "") or "") == norm_name(nm)), None)
        if not hit:
            print("해석 실패:", nm)
            continue
        body = api.current(hit["법령ID"]) or {}
        arts = (body.get("법령") or {}).get("조문", {}).get("조문단위", [])
        text = "\n".join(str(x.get("조문내용", "")) for x in (arts if isinstance(arts, list) else [arts]))
        cur = store.con.cursor()
        cur.execute("INSERT OR REPLACE INTO laws VALUES (?,?,?,?,?,?,?,?,?)", (hit["법령ID"], hit["법령명한글"], norm_name(hit["법령명한글"]),
                    hit.get("법령구분명", ""), hit.get("소관부처명", ""), hit.get("공포일자", ""), hit.get("시행일자", ""), "law.go.kr API", "api"))
        for x in split_articles(text):
            cur.execute("INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?)", (hit["법령ID"], x["jo"], x["jo_branch"], x["title"], x["text"], x["deleted"], "current"))
        store.con.commit()
        print("동기화:", hit["법령명한글"])


def cmd_build_benchmark(a):
    from .counterfactual.generator import build_benchmark
    rep = build_benchmark(a.input, a.out, llm_model=a.llm, law_store=a.law_store, per_dim=a.per_dim, max_items=a.max_items)
    print((Path(a.out) / "report.md").read_text(encoding="utf-8"))


def _judge_records(path, logs_path=None):
    """입력 형식 자동 인식:
    - 현지 검증쌍(response_good/bad): 양쪽을 펼친다(맥락은 --logs의 원 로그에서 찾는다)
    - 기관 로그 문서형 {doc_id, question, answer}: 답변 1건 = 1 판정
    - 기관 로그 대화형 {dialog_id, turns}: 상담사 턴마다 판정하고 대화 단위로 평균한다
    - 판정 레코드 {modality, response, ...}: 그대로"""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    logs = {}
    if logs_path:
        for l in open(logs_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                logs[str(r.get("doc_id") or r.get("dialog_id"))] = r
    recs, pairs, groups = [], [], {}

    def ctx_of(dialog_id):
        r = logs.get(str(dialog_id), {})
        if r.get("turns"):
            return {"turns": [{"spk": t.get("speaker") or t.get("spk"), "text": t["text"]} for t in r["turns"]]}
        if r.get("question"):
            return {"question": r["question"], "title": r.get("title", "")}
        return {}
    for i, r in enumerate(rows):
        if "response_good" in r:
            c = ctx_of(r.get("dialog_id"))
            uid = str(r.get("unit_id", ""))
            ti = r.get("turn_index", int(uid.split("#t")[1]) if "#t" in uid else None)
            for side in ("good", "bad"):
                rec = {"id": f"{r['pair_id']}|{side}", "modality": r["modality"], "response": r[f"response_{side}"], **c}
                if r["modality"] == "대화형" and ti is not None:
                    rec["turn_index"] = ti
                recs.append(rec)
            pairs.append(r)
        elif "answer" in r and "question" in r:
            recs.append({"id": str(r.get("doc_id", i)), "modality": "문서형", "question": r["question"], "title": r.get("title", ""),
                         "response": r["answer"], "response_raw": r["answer"]})
        elif r.get("turns") and "response" not in r:
            turns = [{"spk": "상담사" if (t.get("speaker") or t.get("spk")) in ("상담사", "상담원") else "고객", "text": t["text"]} for t in r["turns"]]
            did = str(r.get("dialog_id", i))
            for ti, t in enumerate(turns):
                if t["spk"] == "상담사" and ti > 0 and len(t["text"].replace(" ", "")) >= 12:
                    recs.append({"id": f"{did}#t{ti}", "modality": "대화형", "turns": turns, "turn_index": ti, "response": t["text"]})
                    groups.setdefault(did, []).append(f"{did}#t{ti}")
        else:
            recs.append({**r, "id": r.get("id") or r.get("item_id") or str(i)})
    return recs, pairs, groups


def cmd_judge(a):
    from .judge.infer import Judge
    ad = _adapters(a)
    recs, pairs, groups = _judge_records(a.input, a.logs)
    j = Judge(_base(a, ad), ad, grounder=_grounder(a.law_store))
    res = j.score(recs)
    by_id = {r["id"]: x for r, x in zip(recs, res)}
    with open(a.out, "w", encoding="utf-8") as f:
        for r, x in zip(recs, res):
            f.write(json.dumps({"id": r["id"], **x}, ensure_ascii=False) + "\n")
        for did, ids in groups.items():  # 대화형 로그: 대화 단위 평균(앵커 대조·보정용)
            ag = [by_id[i]["aggregate"] for i in ids if by_id[i]["aggregate"] is not None]
            f.write(json.dumps({"id": did, "aggregate": sum(ag) / len(ag) if ag else None, "level": "dialog", "n_turns": len(ag)},
                               ensure_ascii=False) + "\n")
    if pairs:
        acc = collections.defaultdict(list)
        for p in pairs:
            g, b = by_id[f"{p['pair_id']}|good"]["label"], by_id[f"{p['pair_id']}|bad"]["label"]
            d = p["dimension"]
            sg = g and g[d]["status"] == "score" and g[d]["score"]
            sb = b and b[d]["status"] == "score" and b[d]["score"]
            acc[d].append(1.0 if (sg and sb and sg > sb) else 0.5 if (sg and sb and sg == sb) else 0.0)
        print("현지 검증쌍 판별 정확도(좋은 쪽을 높게 매긴 비율):")
        for d, v in acc.items():
            print(f"  {d}: {sum(v) / len(v):.3f} (n={len(v)})")


def cmd_calibrate(a):
    import numpy as np
    from .judge import calibrate as CAL
    scores = {json.loads(l)["id"]: json.loads(l) for l in open(a.scores, encoding="utf-8") if l.strip()}
    anchors = [json.loads(l) for l in open(a.anchors, encoding="utf-8") if l.strip()]
    s, y = [], []
    for an in anchors:
        x = scores.get(an["id"])
        if x and x.get("aggregate") is not None:
            s.append(x["aggregate"])
            y.append(int(an["satisfied"]))
    p = CAL.fit(s, y, method=a.method)
    Path(a.out).write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    print("보정 파라미터:", p, "| 앵커", len(y), "건, 만족률", round(float(np.mean(y)), 3) if y else None)


def cmd_evaluate(a):
    import numpy as np
    from .judge import calibrate as CAL
    from .judge.infer import Judge
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()}
    resp = [json.loads(l) for l in open(a.responses, encoding="utf-8") if l.strip()]
    recs = []
    for r in resp:
        it = items[r["item_id"]]
        rec = {"id": f"{r['system']}|{r['item_id']}", "modality": it["modality"], "response": r["response"]}
        if it["modality"] == "대화형":
            rec.update({"turns": it["context"] + [{"spk": "상담사", "text": r["response"]}], "turn_index": len(it["context"])})
        else:
            rec.update({"question": it["query"], "title": it.get("title", "")})
        recs.append(rec)
    ad = _adapters(a)
    j = Judge(_base(a, ad), ad, grounder=_grounder(a.law_store))
    res = j.score(recs)
    cal = json.load(open(a.calibration)) if a.calibration else None
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, x in zip(recs, res):
        sysname = r["id"].split("|")[0]
        lab = x["label"]
        if not lab:
            continue
        for d in ("정확도", "관련성", "일관성", "근거성"):
            if lab[d]["status"] == "score":
                per[sysname][d].append(lab[d]["score"])
        if x["aggregate"] is not None:
            per[sysname]["_agg"].append(x["aggregate"])
    out = {}
    for sname, v in per.items():
        out[sname] = {d: round(float(np.mean(xs)), 3) for d, xs in v.items() if d != "_agg"}
        if cal:
            out[sname]["보정된 만족 확률(평균)"] = round(float(np.mean(CAL.apply(cal, v["_agg"]))), 3)
    rank = sorted(out, key=lambda k: -np.mean([v for kk, v in out[k].items() if not kk.startswith("보정")]))
    print(json.dumps({"systems": out, "relative_rank": rank, "note": "앵커 보정이 없으면 절대 점수·합격선 대신 상대 순위만 해석한다."}, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"systems": out, "relative_rank": rank}, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kocef", description="KoCEF(Qnexa-Eval) — 한국어 상담 응대 4차원 평가 프레임워크")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("diagnose", help="양식 판별 + 커버리지 진단")
    p.add_argument("--input", required=True); p.add_argument("--law-store"); p.add_argument("--adapter-modality", choices=["대화형", "문서형"])
    p.add_argument("--policy"); p.add_argument("--instability", type=float); p.add_argument("--out")
    p.set_defaults(fn=cmd_diagnose)
    p = sp.add_parser("law-store", help="공개 현행 법령 스냅샷으로 법령 저장소 구축")
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_law_store)
    p = sp.add_parser("law-sync", help="법제처 Open API로 법령 저장소 보강 (LAW_OC 필요)")
    p.add_argument("--out", required=True); p.add_argument("--names", nargs="+"); p.set_defaults(fn=cmd_law_sync)
    p = sp.add_parser("build-benchmark", help="기관 로그 → 평가 문항 + 현지 검증쌍 + 실행 리포트")
    p.add_argument("--input", required=True); p.add_argument("--out", required=True); p.add_argument("--llm")
    p.add_argument("--law-store"); p.add_argument("--per-dim", type=int); p.add_argument("--max-items", type=int)
    p.set_defaults(fn=cmd_build_benchmark)
    for name, fn, h in (("judge", cmd_judge, "응답·검증쌍 채점"), ("evaluate", cmd_evaluate, "챗봇 응답 채점·비교")):
        p = sp.add_parser(name, help=h)
        if name == "judge":
            p.add_argument("--input", required=True); p.add_argument("--out", required=True)
            p.add_argument("--logs", help="현지 검증쌍을 채점할 때 맥락을 가져올 원 기관 로그")
        else:
            p.add_argument("--items", required=True); p.add_argument("--responses", required=True); p.add_argument("--out")
            p.add_argument("--calibration")
        p.add_argument("--base"); p.add_argument("--adapters", nargs="*"); p.add_argument("--hf-repo", default=None)
        p.add_argument("--law-store")
        p.set_defaults(fn=fn)
    p = sp.add_parser("calibrate", help="앵커로 점수 보정")
    p.add_argument("--scores", required=True); p.add_argument("--anchors", required=True); p.add_argument("--out", required=True)
    p.add_argument("--method", default="auto", choices=["auto", "platt", "isotonic"]); p.set_defaults(fn=cmd_calibrate)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
