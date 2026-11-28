"""평가셋 생성기 (D1) — `kocef build-benchmark`. 기관 모드: 과업 라벨 없이 기관 상담 로그만으로 만든다.

입력 형식(JSONL, 개인정보 마스킹은 기관이 미리 한다)
  대화형 {"dialog_id", "turns": [{"speaker": "고객|상담사", "text"}], "date"?, "org"?, "satisfied"?}
  문서형 {"doc_id", "question", "answer", "title"?, "date"?, "org"?, "satisfied"?}
출력
  items.jsonl        챗봇 평가 문항 {맥락, 질의, 기준 응답, 근거 조문 키, 평가 차원} — 챗봇이 답하고 판정 모델이 채점
  judge_check.jsonl  현지 검증쌍 — 챗봇 평가 전에 판정 모델이 이 기관 데이터에서 좋고 나쁨을 가려내는지 확인
  report.md/json     실행 리포트 — 입력 양식에 해당하는 생성 경로의 검증값(protocol/validation.json). 없는 경로는 "미검증"
차원별 기관 모드 방법
  관련성: 임베딩으로 찾은 비슷한 대화의 응답(직전 질의와 겹침이 적은 것)으로 교체
  정확도: 로컬 LLM이 원 응답에서 명제를 뽑아 모순되게(LLM이 없으면 생략)
  일관성: 규칙(앞서 확인한 수치·가능 여부 뒤집기) — 대화형만
  근거성: 문서형 — 법령 저장소 규칙(G1 근거 삭제·G3 이웃 조문·G6 날조 인용) / 대화형 — 로컬 LLM이 지어낸 약속 삽입
"""
from __future__ import annotations

import collections
import json
import random
import re
from pathlib import Path

from ..common import CODE_ROOT, SEED, norm_text, read_jsonl, write_json, write_jsonl
from ..coverage.diagnose import detect_modality
from . import llm_tasks as LT
from . import rules as R

AGENT = {"상담사", "상담원", "agent", "assistant", "직원", "counselor"}
CUSTOMER = {"고객", "손님", "user", "customer", "민원인"}


def _spk(s):
    s = (s or "").strip()
    if s in AGENT:
        return "상담사"
    if s in CUSTOMER:
        return "고객"
    return s or "기타"


def to_units(records):
    """기관 로그 → 평가 단위(우리 P1 형식과 같은 필드)."""
    dialogs, units = {}, []
    for i, r in enumerate(records):
        if r.get("turns"):
            did = str(r.get("dialog_id", f"d{i}"))
            turns = []
            for t in r["turns"]:
                sp = _spk(t.get("speaker") or t.get("spk"))
                txt = norm_text(t.get("text", ""))
                if turns and turns[-1]["spk"] == sp:
                    turns[-1]["text"] += " " + txt
                else:
                    turns.append({"spk": sp, "text": txt})
            d = {"dialog_id": did, "modality": "대화형", "turns": turns, "org": r.get("org", ""), "date": r.get("date", ""),
                 "satisfied": r.get("satisfied")}
            dialogs[did] = d
            for ti, t in enumerate(turns):
                if t["spk"] != "상담사" or ti < 1:
                    continue
                vis = len(re.sub(r"\s+|<MASK>", "", t["text"]))
                if vis < 12 or turns[ti - 1]["spk"] != "고객":
                    continue
                units.append({"unit_id": f"{did}#t{ti}", "dialog_id": did, "modality": "대화형", "turn_index": ti,
                              "response": t["text"], "response_raw": t["text"], "org": d["org"], "split": "org",
                              "domain": "기관", "consulting_category": "", "satisfied": r.get("satisfied")})
        else:
            did = str(r.get("doc_id", f"q{i}"))
            d = {"dialog_id": did, "modality": "문서형", "org": r.get("org", ""), "date": r.get("date", ""),
                 "doc": {"q": norm_text(r.get("question", "")), "a": norm_text(r.get("answer", "")), "title": norm_text(r.get("title", ""))},
                 "satisfied": r.get("satisfied")}
            dialogs[did] = d
            units.append({"unit_id": f"{did}#a", "dialog_id": did, "modality": "문서형", "turn_index": 1,
                          "question": d["doc"]["q"], "title": d["doc"]["title"], "response": d["doc"]["a"],
                          "response_raw": r.get("answer", ""), "org": d["org"], "split": "org", "domain": "기관",
                          "consulting_category": "", "satisfied": r.get("satisfied"), "date": d["date"]})
    return dialogs, units


def _context(d, ti, n=14):
    return "\n".join(f"{t['spk']}: {t['text']}" for t in d["turns"][:ti][-n:])


class LocalLLM:
    """기관 모드의 로컬 LLM(vLLM, 온프레미스). 기관 로그를 외부로 보내지 않는다."""

    def __init__(self, model, gpu_mem=0.85):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=12288)
        if "3.5" in model or "gemma-4" in model.lower():
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        self.llm = LLM(**kw)

    def chat(self, msgs_list, temperature=0.7, max_tokens=1200, seed=SEED):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        ps = []
        for m in msgs_list:
            try:
                ps.append(self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                ps.append(self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
        return [o.outputs[0].text for o in self.llm.generate(ps, sp)]


def _embed(texts):
    from ..coverage.diagnose import Embedder
    e = Embedder()
    if e.m is None:
        e.fit_fallback(texts)
    return e.encode(texts)


def org_mode_pairs(dialogs, units, rng, llm=None, store=None, extractor=None, per_dim=None, decue_fn=lambda t: t):
    """기관 모드 현지 검증쌍. llm: LocalLLM 또는 None. store/extractor: 법령 저장소(있으면)."""
    pairs, reqs = [], []
    us = list(units)
    rng.shuffle(us)
    if per_dim:
        us = us[: per_dim * 2]

    def add(u, bad, p):
        if bad and bad.strip() != u["response"].strip():
            pairs.append({"pair_id": f"{u['unit_id']}|{p['dimension']}|{p['type']}", "unit_id": u["unit_id"], "dialog_id": u["dialog_id"],
                          "modality": u["modality"], "dimension": p["dimension"], "response_good": u["response"], "response_bad": bad,
                          "perturbation": p, "source": "org", "domain": u.get("domain", "기관"), "split": u.get("split", "org")})
    # 관련성 — 임베딩 이웃
    if len(us) >= 4:
        keys = []
        for u in us:
            if u["modality"] == "대화형":
                d = dialogs[u["dialog_id"]]
                keys.append(d["turns"][u["turn_index"] - 1]["text"])
            else:
                keys.append(u["question"])
        E = _embed(keys)
        S = E @ E.T
        import numpy as np
        for i, u in enumerate(us):
            order = np.argsort(-S[i])
            q_words = R.content_words(keys[i]) | R.content_words(u["response"])
            for j in order[1:30]:
                v = us[j]
                if v["dialog_id"] == u["dialog_id"] or v["modality"] != u["modality"]:
                    continue
                L, M = len(u["response"]), len(v["response"])
                if not (0.4 <= M / max(L, 1) <= 2.5) or len(R.content_words(v["response"]) & q_words) > 1:
                    continue
                add(u, v["response"], R.pert("관련성", "org_embed_neighbor_swap", "중", generator="org-embed", src_unit=v["unit_id"]))
                break
    for u in us:
        if u["modality"] == "대화형":
            d = dialogs[u["dialog_id"]]
            c = R.consistency_conv(u, d, rng)
            if c:
                add(u, c[0], dict(c[1], generator="org-rule"))
            elif llm:
                s = "중"
                reqs.append(("cons", u, s, LT.consistency_llm(_context(d, u["turn_index"]), u["response"], s)))
            if llm:
                s = rng.choice(["약", "중", "강"])
                reqs.append(("acc", u, s, LT.accuracy_org(_context(d, u["turn_index"]), u["response"], "대화형", s)))
                if rng.random() < 0.5:
                    reqs.append(("fab", u, s, LT.fabricate_conv(_context(d, u["turn_index"]), u["response"], s)))
        else:
            if llm:
                s = rng.choice(["약", "중", "강"])
                reqs.append(("acc", u, s, LT.accuracy_org(u["question"], u["response"], "문서형", s)))
            if store is not None and extractor is not None:
                cs = [extractor.status(c) for c in extractor.extract(u["response_raw"] or u["response"])]
                if cs and all(c["cite_status"] == "valid" for c in cs if c["jo"] is not None) and any(c["cite_status"] == "valid" for c in cs):
                    uu = dict(u)
                    for fn in (lambda: R.g3_neighbor(uu, cs, store, rng, decue_fn), lambda: R.g6_fabricated(uu, cs, store, rng, decue_fn),
                               lambda: R.g1_delete(uu, cs, decue_fn)):
                        r = fn()
                        if r:
                            add(u, r[0], dict(r[1], generator="org-rule"))
    if llm and reqs:
        outs = llm.chat([m for *_, m in reqs])
        for (task, u, s, _), o in zip(reqs, outs):
            j = LT.parse_json(o)
            if not j or not j.get("bad"):
                continue
            dim, typ = {"acc": ("정확도", "org_llm_proposition_flip"), "cons": ("일관성", "org_llm_contradict_earlier"),
                        "fab": ("근거성", "org_llm_fabricated_claim")}[task]
            add(u, LT.clean_generated(j["bad"]), R.pert(dim, typ, s, generator="org-llm", note=str(j.get("changed", ""))[:200]))
    return pairs


def make_items(dialogs, units, extractor=None, max_items=None):
    items = []
    for u in units:
        d = dialogs[u["dialog_id"]]
        quality = "양호(만족 기록)" if u.get("satisfied") in (True, 1, "만족") else ("미확인" if u.get("satisfied") is None else "참고용(비만족 기록)")
        if u["modality"] == "대화형":
            items.append({"item_id": u["unit_id"], "modality": "대화형", "context": d["turns"][:u["turn_index"]],
                          "query": d["turns"][u["turn_index"] - 1]["text"], "reference_response": u["response"],
                          "reference_quality": quality, "evidence_keys": [], "dims": ["정확도", "관련성", "일관성", "근거성"]})
        else:
            keys = []
            if extractor is not None:
                keys = [c.get("article_key") for c in (extractor.status(x) for x in extractor.extract(u["response_raw"] or u["response"]))
                        if c.get("cite_status") == "valid"]
            items.append({"item_id": u["unit_id"], "modality": "문서형", "context": [], "query": u["question"], "title": u.get("title", ""),
                          "reference_response": u["response"], "reference_quality": quality, "evidence_keys": keys,
                          "dims": ["정확도", "관련성", "근거성"]})
    return items[:max_items] if max_items else items


def run_report(modality, pairs, validation_path=None, has_llm=False, has_store=False, has_anchor=False):
    vp = Path(validation_path) if validation_path else CODE_ROOT / "protocol" / "validation.json"
    val = json.load(open(vp, encoding="utf-8")) if vp.exists() else {}
    paths = val.get("paths", {})
    rows = []
    cnt = collections.Counter(p["dimension"] for p in pairs)
    for dim in ("정확도", "관련성", "일관성", "근거성"):
        if dim == "일관성" and modality == "문서형":
            continue
        key = f"{modality}|{dim}|org"
        v = paths.get(key)
        rows.append({"path": key, "n_pairs": cnt.get(dim, 0), "validation": v if v else "미검증(검증 데이터에 없는 경로)"})
    notes = []
    if not has_llm:
        notes.append("로컬 LLM 없이 실행: 정확도 쌍과 대화형 근거성 쌍은 만들지 않았다(--llm 지정 시 생성).")
    if modality == "문서형" and not has_store:
        notes.append("법령 저장소 없이 실행(오프라인): 근거성 쌍을 만들지 않았고, 판정 시 근거성은 「판정 불가」가 된다.")
    if not has_anchor:
        notes.append("입력 로그에 품질 판정(satisfied)이 없다: 앵커 100건 내외를 따로 준비해 ⑥ 보정(kocef calibrate)을 거치기 전까지는 "
                     "절대 점수·합격선을 내지 않고 챗봇 간 상대 순위만 허용한다('현지 미보정').")
    notes.append("검증 범위: 6개 도메인(AI-Hub)과 성남시 시뮬레이션 안에서만 성립. 자치구·짧은 챗봇 응답은 미검증.")
    return {"modality": modality, "paths": rows, "notes": notes, "validation_source": str(vp)}


def build_benchmark(input_path, out_dir, llm_model=None, law_store=None, seed=SEED, max_items=None, per_dim=None,
                    validation_path=None):
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = list(read_jsonl(input_path))
    modality, conf, votes = detect_modality(records)
    dialogs, units = to_units(records)
    store = extractor = None
    if law_store and Path(law_store).exists():
        from ..grounding.cite import CitationExtractor
        from ..grounding.store import LawStore
        store = LawStore(law_store)
        extractor = CitationExtractor(store)
    llm = LocalLLM(llm_model) if llm_model else None
    items = make_items(dialogs, units, extractor, max_items)
    pairs = org_mode_pairs(dialogs, units, rng, llm=llm, store=store, extractor=extractor, per_dim=per_dim)
    has_anchor = any(r.get("satisfied") is not None for r in records)
    rep = run_report(modality, pairs, validation_path, has_llm=bool(llm), has_store=store is not None, has_anchor=has_anchor)
    rep.update({"input": str(input_path), "n_records": len(records), "modality_confidence": round(conf, 3), "votes": votes,
                "n_units": len(units), "n_items": len(items), "n_judge_check": len(pairs),
                "pairs_by_dim": dict(collections.Counter(p["dimension"] for p in pairs))})
    write_jsonl(out / "items.jsonl", items)
    write_jsonl(out / "judge_check.jsonl", pairs)
    write_json(out / "report.json", rep)
    L = [f"# 평가셋 생성 리포트", "", f"- 입력: `{input_path}` ({len(records)}건) — 양식 **{modality}** (확신도 {conf:.0%})",
         f"- 평가 단위 {len(units)} · 챗봇 평가 문항 {len(items)} · 현지 검증쌍 {len(pairs)} ({rep['pairs_by_dim']})", "",
         "| 생성 경로 (양식·차원·모드) | 이번에 만든 쌍 | 차원 특이성(교사 채점) | 판정 모델 쌍 판별 | 연구 모드 대비 | 성남시 사후 특이성 | 검증 쌍 수 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda x: "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    for r in rep["paths"]:
        v = r["validation"]
        name = r["path"].replace("|", " · ").replace("org", "기관 모드").replace("research", "연구 모드")
        if isinstance(v, dict):
            L.append(f"| {name} | {r['n_pairs']} | {fmt(v.get('dimension_specificity'))} | {fmt(v.get('judge_pair_acc'))} | "
                     f"{fmt(v.get('judge_pair_acc_vs_research'))} | {fmt(v.get('seongnam_posthoc_specificity'))} | {fmt(v.get('n_pairs'))} |")
        else:
            L.append(f"| {name} | {r['n_pairs']} | {v} | | | | |")
    L += ["", "검증값은 AI-Hub 6개 도메인·성남시에서 잰 값이다(protocol/VALIDATION.md). 이 기관에서의 판별력은 ⑤ 현지 검증(kocef judge)으로 직접 확인한다."]
    L += [""] + [f"- {n}" for n in rep["notes"]] + ["", "> 기준 응답은 정답이 아니다. 만족 기록이 있는 응답만 '양호'로 표시했다.",
                                                   "> 견본 벤치마크(AI-Hub)로 기관 챗봇을 평가하지 마십시오. 이 리포트의 평가셋은 기관 로그에서 만든 것이다."]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    return rep
