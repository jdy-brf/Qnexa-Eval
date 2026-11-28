"""P1 — 통합 코퍼스: 6개 도메인을 같은 형식의 평가 단위로 만든다.

산출 (01_corpus/)
  dialogs.jsonl      대화 단위 — 정리한 턴(또는 질의·답변), 분류 라벨, 분할
  units.jsonl        평가 단위 — 대화형: 상담사 턴마다 / 문서형: (질의, 답변) 1쌍
                     맥락은 dialogs.jsonl의 턴을 가리킨다(context_turns = [0, turn_index)) — 용량 때문
  task_labels.jsonl  과업 라벨(요약·질의응답) 원본 — P2 입력
  stats.md, domain_guess.json, manifest.json

실행: python -m kocef.corpus.build
"""
from __future__ import annotations

import argparse
import collections
import random
import re

import numpy as np

from ..common import (DOMAINS, DOMAIN_SHORT, HOLDOUT_ORG, MODALITY, SECTOR, SEED, norm_text, read_jsonl,
                      run_manifest, stage_dir, write_json, write_jsonl, WORKDIR, MASK_RE)
from .aihub import load_domain, merge_turns, parse_dialog, parse_doc

MIN_ELIGIBLE_CHARS = 12

# 자기 기관 호칭 — 그 대화를 응대한 기관의 이름만 <ORG>로 가린다(다른 기관 안내는 정보이므로 보존).
SELF_ALIASES = {
    "엘지유플러스": ["LG\\s*U\\+", "LG\\s*유플러스", "엘지\\s*유플러스", "유플러스", "U\\+", "LG", "엘지"],
    "하나카드": ["하나\\s*카드"],
    "액티벤처": ["액티벤처"],
    "국립아시아문화전당": ["국립\\s*아시아\\s*문화\\s*전당", "아시아\\s*문화\\s*전당", "문화\\s*전당", "ACC"],
    "국토교통부": ["국토\\s*교통부", "국토부"], "고용노동부": ["고용\\s*노동부", "노동부"],
    "중소벤처기업부": ["중소\\s*벤처\\s*기업부", "중기부"],
    "서울시": ["서울\\s*특별시", "서울시"], "제주특별자치도": ["제주\\s*특별\\s*자치도", "제주도"],
    "울산광역시": ["울산\\s*광역시", "울산시"],
}


def self_alias_re(org: str, domain: str):
    pats = SELF_ALIASES.get(org) or SELF_ALIASES.get(domain) or []
    if not pats and org.endswith("시"):
        pats = [re.escape(org)]
    if not pats and org.endswith("도"):
        pats = [re.escape(org)]
    return re.compile("(?:" + "|".join(pats) + ")") if pats else None


def decue(text: str, rx) -> str:
    """P1 추가 정리(도메인 표면 단서): 자기 기관명 → <ORG>, 호칭 '손님' → '고객님'."""
    if rx is not None:
        text = rx.sub("<ORG>", text)
    return re.sub(r"손님", "고객님", text)


def visible_len(t: str) -> int:
    return len(re.sub(r"\s+", "", MASK_RE.sub("", t or "")))


def build_dialogs():
    dialogs, task_rows, excluded = [], [], collections.Counter()
    for dom, _, sector, modality in DOMAINS:
        recs = load_domain(dom)
        for (osplit, sid), r in sorted(recs.items()):
            short = DOMAIN_SHORT[dom]
            did = f"{short}:{osplit[0]}:{sid}"
            content = r.get("consulting_content") or ""
            cls = r["labels"]["분류"]
            base = {
                "dialog_id": did, "domain": dom, "org": (r.get("source") or dom).strip(), "sector": sector,
                "modality": modality, "source_id": sid, "orig_split": osplit,
                "consulting_date": str(r.get("consulting_date") or ""),
                "consulting_category": (r.get("consulting_category") or "").strip(),
                "consulting_turns": str(r.get("consulting_turns") or ""),
                "상담결과": cls.get("상담 결과", ""), "상담주제": cls.get("상담 주제", ""),
                "상담내용": cls.get("상담 내용", ""), "상담사유": cls.get("상담 사유", ""),
                "상담요건": cls.get("상담 요건", ""),
            }
            if str(r.get("consulting_turns", "")).strip() in ("0", "") or not content.strip():
                excluded["빈 레코드(turns=0 또는 내용 없음)"] += 1
                continue
            rx = self_alias_re(base["org"], dom)
            if modality == "대화형":
                utts = parse_dialog(content)
                turns = merge_turns(utts)
                if not any(t["spk"] == "상담사" for t in turns):
                    excluded["상담사 발화 없음"] += 1
                    continue
                base["turns"] = [{"spk": t["spk"], "text": decue(norm_text(t["text"]), rx), "raw": t["text"],
                                  "utt_idx": t["utt_idx"]} for t in turns]
            else:
                d = parse_doc(content)
                if d is None:
                    excluded["Q/A 형식 아님"] += 1
                    continue
                base["doc"] = {"title": decue(norm_text(d["title"]), rx), "q": decue(norm_text(d["q"]), rx),
                               "a": decue(norm_text(d["a"]), rx), "a_raw": d["a"], "q_raw": d["q"]}
            dialogs.append(base)
            task_rows.append({"dialog_id": did, "요약": r["labels"]["요약"], "질의응답": r["labels"]["질의응답"]})
    return dialogs, task_rows, excluded


def assign_splits(dialogs, pilot_keys, seed=SEED):
    """성남시(HOLDOUT_ORG)를 먼저 떼고, 나머지를 대화 단위로 도메인·양식·상담 결과 3중 층화 70/10/20."""
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for d in dialogs:
        if d["org"] == HOLDOUT_ORG:
            d["split"] = "holdout_org"
            continue
        strata[(d["domain"], d["modality"], d["상담결과"])].append(d)
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda x: x["dialog_id"])
        rng.shuffle(items)
        n = len(items)
        n_test, n_dev = int(round(n * 0.2)), int(round(n * 0.1))
        for i, d in enumerate(items):
            d["split"] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
        # 파일럿(H1) 대화는 test에 넣지 않는다 — 같은 층의 train 대화와 맞바꾼다.
        pil = [d for d in items if d["split"] == "test" and (d["domain"], d["orig_split"], d["source_id"]) in pilot_keys]
        pool = [d for d in items if d["split"] == "train" and (d["domain"], d["orig_split"], d["source_id"]) not in pilot_keys]
        for d in pil:
            if pool:
                s = pool.pop()
                s["split"] = "test"
            d["split"] = "train"


def build_units(dialogs):
    units = []
    for d in dialogs:
        common = {k: d[k] for k in ("dialog_id", "domain", "org", "sector", "modality", "source_id",
                                    "consulting_date", "consulting_category", "split", "상담결과", "상담주제",
                                    "상담내용", "상담사유", "상담요건")}
        if d["modality"] == "대화형":
            for ti, t in enumerate(d["turns"]):
                if t["spk"] != "상담사":
                    continue
                units.append({**common, "unit_id": f"{d['dialog_id']}#t{ti}", "turn_index": ti,
                              "context_turns": [0, ti], "after_turns": [ti + 1, min(ti + 3, len(d["turns"]))],
                              "response": t["text"], "response_raw": t["raw"],
                              "eligible": visible_len(t["text"]) >= MIN_ELIGIBLE_CHARS,
                              "has_charge_mask": "<CHARGE>" in t["raw"]})
        else:
            doc = d["doc"]
            units.append({**common, "unit_id": f"{d['dialog_id']}#a", "turn_index": 1,
                          "context_turns": None, "after_turns": None,
                          "question": doc["q"], "title": doc["title"],
                          "response": doc["a"], "response_raw": doc["a_raw"],
                          "eligible": visible_len(doc["a"]) >= MIN_ELIGIBLE_CHARS, "has_charge_mask": False})
    return units


# ---- 도메인 맞히기 시험 (표면 단서 점검) -------------------------------------------------
FUNCTION_ONLY = re.compile(r"[가-힣A-Za-z]+")


def surface_view(t: str) -> str:
    """내용어를 지우고 표면 형식만 남긴다: 어절 끝 1음절(어미·조사 흔적), 문장부호, 마스크, 길이 버킷."""
    toks = []
    for w in t.split():
        if w == "<MASK>":
            toks.append("M")
            continue
        core = FUNCTION_ONLY.findall(w)
        toks.append((core[-1][-1:] if core else "") + re.sub(r"[가-힣A-Za-z0-9]", "", w))
    return " ".join(toks) + f" LEN{min(len(t) // 50, 20)}"


def domain_guess(units, seed=SEED, per_domain=3000):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    rng = random.Random(seed)
    by_dom = collections.defaultdict(list)
    for u in units:
        if u["eligible"] and u["split"] in ("train", "dev", "test"):
            by_dom[u["domain"]].append(u)
    rows = []
    for dom, us in by_dom.items():
        rng.shuffle(us)
        rows += us[:per_domain]
    # 대화 단위로 나눠 같은 대화가 학습·시험에 동시에 들어가지 않게 한다.
    dlg = sorted({u["dialog_id"] for u in rows})
    rng.shuffle(dlg)
    test_d = set(dlg[: len(dlg) // 4])
    tr = [u for u in rows if u["dialog_id"] not in test_d]
    te = [u for u in rows if u["dialog_id"] in test_d]
    out = {}
    for name, f in [("raw(정리 전)", lambda u: u["response_raw"]), ("clean(정리 후, 내용 포함)", lambda u: u["response"]),
                    ("surface(정리 후, 내용어 제거)", lambda u: surface_view(u["response"]))]:
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=200000, sublinear_tf=True)
        Xtr = v.fit_transform([f(u) for u in tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, [u["domain"] for u in tr])
        pred = clf.predict(v.transform([f(u) for u in te]))
        out[name] = round(float(accuracy_score([u["domain"] for u in te], pred)), 4)
    out["n_train"], out["n_test"], out["chance"] = len(tr), len(te), round(1 / len(by_dom), 4)
    return out


def write_stats(path, dialogs, units, excluded, guess):
    L = ["# P1 통합 코퍼스 통계", "", "생성: `python -m kocef.corpus.build` (시드 %d)" % SEED, ""]
    L += ["## 빈 레코드 필터 기준", "",
          "- 원천 `consulting_turns`가 0이거나 비어 있으면, 또는 `consulting_content`가 비어 있으면 뺀다.",
          "- 대화형인데 상담사 발화가 없거나, 문서형인데 `Q :`/`A :` 형식이 아니면 뺀다.", ""]
    L += ["| 제외 사유 | 건수 |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in excluded.items()] + \
         ([f"| (제외 없음) | 0 |"] if not excluded else []) + [""]
    L += ["## 도메인별 대화·평가 단위·만족률 (한 기준: 라벨 파일 전수, 빈 레코드 제외)", "",
          "| 도메인 | 양식 | 대화 | 평가 단위 | eligible | 만족 | 미흡 | 추가 상담 필요 | 해결 불가 | 만족률 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tot = collections.Counter()
    for dom, *_ in DOMAINS:
        ds = [d for d in dialogs if d["domain"] == dom]
        us = [u for u in units if u["domain"] == dom]
        c = collections.Counter(d["상담결과"] for d in ds)
        n = len(ds)
        L.append(f"| {dom} | {MODALITY[dom]} | {n:,} | {len(us):,} | {sum(u['eligible'] for u in us):,} | "
                 f"{c['만족']:,} | {c['미흡']:,} | {c['추가 상담 필요']:,} | {c['해결 불가']:,} | {c['만족'] / max(n, 1):.1%} |")
        tot.update({"대화": n, "단위": len(us), "elig": sum(u["eligible"] for u in us), **c})
    L.append(f"| **합계** | | {tot['대화']:,} | {tot['단위']:,} | {tot['elig']:,} | {tot['만족']:,} | {tot['미흡']:,} | "
             f"{tot['추가 상담 필요']:,} | {tot['해결 불가']:,} | {tot['만족'] / max(tot['대화'], 1):.1%} |")
    L += ["", "## 지방행정기관 — 기관별 상담 결과", "", "| 기관 | 대화 | 만족 | 미흡 | 추가 | 불가 | 만족률 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    orgs = collections.defaultdict(collections.Counter)
    for d in dialogs:
        if d["domain"] == "지방행정기관":
            orgs[d["org"]][d["상담결과"]] += 1
    for o, c in sorted(orgs.items(), key=lambda x: -sum(x[1].values())):
        n = sum(c.values())
        L.append(f"| {o} | {n} | {c['만족']} | {c['미흡']} | {c['추가 상담 필요']} | {c['해결 불가']} | {c['만족'] / n:.1%} |")
    L += ["", "## 분할 (대화 단위, 성남시 봉인 후 도메인·양식·상담 결과 3중 층화 70/10/20)", "",
          "| 분할 | 대화 | 평가 단위 | eligible |", "|---|---:|---:|---:|"]
    for sp in ["train", "dev", "test", "holdout_org"]:
        L.append(f"| {sp} | {sum(d['split'] == sp for d in dialogs):,} | {sum(u['split'] == sp for u in units):,} | "
                 f"{sum(u['split'] == sp and u['eligible'] for u in units):,} |")
    L += ["", "## 도메인 맞히기 시험 (응답만으로 6개 도메인 분류, 대화 단위 분리, 도메인당 최대 3,000 단위)", "",
          "| 입력 | 정확도 |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in guess.items()] + [""]
    L += ["- `surface`는 내용어를 지우고 어미 흔적·문장부호·마스크·길이만 남긴 입력이다. 표면 단서(화자 표기·마스킹 방식·제어문자)가"
          " 정리됐는지는 이 값으로 본다.",
          "- `clean`은 정리 후 응답 전체(내용어 포함)로, 카드·통신·여행·행정처럼 **주제 자체가 도메인을 드러내므로** 45% 이하가 될 수 없다."
          " 계획서의 ≤45% 기준은 표면 단서 점검(`surface`)에 적용하고, `clean` 값은 그대로 보고한다(DECISIONS.md D-03).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-guess", action="store_true")
    args = ap.parse_args()
    out = stage_dir("01_corpus")
    dialogs, task_rows, excluded = build_dialogs()
    pilot_path = WORKDIR / "07_validation" / "pilot_h1" / "pilot_samples.jsonl"
    pilot_keys = set()
    if pilot_path.exists():
        for r in read_jsonl(pilot_path):
            pilot_keys.add((r["domain"], r["split"], str(r["source_id"])))
    assign_splits(dialogs, pilot_keys)
    units = build_units(dialogs)
    guess = {} if args.skip_guess else domain_guess(units)
    write_jsonl(out / "dialogs.jsonl", dialogs)
    write_jsonl(out / "units.jsonl", units)
    write_jsonl(out / "task_labels.jsonl", task_rows)
    write_json(out / "domain_guess.json", guess)
    write_stats(out / "stats.md", dialogs, units, excluded, guess)

    # 통과 기준 점검
    sp_ids = collections.defaultdict(set)
    for d in dialogs:
        sp_ids[d["split"]].add((d["domain"], d["source_id"]))
    overlap = sum(len(sp_ids[a] & sp_ids[b]) for a in sp_ids for b in sp_ids if a < b)
    hold = [d for d in dialogs if d["split"] == "holdout_org"]
    checks = {
        "units>=80000": len(units) >= 80000, "n_units": len(units),
        "eligible>=60000": sum(u["eligible"] for u in units) >= 60000, "n_eligible": sum(u["eligible"] for u in units),
        "domain_guess_surface<=0.45": (guess.get("surface(정리 후, 내용어 제거)", 0) <= 0.45) if guess else None,
        "split_source_id_overlap": overlap,
        "holdout_org_dialogs": len(hold), "holdout_org_is_844": len(hold) == 844,
        "holdout_in_other_splits": sum(d["org"] == HOLDOUT_ORG and d["split"] != "holdout_org" for d in dialogs),
        "pilot_in_test": sum((d["domain"], d["orig_split"], d["source_id"]) in pilot_keys and d["split"] == "test" for d in dialogs),
    }
    write_json(out / "checks.json", checks)
    run_manifest(out / "manifest.json", "kocef.corpus.build", {"min_eligible_chars": MIN_ELIGIBLE_CHARS,
                 "holdout_org": HOLDOUT_ORG, "split": "70/10/20 by dialog, strata=(domain, modality, 상담결과)"},
                 {"dialogs": len(dialogs), "units": len(units)})
    print(checks)


if __name__ == "__main__":
    main()
