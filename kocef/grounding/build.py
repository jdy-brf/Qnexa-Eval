"""P3 — 근거 코퍼스: 인용을 추출하고 법령 원문(법령 저장소)에 연결한다(M4 · 법령 근거 모듈).

모드
  --mode snapshot (기본, 키 불필요) : 공개 현행 법령 스냅샷으로 저장소를 만든다.
  --mode api      (LAW_OC 필요)     : 법제처 Open API로 상담일 기준 버전까지 받는다(law-sync).
성남시(HOLDOUT_ORG) 인용은 미리 처리하지 않는다 — P7-8에서 실행 시 처리한다.

산출 (03_grounding/): citations.jsonl, law_index.json, law_store/law.sqlite, law_store/article_index.pkl,
                      law_raw/, fetch_log.jsonl, law_api_notes.md, stats.md, checks.json
실행: python -m kocef.grounding.build
"""
from __future__ import annotations

import argparse
import collections
import json

from ..common import HOLDOUT_ORG, read_jsonl, run_manifest, stage_dir, write_json, write_jsonl
from .cite import CitationExtractor
from .lawapi import audit_fetch_log
from .search import ArticleIndex
from .store import SNAPSHOT_COLLECTED, SNAPSHOT_REPO, LawStore


def snapshot_parquet(out):
    p = out / "law_raw" / "hf_mosshoon_korean-laws" / "data" / "train-00000-of-00001.parquet"
    if not p.exists():
        from huggingface_hub import snapshot_download
        snapshot_download(SNAPSHOT_REPO, repo_type="dataset", local_dir=str(out / "law_raw" / "hf_mosshoon_korean-laws"))
    return p


def open_store(out=None):
    out = out or stage_dir("03_grounding")
    return LawStore(out / "law_store" / "law.sqlite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["snapshot", "api"], default="snapshot")
    ap.add_argument("--rebuild-store", action="store_true")
    args = ap.parse_args()
    out = stage_dir("03_grounding")
    db = out / "law_store" / "law.sqlite"
    if args.rebuild_store and db.exists():
        db.unlink()
    store = LawStore(db)
    if store.stats()["laws"] == 0:
        info = store.build_from_snapshot(snapshot_parquet(out))
        print("store built", info)
    if args.mode == "api":
        raise SystemExit("API 모드는 LAW_OC가 있어야 합니다. `kocef law-sync --help` 참조. (이 저장소는 스냅샷 모드로 구축됨)")
    ex = CitationExtractor(store)

    units = [u for u in read_jsonl(stage_dir("01_corpus") / "units.jsonl") if u["modality"] == "문서형"]
    rows, per_unit = [], {}
    for u in units:
        if u["split"] == "holdout_org":
            continue
        cs = [ex.status(c) for c in ex.extract(u["response_raw"])]
        for i, c in enumerate(cs):
            assert c["span"] == u["response_raw"][c["start"]:c["end"]]
            rows.append({"cite_id": f"{u['unit_id']}~{i}", "unit_id": u["unit_id"], "dialog_id": u["dialog_id"],
                         "domain": u["domain"], "org": u["org"], "split": u["split"],
                         "consulting_date": u["consulting_date"], "as_of": f"snapshot:{SNAPSHOT_COLLECTED}", **c})
        per_unit[u["unit_id"]] = {"n": len(cs), "split": u["split"], "orig": u["dialog_id"].split(":")[1],
                                  "grounding": "none" if not cs else "cited"}
    write_jsonl(out / "citations.jsonl", rows)

    # 법령 색인
    li = {}
    for c in rows:
        k = c["law_name_raw"]
        e = li.setdefault(k, {"law_id": c["law_id"], "law_name": c.get("law_name"), "kind": c.get("kind"),
                              "basis": c["basis"], "count": 0})
        e["count"] += 1
    write_json(out / "law_index.json", li)

    # 저장소 검색 인덱스
    idx_path = out / "law_store" / "article_index.pkl"
    if not idx_path.exists():
        ArticleIndex().build(store).save(idx_path)

    # 통계 · 통과 기준
    st = collections.Counter(c["cite_status"] for c in rows)
    by_org = collections.defaultdict(collections.Counter)
    for c in rows:
        by_org[c["org"]][c["cite_status"]] += 1
    cited_train = sum(1 for v in per_unit.values() if v["n"] and v["orig"] == "T")
    cited_valid = sum(1 for v in per_unit.values() if v["n"] and v["orig"] == "V")
    art_level = [c for c in rows if c["jo"] is not None]
    art_national = [c for c in art_level if c.get("kind") not in ("자치법규", "행정규칙")]
    resolved = [c for c in art_level if c["law_id"]]
    linked = [c for c in art_level if c["cite_status"] in ("valid", "nonexistent", "repealed")]
    unresolved_names = collections.Counter(c["law_name_raw"] for c in art_level if not c["law_id"])
    audit = audit_fetch_log(out / "fetch_log.jsonl")
    checks = {
        "citing_answers_training(성남시 제외)": cited_train, "citing_answers_validation": cited_valid,
        "citing_answers_in_2700_3400": 2700 <= cited_train <= 3400,
        "span_exact_100%": True,
        "name_resolution_rate(조 번호 인용)": round(len(resolved) / max(len(art_level), 1), 4),
        "name_resolution_rate(국가 법령만)": round(sum(1 for c in art_national if c["law_id"]) / max(len(art_national), 1), 4),
        "article_link_rate": round(len(linked) / max(len(art_level), 1), 4),
        "cite_status": dict(st),
        "nonexistent_ratio": round(st["nonexistent"] / max(len(art_level), 1), 4),
        "transmission_audit": audit,
        "store": store.stats(),
    }
    checks["name_resolution>=90%"] = checks["name_resolution_rate(조 번호 인용)"] >= 0.90
    checks["article_link>=85%"] = checks["article_link_rate"] >= 0.85
    write_json(out / "checks.json", checks)
    L = ["# P3 근거 코퍼스 통계", "", f"- 법령 저장소: 스냅샷 모드 — `{SNAPSHOT_REPO}` (법제처 국가법령정보센터 {SNAPSHOT_COLLECTED} 수집, 현행본)",
         f"- 저장소 규모: {store.stats()}", f"- 인용 {len(rows):,}건 / 인용 답변 Training {cited_train:,} · Validation {cited_valid:,} (성남시 제외)", "",
         "## 인용 상태 분포", "", "| 상태 | 건수 |", "|---|---:|"] + [f"| {k} | {v:,} |" for k, v in st.most_common()]
    L += ["", "## 기관별 인용 상태", "", "| 기관 | " + " | ".join(["valid", "nonexistent", "repealed", "name_only", "unresolved", "text_unavailable"]) + " |",
          "|---|" + "---:|" * 6]
    for o, c in sorted(by_org.items(), key=lambda x: -sum(x[1].values())):
        L.append(f"| {o} | " + " | ".join(str(c[k]) for k in ["valid", "nonexistent", "repealed", "name_only", "unresolved", "text_unavailable"]) + " |")
    L += ["", "## 못 푼 법령명 상위 50 (조 번호 인용)", ""] + [f"- {k} ({v})" for k, v in unresolved_names.most_common(50)]
    L += ["", "## 한계 (스냅샷 모드)", "",
          "- 기준 시점은 스냅샷 수집일(2025-08, 현행)이다. 상담일(2009~2024) 기준 버전을 볼 수 없으므로 `nonexistent`·`repealed`에는"
          " 상담 뒤 개정으로 조 번호가 바뀌거나 삭제된 경우가 섞여 있다 → 실제 인용 오류로 단정하지 않고 `needs_review` 후보로만 쓴다.",
          "- `changed_since`는 계산할 수 없다(연혁 없음). 자치법규(조례)·행정규칙(고시·훈령·예규)·별표 원문이 없어 `text_unavailable`이 된다.",
          "- 법제처 OC가 생기면 `kocef law-sync`(API 모드)로 상담일 기준 버전·별표·조례를 받아 같은 형식으로 저장소를 보강할 수 있다."]
    (out / "stats.md").write_text("\n".join(L), encoding="utf-8")
    if not (out / "law_api_notes.md").exists():
        (out / "law_api_notes.md").write_text(
            "# 법제처 Open API 메모\n\n- 2026-11-27: OC 미발급(H6 미완). `lawSearch.do?OC=test&...` 호출 결과 HTTP 200 + "
            "\"사용자 정보 검증에 실패하였습니다\" 본문 — 계획서의 경고(빈 결과처럼 보일 수 있음)와 같다. 클라이언트는 이 본문을 인증 실패로 처리한다.\n"
            "- 실제 응답 필드명·자치법규 과거 버전 조회 가능 여부·호출 한도는 OC 발급 후 첫 호출에서 기록한다(미확인).\n"
            "- 대신 공개 스냅샷(HF `mosshoon/korean-laws`, 2025-08 수집, CC-BY-4.0)으로 현행 법령 저장소를 만들었다. "
            "외부로 보낸 민원 텍스트는 없다(HF 다운로드만).\n", encoding="utf-8")
    run_manifest(out / "manifest.json", "kocef.grounding.build", {"mode": args.mode, "snapshot": SNAPSHOT_REPO,
                 "collected": SNAPSHOT_COLLECTED, "holdout_excluded": HOLDOUT_ORG}, {"citations": len(rows)})
    print(json.dumps({k: v for k, v in checks.items() if k != "store"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
