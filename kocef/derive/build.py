"""P2 — 파생 라벨·앵커: 기존 과업 라벨을 채점 기준으로 바꾼다(M2·M3). 신규 라벨링 없음.

산출 (02_derived/)
  probes.jsonl   정확도 확인용 정답 — 대화마다 질의응답 쌍(예/아니요형·의문사형 분리)
  specs.jsonl    정보 명세(핵심 정보 추출 요약·주제 중점 요약·기본 요약) + 의도 정답(상담 주제·요건·카테고리·내용)
  anchors.jsonl  앵커 — 상담 결과 4값과 이진(만족 vs 나머지), 도메인·기관
  holdout_org/   성남시 봉인 — 위 세 파일의 성남시 몫. P7-8 전까지 열지 않는다.
실행: python -m kocef.derive.build
"""
from __future__ import annotations

import collections

from ..common import HOLDOUT_ORG, norm_text, read_jsonl, run_manifest, stage_dir, write_json, write_jsonl


def main():
    corpus = stage_dir("01_corpus")
    out = stage_dir("02_derived")
    hold = stage_dir("02_derived/holdout_org")
    dialogs = {d["dialog_id"]: d for d in read_jsonl(corpus / "dialogs.jsonl")}
    probes, specs, anchors = [], [], []
    hp, hs, ha = [], [], []
    linked = collections.Counter()
    for row in read_jsonl(corpus / "task_labels.jsonl"):
        d = dialogs.get(row["dialog_id"])
        if d is None:
            continue
        meta = {"dialog_id": d["dialog_id"], "domain": d["domain"], "org": d["org"], "modality": d["modality"],
                "split": d["split"]}
        qa = [{"qtype": x["task_category"], "question": norm_text(x["instruction"]), "answer": norm_text(x["output"])}
              for x in row["질의응답"] if x["output"]]
        p = {**meta, "qa": qa, "n_yesno": sum(q["qtype"] == "예/아니요형" for q in qa),
             "n_wh": sum(q["qtype"] == "의문사형" for q in qa)}
        summ = collections.defaultdict(list)
        for x in row["요약"]:
            summ[x["task_category"]].append(norm_text(x["output"]))
        s = {**meta, "info_spec": {k: v for k, v in summ.items()},
             "intent": {"상담주제": d["상담주제"], "상담요건": d["상담요건"], "상담내용": d["상담내용"],
                        "상담사유": d["상담사유"], "consulting_category": d["consulting_category"]}}
        a = {**meta, "consulting_date": d["consulting_date"], "outcome": d["상담결과"],
             "satisfied": int(d["상담결과"] == "만족")}
        if d["split"] == "holdout_org":
            hp.append(p); hs.append(s); ha.append(a)
        else:
            probes.append(p); specs.append(s); anchors.append(a)
            linked[d["domain"]] += int(bool(qa))
            linked["_all"] += int(bool(qa))
    write_jsonl(out / "probes.jsonl", probes)
    write_jsonl(out / "specs.jsonl", specs)
    write_jsonl(out / "anchors.jsonl", anchors)
    write_jsonl(hold / "probes.jsonl", hp)
    write_jsonl(hold / "specs.jsonl", hs)
    write_jsonl(hold / "anchors.jsonl", ha)
    (hold / "SEALED.md").write_text(f"# 봉인 — {HOLDOUT_ORG}\n\nP7-8(가상 신규 기관 시뮬레이션) 전까지 열지 않는다. "
                                    "학습·조정·진단기 개발·H4 표본 어디에도 쓰지 않는다.\n", encoding="utf-8")
    n_non_hold = sum(1 for d in dialogs.values() if d["split"] != "holdout_org")
    checks = {"anchor_coverage": len(anchors) / n_non_hold, "anchor_coverage_100%": len(anchors) == n_non_hold,
              "qa_linked_ratio": linked["_all"] / max(len(anchors), 1),
              "qa_linked>=70%": linked["_all"] / max(len(anchors), 1) >= 0.70,
              "qa_linked_by_domain": {k: v for k, v in linked.items() if k != "_all"},
              "n_qa_pairs": sum(len(p["qa"]) for p in probes), "holdout_sealed": len(ha)}
    write_json(out / "checks.json", checks)
    run_manifest(out / "manifest.json", "kocef.derive.build", {"holdout_org": HOLDOUT_ORG},
                 {"probes": len(probes), "specs": len(specs), "anchors": len(anchors), "holdout": len(ha)})
    print(checks)


if __name__ == "__main__":
    main()
