"""P9 (후속, 여력 시) — D3 공공 민원 응대 의사결정지원 에이전트의 **기준선**.

추가 라벨링 없이 데이터에 이미 있는 정답으로 만든다(공공 3개 도메인, 성남시 제외).
  ① 이관 필요 판별: 상담 내용 = '다수기관 복합 민원' → F1 (목표 ≥ 0.70)
  ② 상급자 연결 예측: 상담 결과 ∈ {해결 불가, 추가 상담 필요} → AUC (목표 ≥ 0.75)
  ③ 법령 검색 Recall@5(법령 단위): 질의 → 공무원이 인용한 법령. 처음 보는 법령 그룹 따로 보고 — 목표는 첫 측정 후 정한다
입력은 **질의(민원인 쪽 텍스트)만** 쓴다 — 답변을 보면 정답이 샌다. 법령은 로컬 저장소 검색으로만 제시한다(모델이 조문을 만들지 않는다).
실행: python -m kocef.agent.baseline → 07_validation/agent_baseline.json
"""
from __future__ import annotations

import collections
import json

import numpy as np

from ..common import read_jsonl, stage_dir, write_json


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_recall_curve
    from ..eval.metrics import auc
    dialogs = [d for d in read_jsonl(stage_dir("01_corpus") / "dialogs.jsonl") if d["sector"] == "공공" and d["split"] != "holdout_org"]

    def query(d):
        if d["modality"] == "문서형":
            return f"{d['doc']['title']} {d['doc']['q']}"
        return " ".join(t["text"] for t in d["turns"] if t["spk"] == "고객")
    tr = [d for d in dialogs if d["split"] == "train"]
    dv = [d for d in dialogs if d["split"] == "dev"]
    te = [d for d in dialogs if d["split"] == "test"]
    from scipy.sparse import csr_matrix, hstack
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=200000, sublinear_tf=True)
    # 계획서 P9: "다수기관 복합 민원과 기관 소속 정보로 학습" — 접수 기관(one-hot)을 질의 텍스트와 함께 넣는다
    orgs = sorted({d["org"] for d in tr})
    org_x = lambda ds: csr_matrix([[float(d["org"] == o) for o in orgs] for d in ds])
    Xtr = hstack([vec.fit_transform([query(d) for d in tr]), org_x(tr)]).tocsr()
    Xdv = hstack([vec.transform([query(d) for d in dv]), org_x(dv)]).tocsr()
    Xte = hstack([vec.transform([query(d) for d in te]), org_x(te)]).tocsr()
    R = {"note": "기준선(문자 n-gram + 접수 기관 one-hot, 로지스틱 회귀). 질의(민원인 쪽 텍스트)와 기관 소속만 입력 — 답변은 보지 않는다. "
                 "공공 3개 도메인, 성남시 제외. 대형 모델 에이전트가 아니다."}
    # ① 이관
    y = lambda ds: np.array([int(d["상담내용"].startswith("다수기관 복합 민원")) for d in ds])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, y(tr))
    pdv, pte = clf.predict_proba(Xdv)[:, 1], clf.predict_proba(Xte)[:, 1]
    p, r, t = precision_recall_curve(y(dv), pdv)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    thr = float(t[np.argmax(f[:-1])]) if len(t) else 0.5
    R["① 이관 필요 판별"] = {"n_test": int(len(te)), "positive_rate": round(float(y(te).mean()), 4),
                           "F1": round(float(f1_score(y(te), (pte >= thr).astype(int))), 4), "AUC": round(auc(y(te), pte), 4),
                           "threshold(dev)": round(thr, 4), "target": "F1 ≥ 0.70"}
    # ② 상급자 연결
    y2 = lambda ds: np.array([int(d["상담결과"] in ("해결 불가", "추가 상담 필요")) for d in ds])
    c2 = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, y2(tr))
    R["② 상급자 연결 예측"] = {"AUC": round(auc(y2(te), c2.predict_proba(Xte)[:, 1]), 4), "positive_rate": round(float(y2(te).mean()), 4),
                            "target": "AUC ≥ 0.75",
                            "by_domain": {dom: round(auc(y2([d for d in te if d["domain"] == dom]),
                                                         c2.predict_proba(Xte[[i for i, d in enumerate(te) if d["domain"] == dom]])[:, 1]), 4)
                                          for dom in sorted({d["domain"] for d in te})}}
    # ③ 법령 검색 Recall@5 (법령 단위) — 로컬 조문 인덱스(BM25)만
    from ..grounding.search import ArticleIndex
    idx = ArticleIndex.load(stage_dir("03_grounding") / "law_store" / "article_index.pkl")
    cites = collections.defaultdict(set)
    train_laws = set()
    for c in read_jsonl(stage_dir("03_grounding") / "citations.jsonl"):
        if c.get("law_id") and c["cite_status"] in ("valid", "name_only", "nonexistent", "repealed"):
            cites[c["dialog_id"]].add(c["law_id"])
            if c["split"] == "train":
                train_laws.add(c["law_id"])
    hits = collections.defaultdict(list)
    for d in te:
        gold = cites.get(d["dialog_id"])
        if d["modality"] != "문서형" or not gold:
            continue
        res = idx.search(query(d), k=50)
        laws = []
        for h in res:
            if h["law_id"] not in laws:
                laws.append(h["law_id"])
            if len(laws) >= 5:
                break
        hit = len(gold & set(laws)) / len(gold)
        grp = "처음 보는 법령 포함" if gold - train_laws else "학습에서 본 법령만"
        hits[grp].append(hit)
        hits["전체"].append(hit)
    R["③ 법령 검색 Recall@5(법령 단위)"] = {k: {"recall@5": round(float(np.mean(v)), 4), "n": len(v)} for k, v in hits.items()}
    write_json(stage_dir("07_validation") / "agent_baseline.json", R)
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
