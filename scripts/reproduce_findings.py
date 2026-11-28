#!/usr/bin/env python3
"""사전 전이 실험(계획서 03절 · 표 3) 재현 — `_prior/xdom2.py`와 같은 방식을 공개 코드로 옮겼다.

응대 텍스트(답변 쪽)만으로 상담 결과(만족/비만족)를 맞히는 문자 n-gram 분류기를, 도메인 표면 단서를 지운 뒤 도메인을 건너 시험한다.
- 실험 5: 붕괴선은 '섹터(민간/공공)'인가 '양식(대화형/문서형)'인가
- 실험 6: LODO — 처음 보는 도메인에서의 AUC
- 실험 7: 라벨 없이 '이 도메인에서 못 쓴다'를 감지할 수 있는가(확신도·애매 구간)
입력: AI-Hub 원본(KOCEF_AIHUB_ROOT). 출력: 표준 출력(마크다운 표). 시드 0 고정(원 실험과 동일).
사용: python scripts/reproduce_findings.py > docs/findings_output.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kocef.corpus.aihub import iter_zip_records  # noqa: E402

DOMS = [("액티벤처", "민간", "대화형"), ("엘지유플러스", "민간", "대화형"), ("하나카드", "민간", "대화형"),
        ("문화전당", "공공", "대화형"), ("중앙행정", "공공", "문서형"), ("지방행정", "공공", "문서형")]
FILE = {"액티벤처": "액티벤처", "엘지유플러스": "엘지유플러스", "하나카드": "하나카드", "문화전당": "국립아시아문화전당",
        "중앙행정": "중앙행정기관", "지방행정": "지방행정기관"}


def norm(t):
    t = t.replace("_x000D_", " ")
    t = re.sub(r"<[A-Z_]+>", "<MASK>", t)
    t = re.sub(r"▲+", "<MASK>", t)
    t = re.sub(r"^(손님|고객)\s*:", "고객:", t, flags=re.M)
    t = re.sub(r"^(상담원|상담사)\s*:", "상담사:", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()


def answer_only(c):
    if re.search(r"^A\s*:", c, re.M):
        p = re.split(r"^A\s*:", c, maxsplit=1, flags=re.M)
        return p[1] if len(p) > 1 else ""
    return " ".join(l.split(":", 1)[1] for l in c.split("\n") if re.match(r"^(상담사|상담원)\s*:", l) and ":" in l)


def load():
    data = {}
    for name, sector, mod in DOMS:
        seen = {}
        for r in iter_zip_records(f"TL_{FILE[name]}_분류.zip"):
            sid = r["source_id"]
            if sid in seen:
                continue
            res = None
            for ins in r.get("instructions", []):
                for dd in ins.get("data", []):
                    if dd.get("task_category") == "상담 결과":
                        res = dd["output"]
            if res is None:
                continue
            a = answer_only(r["consulting_content"])
            if len(a.strip()) < 30:
                continue
            seen[sid] = (norm(a), 1 if res == "만족" else 0)
        data[name] = ([v[0] for v in seen.values()], np.array([v[1] for v in seen.values()]), sector, mod)
    return data


def main():
    data = load()
    names = [d[0] for d in DOMS]
    MOD = {d[0]: d[2] for d in DOMS}
    SEC = {d[0]: d[1] for d in DOMS}
    splits = {k: train_test_split(X, y, test_size=0.25, random_state=0, stratify=y) for k, (X, y, s, m) in data.items()}

    def fit(Xtr, ytr):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=150000, sublinear_tf=True)
        return v, LogisticRegression(max_iter=3000, class_weight="balanced").fit(v.fit_transform(Xtr), ytr)

    def pool(keys, part):
        X, y = [], []
        for k in keys:
            Xtr, Xte, ytr, yte = splits[k]
            X += Xtr if part == "tr" else Xte
            y += list(ytr if part == "tr" else yte)
        return X, np.array(y)
    conv = [k for k in names if MOD[k] == "대화형"]
    doc = [k for k in names if MOD[k] == "문서형"]
    priv = [k for k in names if SEC[k] == "민간"]
    pub = [k for k in names if SEC[k] == "공공"]
    print("## 실험 5 — 붕괴선은 섹터인가 양식인가\n\n| 분할 | 학습 → 같은 쪽 AUC | → 반대쪽 AUC | 낙폭 |\n|---|---:|---:|---:|")
    for lab, A, B, an, bn in [("양식", conv, doc, "대화형", "문서형"), ("섹터", priv, pub, "민간", "공공")]:
        for a, b, x, z in [(A, B, an, bn), (B, A, bn, an)]:
            v, c = fit(*pool(a, "tr"))
            Xi, yi = pool(a, "te")
            Xo, yo = pool(b, "te")
            ai = roc_auc_score(yi, c.predict_proba(v.transform(Xi))[:, 1])
            ao = roc_auc_score(yo, c.predict_proba(v.transform(Xo))[:, 1])
            print(f"| {lab}: {x} 학습 → {z} | {ai:.3f} | {ao:.3f} | {ao - ai:+.3f} |")
    print("\n## 실험 6·7 — LODO(처음 보는 도메인) · 라벨 없는 감지 신호\n\n| 시험 도메인 | 양식 | LODO AUC | 전용 AUC | 평균 확신도 | 애매 구간(0.4~0.6) | 판정 |\n|---|---|---:|---:|---:|---:|---|")
    rows = []
    for k in names:
        v, c = fit(*pool([o for o in names if o != k], "tr"))
        Xte, yte = splits[k][1], splits[k][3]
        p = c.predict_proba(v.transform(Xte))[:, 1]
        lodo = roc_auc_score(yte, p)
        vo, co = fit(splits[k][0], splits[k][2])
        own = roc_auc_score(yte, co.predict_proba(vo.transform(Xte))[:, 1])
        conf, amb = np.abs(p - 0.5).mean() * 2, ((p > 0.40) & (p < 0.60)).mean()
        vd = "사용 가능" if lodo >= 0.75 else ("주의" if lodo >= 0.65 else "사용 불가")
        rows.append((lodo, conf, amb))
        print(f"| {k} | {MOD[k]} | {lodo:.3f} | {own:.3f} | {conf:.3f} | {amb * 100:.1f}% | {vd} |")
    a, b, cc = (np.array(x) for x in zip(*rows))
    pear = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    print(f"\n- AUC ↔ 평균 확신도 상관 {pear(a, b):+.3f} · AUC ↔ 애매 구간 비율 상관 {pear(a, cc):+.3f}")


if __name__ == "__main__":
    main()
