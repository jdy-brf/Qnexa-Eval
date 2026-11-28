"""P6 — 커버리지 진단기: 라벨 없이 "이 판정 모델을 이 기관에서 믿어도 되는가"를 차원별로 판정한다.

신호 (모두 라벨 불필요)
  1 양식      : 대화형/문서형 자동 판별(턴 수, Q:/A: 패턴, 발화 길이) — 가장 강한 단일 신호
  2 분포 거리 : 임베딩 중심 거리(효과 크기), 모르는 어절 비율, 응답 길이 분포 KS 통계량
  3 판정 안정성: 같은 입력을 온도를 바꿔 다시 판정했을 때의 흔들림(4차원 집계의 평균 절대 차이)
  4 근거 가용성: 조문 인용률, 인용의 저장소 확보율, 질의로 검색한 법령 중 학습에 나온 법령 비율
출력: 차원별 {사용 가능 | 주의 | 사용 불가} + 이유 + 권고 조치. 임계값은 정책 파일(policy.json)에 있다(H5).
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import numpy as np

DEFAULT_POLICY = {
    "version": "1.0-auto",
    "note": "H5 자동 대리(D-07): 표 3을 정답지로 삼되 신호별 임계값은 원리(분포 내 참조 대비 효과 크기)로 정했다. 운영 전 사람이 확인할 것.",
    "modality_mismatch": "사용 불가",
    "distance_effect": {"caution": 1.0, "unusable": 2.0},
    "instability_ratio": {"caution": 1.3, "unusable": 1.8},
    "oov_ratio_diff": {"caution": 0.10, "unusable": 0.20},
    "citation_rate_min_doc": 0.03,
    "law_coverage": {"caution": 0.60},
    "store_availability": {"caution": 0.80},
}


# ---- 1. 양식 판별 ------------------------------------------------------------------------------
def detect_modality(records):
    """records: [{turns:[...]} | {question, answer}] 또는 원문 문자열. (양식, 확신도, 근거)"""
    votes = collections.Counter()
    for r in records:
        if isinstance(r, str):
            n_spk = len(re.findall(r"(?m)^\s*(고객|손님|상담사|상담원)\s*[:：]", r))
            qa = bool(re.search(r"(?m)^\s*Q\s*[:：]", r) and re.search(r"(?m)^\s*A\s*[:：]", r))
            votes["문서형" if qa and n_spk < 2 else ("대화형" if n_spk >= 3 else "문서형")] += 1
        elif r.get("turns"):
            n = len(r["turns"])
            votes["대화형" if n >= 3 else "문서형"] += 1
        else:
            votes["문서형"] += 1
    mod, c = votes.most_common(1)[0]
    return mod, c / max(sum(votes.values()), 1), dict(votes)


# ---- 2. 분포 거리 ------------------------------------------------------------------------------
WORD = re.compile(r"[가-힣]{2,}")


def oov_ratio(texts, vocab):
    toks = [w for t in texts for w in WORD.findall(t)]
    return sum(w not in vocab for w in toks) / max(len(toks), 1)


def ks_length(a, b):
    from scipy.stats import ks_2samp
    return float(ks_2samp([len(x) for x in a], [len(x) for x in b]).statistic)


class Embedder:
    """온프레미스 임베딩(bge-m3). 없으면 문자 n-gram TF-IDF + SVD로 대체."""

    def __init__(self, name="BAAI/bge-m3", device=None):
        import os
        self.name = name
        if os.environ.get("KOCEF_EMBEDDER", "").lower() == "tfidf":  # CPU 예제·테스트용 경량 대체
            self.m, self.kind = None, "tfidf-svd"
            return
        try:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(name, device=device)
            self.kind = "bge-m3"
        except Exception:
            self.m = None
            self.kind = "tfidf-svd"

    def fit_fallback(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_features=100000, sublinear_tf=True).fit(texts)
        X = self.v.transform(texts)
        self.svd = TruncatedSVD(max(2, min(256, X.shape[1] - 1, X.shape[0] - 1)), random_state=0).fit(X)

    def encode(self, texts, bs=64):
        if self.m is not None:
            return np.asarray(self.m.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False,
                                            convert_to_numpy=True))
        X = self.svd.transform(self.v.transform(texts))
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def distance_effect(train_emb, ref_emb, target_emb):
    """학습 중심과의 코사인 거리: (대상 평균 − 분포 내 참조 평균) / 참조 표준편차 (효과 크기)."""
    c = train_emb.mean(axis=0)
    c = c / (np.linalg.norm(c) + 1e-9)
    d_ref = 1 - ref_emb @ c
    d_tgt = 1 - target_emb @ c
    return float((d_tgt.mean() - d_ref.mean()) / (d_ref.std() + 1e-9)), float(d_tgt.mean()), float(d_ref.mean())


# ---- 3. 판정 안정성 ----------------------------------------------------------------------------
def instability(agg_a, agg_b):
    a, b = np.asarray(agg_a, float), np.asarray(agg_b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.mean(np.abs(a[m] - b[m]))) if m.any() else float("nan")


# ---- 종합 판정 ---------------------------------------------------------------------------------
LEVEL = {"사용 가능": 0, "주의": 1, "사용 불가": 2}
INV = {v: k for k, v in LEVEL.items()}


def verdict(signals: dict, policy: dict = None, adapter_modality: str | None = None):
    """signals: {modality, distance_effect, oov_diff, instability_ratio, citation_rate, store_availability, law_coverage,
                 has_store}  → {차원: {verdict, reasons}}, overall, recommendations"""
    P = policy or DEFAULT_POLICY
    reasons = collections.defaultdict(list)
    base = 0
    if adapter_modality and signals.get("modality") != adapter_modality:
        base = 2
        reasons["*"].append(f"양식 불일치: 입력은 {signals.get('modality')}, 어댑터는 {adapter_modality}")
    de = signals.get("distance_effect")
    if de is not None and de == de:
        if de >= P["distance_effect"]["unusable"]:
            base = max(base, 2); reasons["*"].append(f"분포 거리 큼(효과 크기 {de:.2f} ≥ {P['distance_effect']['unusable']})")
        elif de >= P["distance_effect"]["caution"]:
            base = max(base, 1); reasons["*"].append(f"분포 거리 중간(효과 크기 {de:.2f})")
    od = signals.get("oov_diff")
    if od is not None and od == od:
        if od >= P["oov_ratio_diff"]["unusable"]:
            base = max(base, 2); reasons["*"].append(f"모르는 어절 비율 차이 {od:.2f}")
        elif od >= P["oov_ratio_diff"]["caution"]:
            base = max(base, 1); reasons["*"].append(f"모르는 어절 비율 차이 {od:.2f}")
    ir = signals.get("instability_ratio")
    if ir is not None and ir == ir:
        if ir >= P["instability_ratio"]["unusable"]:
            base = max(base, 2); reasons["*"].append(f"판정 흔들림이 분포 내 대비 {ir:.2f}배")
        elif ir >= P["instability_ratio"]["caution"]:
            base = max(base, 1); reasons["*"].append(f"판정 흔들림이 분포 내 대비 {ir:.2f}배")
    out = {}
    for d in ("정확도", "관련성", "일관성", "근거성"):
        lv = base
        rs = list(reasons["*"])
        if d == "일관성" and signals.get("modality") == "문서형":
            out[d] = {"verdict": "해당 없음", "reasons": ["문서형(2턴)"]}
            continue
        if d == "근거성" and signals.get("modality") == "문서형":
            if not signals.get("has_store", True):
                lv = 2; rs.append("법령 저장소 없음(오프라인) → 근거 원문을 얻을 수 없음")
            cr = signals.get("citation_rate")
            if cr is not None and cr < P["citation_rate_min_doc"]:
                lv = 2; rs.append(f"근거 인용률 {cr:.1%} < {P['citation_rate_min_doc']:.0%}")
            sa = signals.get("store_availability")
            if sa is not None and sa < P["store_availability"]["caution"]:
                lv = max(lv, 1); rs.append(f"인용 원문 확보율 {sa:.0%} — 조례·내부 지침 등은 기관 제공 필요")
            lc = signals.get("law_coverage")
            if lc is not None and lc < P["law_coverage"]["caution"]:
                lv = max(lv, 1); rs.append(f"검색된 법령 중 학습에 나온 법령 {lc:.0%} — 처음 보는 법령 비중 높음")
        out[d] = {"verdict": INV[lv], "reasons": rs or ["신호 모두 분포 내"]}
    main = [out[d]["verdict"] for d in ("정확도", "관련성") if out[d]["verdict"] in LEVEL]
    overall = INV[max(LEVEL[v] for v in main)] if main else "사용 불가"
    rec = []
    if overall != "사용 가능" or any(v.get("verdict") == "주의" for v in out.values()):
        rec.append("현지 검증쌍(judge_check) + 앵커 100건으로 확인·보정한 뒤 사용")
    if overall == "사용 불가":
        rec.append("이 판정 모델을 그대로 쓰지 말 것 — 같은 양식의 데이터로 재학습하거나 사람 평가 병행")
    return {"dimensions": out, "overall": overall, "recommendations": rec or ["그대로 사용 가능 — 그래도 앵커 소량으로 보정 권장"]}


def load_policy(path=None):
    if path and Path(path).exists():
        return json.load(open(path, encoding="utf-8"))
    return DEFAULT_POLICY
