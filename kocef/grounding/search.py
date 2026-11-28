"""조문 검색 인덱스 — 조문 단위 BM25(문자 2-gram). 온프레미스 전용.

민원 텍스트로 관련 조문을 찾을 때는 반드시 이 로컬 인덱스만 쓴다(법제처 API에 민원 문장을 보내지 않는다).
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


def _prep(t: str) -> str:
    return re.sub(r"<MASK>|<ORG>|[^가-힣A-Za-z0-9 ]", " ", t or "")


class ArticleIndex:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def build(self, store):
        rows = list(store.all_articles())
        self.keys = [(r[0], r[2], r[3]) for r in rows]
        self.meta = [{"law_id": r[0], "law_name": r[1], "jo": r[2], "jo_branch": r[3], "title": r[4]} for r in rows]
        docs = [_prep(f"{r[1]} {r[4]} {r[5][:3000]}") for r in rows]
        self.vec = CountVectorizer(analyzer="char_wb", ngram_range=(2, 2), min_df=2, max_df=0.5, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsc().astype(np.float32)
        N = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean()
        tf = tf.tocsr()
        rows_idx = np.repeat(np.arange(N), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows_idx] / avg)
        tf.data = (tf.data * (self.k1 + 1) / denom).astype(np.float32)
        self.W = (tf @ sparse.diags(self.idf)).tocsr().T.tocsr()  # (V, N)
        return self

    def search(self, query: str, k=5, law_ids=None):
        q = self.vec.transform([_prep(query)])
        q.data[:] = 1.0
        scores = (q @ self.W).toarray().ravel()
        if law_ids is not None:
            mask = np.zeros_like(scores, dtype=bool)
            allowed = set(law_ids)
            for i, m in enumerate(self.meta):
                if m["law_id"] in allowed:
                    mask[i] = True
            scores = np.where(mask, scores, -1)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [{**self.meta[i], "score": float(scores[i])} for i in top if scores[i] > 0]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f, protocol=4)

    @classmethod
    def load(cls, path):
        o = cls()
        with open(path, "rb") as f:
            o.__dict__.update(pickle.load(f))
        return o
