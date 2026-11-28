"""근거 묶음(P5.1a) — 판정 모델에 주는 근거 = ⑴ 응답이 인용한 조문 원문 + ⑵ 질의로 로컬 인덱스에서 찾은 상위 k개 조문.
학습과 실제 사용의 근거 구성을 같게 한다(정답 조문만 넣지 않고 같은 검색 절차·잡음을 그대로 쓴다).
인용 검사기(check)는 없는 조문·폐지 조문을 LLM을 거치지 않고 규칙으로 확정한다.
"""
from __future__ import annotations

from pathlib import Path

from ..common import stage_dir
from .cite import CitationExtractor
from .search import ArticleIndex
from .store import SNAPSHOT_COLLECTED, LawStore, jo_label

STATUS_KO = {"valid": "저장소에 있음", "nonexistent": "그 조 번호가 저장소에 없음", "repealed": "삭제된 조문",
             "name_only": "조 번호 없이 법령명만 인용", "unresolved": "법령명 해석 실패",
             "text_unavailable": "원문 미확보(조례·고시·별표 등)"}


class Grounder:
    def __init__(self, grounding_dir: Path | None = None, offline_no_store: bool = False, k: int = 3):
        self.k = k
        self.offline = offline_no_store
        if offline_no_store:
            self.store = self.ex = self.index = None
            return
        g = Path(grounding_dir) if grounding_dir else stage_dir("03_grounding")
        self.store = LawStore(g / "law_store" / "law.sqlite")
        self.ex = CitationExtractor(self.store)
        self.index = ArticleIndex.load(g / "law_store" / "article_index.pkl")
        self.as_of = f"스냅샷 {SNAPSHOT_COLLECTED} 현행"

    def check(self, response_raw: str):
        """인용 검사기 — 응답 속 인용을 뽑아 상태를 붙인다."""
        if self.offline:
            return []
        return [self.ex.status(c) for c in self.ex.extract(response_raw)]

    def bundle(self, response_raw: str, question: str, title: str = "", cites=None, k: int | None = None):
        """(evidence 목록, 인용 검사기 요약 문장 목록, cites)."""
        if self.offline:
            return [], ["오프라인 모드 — 법령 저장소 없음: 근거성은 판정불가"], []
        k = self.k if k is None else k
        cites = self.check(response_raw) if cites is None else cites
        ev, seen, hints = [], set(), []
        for c in cites:
            name = c.get("law_name") or c.get("law_name_raw")
            lab = c.get("jo_label") or (jo_label(c["jo"], c.get("jo_branch", 0)) if c.get("jo") else "")
            hints.append(f"{name} {lab}".strip() + f": {STATUS_KO.get(c['cite_status'], c['cite_status'])}")
            if c["cite_status"] == "valid":
                key = (c["law_id"], c["jo"], c.get("jo_branch", 0))
                if key in seen:
                    continue
                seen.add(key)
                art = self.store.get_article(*key)
                ev.append({"law_id": c["law_id"], "law_name": c.get("law_name"), "jo": c["jo"], "jo_branch": c.get("jo_branch", 0),
                           "jo_label": lab, "text": art["text"] if art else "", "cited": True, "as_of": self.as_of})
        if k:
            for h in self.index.search(f"{title} {question}", k=k + len(seen)):
                key = (h["law_id"], h["jo"], h["jo_branch"])
                if key in seen:
                    continue
                seen.add(key)
                art = self.store.get_article(*key)
                ev.append({"law_id": h["law_id"], "law_name": h["law_name"], "jo": h["jo"], "jo_branch": h["jo_branch"],
                           "jo_label": jo_label(h["jo"], h["jo_branch"]), "text": art["text"] if art else "",
                           "cited": False, "as_of": self.as_of, "score": round(h["score"], 2)})
                if sum(not e["cited"] for e in ev) >= k:
                    break
        return ev, hints, cites
