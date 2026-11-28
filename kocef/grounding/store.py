"""법령 저장소(law_store) — 조문 단위 로컬 SQLite.

두 가지 방법으로 채운다.
1) 스냅샷 모드(기본, 키 불필요): 공개 현행 법령 스냅샷(HF `mosshoon/korean-laws`, 법제처 국가법령정보센터
   2025-08 수집, CC-BY-4.0)을 조문 단위로 나눠 넣는다. 현행본만 있고 연혁(과거 버전)·별표·자치법규·행정규칙은 없다.
2) API 모드(`law-sync`, 법제처 OC 필요): `lawapi.py`로 상담일 기준 버전·현행본·별표를 받아 넣는다.

조문은 이 저장소에서 조회만 한다. 모델이 조문을 만들어 내지 않는다.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS laws (
  law_id TEXT PRIMARY KEY, name TEXT, name_norm TEXT, kind TEXT, ministry TEXT,
  promul_date TEXT, eff_date TEXT, source TEXT, collected TEXT);
CREATE TABLE IF NOT EXISTS aliases (alias_norm TEXT, law_id TEXT, basis TEXT, PRIMARY KEY(alias_norm, law_id));
CREATE TABLE IF NOT EXISTS articles (
  law_id TEXT, jo INTEGER, jo_branch INTEGER, title TEXT, text TEXT, deleted INTEGER,
  version TEXT, PRIMARY KEY(law_id, jo, jo_branch, version));
CREATE INDEX IF NOT EXISTS ix_laws_norm ON laws(name_norm);
"""

SNAPSHOT_REPO = "mosshoon/korean-laws"
SNAPSHOT_COLLECTED = "2025-08"
CURRENT = "current"

ART_HEAD = re.compile(r"(?m)^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*(?:\(([^)\n]*)\))?")
ADDENDA = re.compile(r"(?m)^[ \t]*부칙[^\n]{0,80}$")


def norm_name(s: str) -> str:
    return re.sub(r"[\s·ㆍ\-‧・]", "", s or "")


def split_articles(body: str):
    """법령 본문을 조문 단위로 나눈다. 첫 '부칙' 줄 이후(부칙)는 버린다."""
    m = ADDENDA.search(body)
    main = body[: m.start()] if m else body
    heads = list(ART_HEAD.finditer(main))
    out = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(main)
        text = main[h.start():end].strip()
        # 스냅샷 원문에 섞인 파이썬 리스트 표기 잔재([['…', '…']])를 줄바꿈으로 편다.
        text = re.sub(r"\[\[\s*['\"]\s*", "", text)
        text = re.sub(r"\s*['\"]\s*\]\]", "", text)
        text = re.sub(r"['\"]\s*,\s*['\"]", "\n", text)
        text = re.sub(r"\n\s*\n", "\n", text)
        first = text.split("\n", 1)[0]
        deleted = bool(re.match(r"^제\s*\d+\s*조(?:\s*의\s*\d+)?\s*삭제", first)) and len(text) < 60
        out.append({"jo": int(h.group(1)), "jo_branch": int(h.group(2) or 0), "title": (h.group(3) or "").strip(),
                    "text": text, "deleted": int(deleted)})
    return out


# 자주 쓰는 약칭 — 법제처 법령약칭명 기준(스냅샷에 약칭 필드가 없어 보충한다).
ALIASES = {
    "국토계획법": "국토의 계획 및 이용에 관한 법률", "산안법": "산업안전보건법", "건진법": "건설기술 진흥법",
    "집합건물법": "집합건물의 소유 및 관리에 관한 법률", "퇴직급여법": "근로자퇴직급여 보장법",
    "근로자퇴직급여법": "근로자퇴직급여 보장법", "근퇴법": "근로자퇴직급여 보장법",
    "남녀고용평등법": "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률", "기간제법": "기간제 및 단시간근로자 보호 등에 관한 법률",
    "파견법": "파견근로자 보호 등에 관한 법률", "도시정비법": "도시 및 주거환경정비법", "화물자동차법": "화물자동차 운수사업법",
    "여객자동차법": "여객자동차 운수사업법", "개발제한구역법": "개발제한구역의 지정 및 관리에 관한 특별조치법",
    "토지보상법": "공익사업을 위한 토지 등의 취득 및 보상에 관한 법률", "부동산거래신고법": "부동산 거래신고 등에 관한 법률",
    "소방시설법": "소방시설 설치 및 관리에 관한 법률", "장애인등편의법": "장애인ㆍ노인ㆍ임산부 등의 편의증진 보장에 관한 법률",
    "중대재해처벌법": "중대재해 처벌 등에 관한 법률", "중대재해법": "중대재해 처벌 등에 관한 법률", "산재보험법": "산업재해보상보험법",
    "고용산재보험료징수법": "고용보험 및 산업재해보상보험의 보험료징수 등에 관한 법률", "보험료징수법": "고용보험 및 산업재해보상보험의 보험료징수 등에 관한 법률",
    "하도급법": "하도급거래 공정화에 관한 법률", "가축분뇨법": "가축분뇨의 관리 및 이용에 관한 법률",
    "소상공인법": "소상공인 기본법", "벤처기업법": "벤처기업육성에 관한 특별법", "건축물분양법": "건축물의 분양에 관한 법률",
    "주택임대차법": "주택임대차보호법", "상가임대차법": "상가건물 임대차보호법", "공공주택법": "공공주택 특별법",
    "민간임대주택법": "민간임대주택에 관한 특별법", "도시공원법": "도시공원 및 녹지 등에 관한 법률", "국토기본법": "국토기본법",
    "건설기계관리법": "건설기계관리법", "산업집적법": "산업집적활성화 및 공장설립에 관한 법률",
    "공장설립법": "산업집적활성화 및 공장설립에 관한 법률", "청탁금지법": "부정청탁 및 금품등 수수의 금지에 관한 법률",
    "정보공개법": "공공기관의 정보공개에 관한 법률", "개인정보법": "개인정보 보호법", "근로기준법시행령": "근로기준법 시행령",
    "고용정책법": "고용정책 기본법", "직업안정법": "직업안정법", "외국인고용법": "외국인근로자의 고용 등에 관한 법률",
    "장애인고용법": "장애인고용촉진 및 직업재활법", "고령자고용법": "고용상 연령차별금지 및 고령자고용촉진에 관한 법률",
    "임금채권보장법": "임금채권보장법", "노동조합법": "노동조합 및 노동관계조정법", "노조법": "노동조합 및 노동관계조정법",
    "근로자참여법": "근로자참여 및 협력증진에 관한 법률", "공인중개사법": "공인중개사법", "주차장법": "주차장법",
    "건축물관리법": "건축물관리법", "녹색건축법": "녹색건축물 조성 지원법", "지구단위계획": "국토의 계획 및 이용에 관한 법률",
    "도로법": "도로법", "택지개발촉진법": "택지개발촉진법", "빈집법": "빈집 및 소규모주택 정비에 관한 특례법",
    "소규모주택정비법": "빈집 및 소규모주택 정비에 관한 특례법", "학교용지법": "학교용지 확보 등에 관한 특례법",
    "전통시장법": "전통시장 및 상점가 육성을 위한 특별법", "유통산업법": "유통산업발전법", "중소기업창업법": "중소기업창업 지원법",
    "중소기업제품구매촉진법": "중소기업제품 구매촉진 및 판로지원에 관한 법률", "판로지원법": "중소기업제품 구매촉진 및 판로지원에 관한 법률",
    "상생협력법": "대ㆍ중소기업 상생협력 촉진에 관한 법률", "지방계약법": "지방자치단체를 당사자로 하는 계약에 관한 법률",
    "국가계약법": "국가를 당사자로 하는 계약에 관한 법률", "옥외광고물법": "옥외광고물 등의 관리와 옥외광고산업 진흥에 관한 법률",
    "자동차손배법": "자동차손해배상 보장법", "교통약자법": "교통약자의 이동편의 증진법", "물류정책기본법": "물류정책기본법",
    "건설산업법": "건설산업기본법", "전기사업법": "전기사업법", "정보통신공사업법": "정보통신공사업법",
    "주임법": "주택임대차보호법", "건산법": "건설산업기본법", "안전보건규칙": "산업안전보건기준에 관한 규칙",
    "산업안전보건규칙": "산업안전보건기준에 관한 규칙", "도시계획시설규칙": "도시ㆍ군계획시설의 결정ㆍ구조 및 설치기준에 관한 규칙",
    "감염병예방법": "감염병의 예방 및 관리에 관한 법률", "물류시설법": "물류시설의 개발 및 운영에 관한 법률",
    "자배법": "자동차손해배상 보장법", "건축물피난방화규칙": "건축물의 피난ㆍ방화구조 등의 기준에 관한 규칙",
    "피난방화규칙": "건축물의 피난ㆍ방화구조 등의 기준에 관한 규칙", "건축설비기준규칙": "건축물의 설비기준 등에 관한 규칙",
    "공간정보관리법": "공간정보의 구축 및 관리 등에 관한 법률", "측량법": "공간정보의 구축 및 관리 등에 관한 법률",
    "임대주택법": "민간임대주택에 관한 특별법", "도로교통법": "도로교통법", "식품위생법": "식품위생법",
    "전자상거래법": "전자상거래 등에서의 소비자보호에 관한 법률", "할부거래법": "할부거래에 관한 법률",
    "여신전문금융업법": "여신전문금융업법", "정보통신망법": "정보통신망 이용촉진 및 정보보호 등에 관한 법률",
    "산업기술보호법": "산업기술의 유출방지 및 보호에 관한 법률", "엔지니어링산업법": "엔지니어링산업 진흥법",
}


class LawStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path))
        self.con.executescript(SCHEMA)
        self._names = None

    # ---- 구축 ------------------------------------------------------------------------------
    def build_from_snapshot(self, parquet_path):
        import pyarrow.parquet as pq
        rows = pq.read_table(parquet_path).to_pylist()
        cur = self.con.cursor()
        n_art = 0
        for r in rows:
            head = r["헤더"]
            g = lambda k: (re.search(k + r"=([^,)]+)", head) or [None, ""])[1].strip()
            law_id = str(r["법령ID"]).strip()
            name = r["법령명"].strip()
            cur.execute("INSERT OR REPLACE INTO laws VALUES (?,?,?,?,?,?,?,?,?)",
                        (law_id, name, norm_name(name), g("법령구분"), g("소관부처"), g("공포일자"), g("시행일자"),
                         f"hf:{SNAPSHOT_REPO}", SNAPSHOT_COLLECTED))
            cur.execute("INSERT OR IGNORE INTO aliases VALUES (?,?,?)", (norm_name(name), law_id, "법령명"))
            for a in split_articles(r["법령본문"]):
                cur.execute("INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?)",
                            (law_id, a["jo"], a["jo_branch"], a["title"], a["text"], a["deleted"], CURRENT))
                n_art += 1
        by_norm = {nn: lid for lid, nn in cur.execute("SELECT law_id, name_norm FROM laws")}
        for ab, full in ALIASES.items():
            lid = by_norm.get(norm_name(full))
            if lid:
                cur.execute("INSERT OR IGNORE INTO aliases VALUES (?,?,?)", (norm_name(ab), lid, "약칭"))
        self.con.commit()
        return {"laws": len(rows), "articles": n_art}

    # ---- 조회 ------------------------------------------------------------------------------
    def names(self):
        """(정규화 이름 → law_id 목록) — 법령명 + 약칭."""
        if self._names is None:
            d = {}
            for a, lid in self.con.execute("SELECT alias_norm, law_id FROM aliases"):
                d.setdefault(a, []).append(lid)
            self._names = d
        return self._names

    def law(self, law_id):
        r = self.con.execute("SELECT law_id,name,kind,ministry,promul_date,eff_date,source,collected FROM laws WHERE law_id=?",
                             (law_id,)).fetchone()
        return dict(zip(["law_id", "name", "kind", "ministry", "promul_date", "eff_date", "source", "collected"], r)) if r else None

    def get_article(self, law_id, jo, jo_branch=0, as_of=None):
        """조문 원문을 돌려준다. 없으면 None.
        스냅샷 모드에서는 현행본만 있으므로 as_of와 상관없이 현행본을 돌려준다(카드에 명시한 한계)."""
        r = self.con.execute("SELECT title,text,deleted,version FROM articles WHERE law_id=? AND jo=? AND jo_branch=? "
                             "ORDER BY version DESC LIMIT 1", (law_id, int(jo), int(jo_branch or 0))).fetchone()
        if not r:
            return None
        return {"law_id": law_id, "jo": int(jo), "jo_branch": int(jo_branch or 0), "title": r[0], "text": r[1],
                "deleted": bool(r[2]), "version": r[3]}

    def max_jo(self, law_id):
        r = self.con.execute("SELECT MAX(jo) FROM articles WHERE law_id=?", (law_id,)).fetchone()
        return r[0] or 0

    def articles_of(self, law_id):
        return [dict(zip(["jo", "jo_branch", "title", "text", "deleted"], r)) for r in
                self.con.execute("SELECT jo,jo_branch,title,text,deleted FROM articles WHERE law_id=? ORDER BY jo,jo_branch",
                                 (law_id,))]

    def all_articles(self):
        return self.con.execute("SELECT a.law_id, l.name, a.jo, a.jo_branch, a.title, a.text FROM articles a "
                                "JOIN laws l ON a.law_id=l.law_id WHERE a.deleted=0")

    def stats(self):
        q = lambda s: self.con.execute(s).fetchone()[0]
        return {"laws": q("SELECT COUNT(*) FROM laws"), "articles": q("SELECT COUNT(*) FROM articles"),
                "aliases": q("SELECT COUNT(*) FROM aliases"),
                "collected": [r[0] for r in self.con.execute("SELECT DISTINCT collected FROM laws")]}


def article_key(law_id, jo, jo_branch=0):
    return f"{law_id}:{int(jo)}" + (f"-{int(jo_branch)}" if jo_branch else "")


def jo_label(jo, jo_branch=0):
    return f"제{jo}조" + (f"의{jo_branch}" if jo_branch else "")
