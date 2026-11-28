"""인용 추출(P3.1) · 법령명 해석(P3.2) · 인용 상태(P3.4).

- 추출: 법령 저장소의 법령명·약칭 사전(Aho-Corasick)으로 띄어쓰기가 들어간 긴 법령명도 찾고,
  홑낫표(「」·｢｣)로 묶였거나 뒤에 조 번호가 붙은 것만 인용으로 본다. 사전에 없는 「…」 이름(조례·고시 등)과
  지시 표현(같은 법·동법·같은 법 시행령·법/영/규칙 제○조)도 처리한다.
- 오프셋은 response_raw(원문) 기준이며, span == raw[start:end] 가 항상 성립한다.
- 상태(cite_status): valid / nonexistent / repealed / name_only / unresolved / text_unavailable
  스냅샷 모드의 기준 시점은 스냅샷 수집일(현행)이다 — 상담일 기준 판정(changed_since)은 API 모드에서만 가능.
"""
from __future__ import annotations

import re

import ahocorasick

from .store import LawStore, article_key, jo_label, norm_name

STRIP = re.compile(r"[\s·ㆍ\-‧・]")
HANGUL = re.compile(r"[가-힣]")
ART = re.compile(
    r"\s*[」｣]?\s*(?:\[\s*별표\s*(?P<bp>\d+)(?:\s*의\s*(?P<bpb>\d+))?\s*\]|별표\s*(?P<bp2>\d+)(?:\s*의\s*(?P<bpb2>\d+))?)?"
    r"\s*(?:제\s*(?P<jo>\d+)\s*조(?:\s*의\s*(?P<job>\d+))?(?:\s*제\s*(?P<hang>\d+)\s*항)?(?:\s*제\s*(?P<ho>\d+)\s*호)?)?")
CHAIN = re.compile(r"\s*(?:및|,|ㆍ|·|또는|과|와|내지|부터)\s*제\s*(?P<jo>\d+)\s*조(?:\s*의\s*(?P<job>\d+))?"
                   r"(?:\s*제\s*(?P<hang>\d+)\s*항)?(?:\s*제\s*(?P<ho>\d+)\s*호)?")
BRACKET = re.compile(r"[「｢]\s*(?P<name>[^」｣\n]{2,60}?)\s*[」｣]")
REL = re.compile(r"(?P<rel>(?:같은|동)\s*법\s*(?:시행령|시행규칙)?|동\s*(?:시행령|시행규칙)|같은\s*(?:영|규칙))"
                 r"|(?<![가-힣])(?P<bare>법|영|규칙|시행령|시행규칙)(?=\s*제\s*\d+\s*조)")
OTHER_SUFFIX = re.compile(r"(조례|고시|훈령|예규|지침|규정|기준|요령|세칙|공고|규칙)$")
LAWISH = re.compile(r"(법률|법|시행령|시행규칙|령|규칙|조례|고시|훈령|예규|지침|규정|기준|요령|세칙)$")
STOP = re.compile(r"^(?:같은|동|이|해당|위|본|당해|상기|관계|관련|각|그|다른|개별|모든|현행|개정|관계)?"
                  r"(?:법률|법|법령|시행령|시행규칙|령|규칙|조례|고시|훈령|예규|규정|지침|기준|요령|세칙)$")
LOCAL_GOV = re.compile(r"(특별시|광역시|특별자치시|특별자치도|[가-힣]{1,4}시|[가-힣]{1,4}군|[가-힣]{1,4}구|[가-힣]{1,3}도)\s*")


def kind_guess(name: str) -> str:
    n = norm_name(name)
    if re.search(r"조례$", n) or (re.search(r"규칙$", n) and LOCAL_GOV.match(name or "") and "시행규칙" not in n):
        return "자치법규"
    if re.search(r"(고시|훈령|예규|지침|규정|기준|요령|세칙|공고)$", n):
        return "행정규칙"
    return "법령"


NAME_PUNCT = re.compile(r"[\s·ㆍ\-‧・･,，?？()（）'\"‘’“”]")
LOCAL_PREFIX = re.compile(r"^(서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충청|충북|충남|전라|전북|전남|경상|경북|경남|제주|[가-힣]{1,4}(시|군|구|도))")


def _name_norm(s: str) -> str:
    """법령명 비교용 정규화 — '(이하 …)' 괄호 설명과 문장부호(반각 가운뎃점·쉼표 등)를 지운다."""
    s = re.sub(r"\(이하[^)]*\)|（이하[^）]*）", "", s or "")
    return NAME_PUNCT.sub("", s)


NOT_NAME_END = re.compile(r"(하여|하고|해서|하며|에서|으로|부터|까지|라|아|어|여|게|지|던|한|된|는|은|을|를|이|가|에|의|로|과|와|도|만|서|며|고|면|나|요|다|및|등|해|중|상|시|후|전|간|뿐|께|들)$")
NOT_NAME_WORD = {"관련", "해당", "현행", "개정", "동", "같은", "위", "본", "상기", "각", "그", "저", "구", "신", "개별", "관계", "당해", "소관",
                 "적용", "근거", "종전", "기존", "별도", "다른", "모든", "특히", "다만", "또는", "그리고"}


def _prev_name_word(raw: str, start: int):
    """괄호 없이 띄어 쓴 이름의 앞 낱말(예: '근로기준 관리법 제2조'의 '근로기준') — 조사·어미로 끝나지 않는 명사꼴만."""
    m = re.search(r"(?<![가-힣])([가-힣]{2,12})[ \t]+$", raw[:start])
    if not m or m.group(1) in NOT_NAME_WORD or NOT_NAME_END.search(m.group(1)):
        return None
    return m.group(1)


def _subseq(a: str, b: str) -> bool:
    it = iter(b)
    return all(ch in it for ch in a)


class CitationExtractor:
    def __init__(self, store: LawStore):
        self.store = store
        self.A = ahocorasick.Automaton()
        for nm, lids in store.names().items():
            if len(nm) >= 2:
                self.A.add_word(nm, (nm, lids[0]))
        self.A.make_automaton()
        self.lawname = {r[0]: r[1] for r in store.con.execute("SELECT law_id, name FROM laws")}
        self.norm2id = {k: v[0] for k, v in store.names().items()}

    # ---- 현행 법령 목록에 없는 법령명 (D-24) ----------------------------------------------------
    def _name_index(self):
        if getattr(self, "_nidx", None) is None:
            bases = sorted({re.sub(r"(시행령|시행규칙)$", "", _name_norm(n)) for n in self.store.names()})
            first = {}
            for b in bases:
                first.setdefault(b[:1], []).append(b)
            self._nidx = (bases, [x for x in bases if len(x) >= 4 and re.search(r"(법|법률)$", x)], first)
        return self._nidx

    def name_absent(self, name: str) -> bool:
        """법률·시행령·시행규칙 꼴의 이름이 현행 법령 목록(스냅샷 = 판정 기준 시점)의 어떤 법령명·약칭과도 맞지 않는가.
        부분 이름(창업지원법 ⊂ 중소기업창업 지원법), '법'/'법률' 꼬리만 다른 이름, 첫 글자가 같은 약칭(근기법 → 근로기준법),
        실제 법령명 앞에 다른 말이 붙은 추출 잡음은 '있음'으로 본다. 조례·규칙(자치법규)·고시·영문·숫자가 든 이름은 판단하지 않는다."""
        n = _name_norm(name)
        if (re.search(r"[A-Za-z0-9]", n) or "조례" in n or (LOCAL_PREFIX.match(n) and n.endswith("규칙"))
                or not re.search(r"(법률|법|시행령|시행규칙)$", n) or n.endswith("방법") or kind_guess(name) != "법령"):
            return False
        b = re.sub(r"(시행령|시행규칙)$", "", re.sub(r"법령$", "법", n))
        if len(b) < 3:
            return False
        bases, bases_long, first = self._name_index()
        if any(b in x for x in bases):
            return False
        if any(x in b and b.endswith(x[-1]) for x in bases_long):
            return False
        core = re.sub(r"(에관한)?(법률|법)$", "", b)
        if len(core) >= 2 and any(core in x for x in bases):
            return False
        return not any(_subseq(b, x) for x in first.get(b[:1], []))

    # ---- 해석 --------------------------------------------------------------------------------
    def resolve(self, name: str):
        """법령명 → (law_id, basis). 공백·가운뎃점 제거 후 법령명/약칭 일치 → '시행령·시행규칙' 분리 일치 순."""
        n = norm_name(name)
        if n in self.norm2id:
            return self.norm2id[n], "일치"
        m = re.match(r"(.+?)(시행령|시행규칙)$", n)
        if m and m.group(1) in self.norm2id:
            base = self.lawname[self.norm2id[m.group(1)]]
            k = norm_name(base) + m.group(2)
            if k in self.norm2id:
                return self.norm2id[k], "약칭+" + m.group(2)
        return None, None

    def family(self, law_id, want: str | None):
        """같은 법령군에서 법률/시행령/시행규칙을 찾는다."""
        base = re.sub(r"\s*(시행령|시행규칙)$", "", self.lawname.get(law_id, ""))
        target = base + ((" " + want) if want else "")
        return self.norm2id.get(norm_name(target))

    def _resolve_rel(self, rel: str, hist):
        """rel(공백 제거) → (law_id | None, 근거가 된 직전 언급 이름 | None)."""
        is_act = lambda n: bool(re.search(r"(법|법률)$", n)) and not re.search(r"(시행령|시행규칙)$", n)
        for nm, lid, raw_name in reversed(hist):
            if rel in ("같은법", "동법"):
                if is_act(nm):
                    return lid, raw_name
            elif rel in ("같은법시행령", "동법시행령", "동시행령"):
                if lid:
                    return self.family(lid, "시행령"), raw_name
            elif rel in ("같은법시행규칙", "동법시행규칙", "동시행규칙"):
                if lid:
                    return self.family(lid, "시행규칙"), raw_name
            elif rel == "같은영":
                if nm.endswith("령"):
                    return lid, raw_name
            elif rel == "같은규칙":
                if nm.endswith("규칙"):
                    return lid, raw_name
            elif rel == "법":
                if re.search(r"(시행령|시행규칙)$", nm) and lid:
                    return self.family(lid, None), raw_name
                if is_act(nm):
                    return lid, raw_name
            elif rel in ("영", "시행령"):
                if nm.endswith("시행령"):
                    return lid, raw_name
                if (is_act(nm) or nm.endswith("시행규칙")) and lid:
                    return self.family(lid, "시행령"), raw_name
            elif rel in ("규칙", "시행규칙"):
                if nm.endswith("시행규칙"):
                    return lid, raw_name
                if (is_act(nm) or nm.endswith("시행령")) and lid:
                    return self.family(lid, "시행규칙"), raw_name
        return None, None

    # ---- 추출 --------------------------------------------------------------------------------
    def extract(self, raw: str):
        idx = [i for i, ch in enumerate(raw) if not STRIP.match(ch)]
        S = "".join(raw[i] for i in idx)
        cands = []
        for end, (nm, lid) in self.A.iter(S):
            s0 = end - len(nm) + 1
            o_start, o_end = idx[s0], idx[end] + 1
            prev = raw[o_start - 1] if o_start > 0 else ""
            if prev and HANGUL.match(prev):
                continue
            cands.append((o_start, o_end, nm, lid))
        cands.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        picked, last_end = [], -1
        for c in cands:
            if c[0] >= last_end:
                picked.append(c)
                last_end = c[1]
        mentions = []
        for o_start, o_end, nm, lid in picked:
            bracket = o_start > 0 and raw[o_start - 1] in "「｢"
            close = raw[o_end] if o_end < len(raw) else ""
            if bracket and close not in "」｣":
                bracket = False  # 「…」 안의 앞부분만 걸린 경우 — 사전에 없는 긴 이름일 수 있다
                continue
            mentions.append({"start": o_start, "end": o_end, "law_id": lid, "law_name_raw": raw[o_start:o_end],
                             "bracket": bracket, "ref_type": "bracket" if bracket else "direct", "basis": "사전"})
        covered = [(m["start"], m["end"]) for m in mentions]
        # 사전에 없는 「…」 이름(조례·고시·옛 법령명 등)
        for m in BRACKET.finditer(raw):
            s, e = m.start("name"), m.end("name")
            if any(a <= s < b or a < e <= b for a, b in covered):
                continue
            nm = m.group("name").strip()
            if not LAWISH.search(norm_name(nm)) or STOP.match(norm_name(nm)) or re.match(r"^(?:같은|동)\s*(?:법|영|규칙|시행)", nm):
                continue  # 「같은 법 시행령」 같은 지시 표현은 아래 REL 단계에서 푼다
            lid, basis = self.resolve(nm)
            mentions.append({"start": s, "end": e, "law_id": lid, "law_name_raw": raw[s:e], "bracket": True,
                             "ref_type": "bracket", "basis": basis or "미해석"})
            covered.append((s, e))
        # 사전에 없는 맨 이름 + 조 번호 (예: ○○시 건축 조례 제5조 → '조례'만 걸리면 STOP)
        for m in re.finditer(r"(?<![가-힣])(?P<name>[가-힣]{2,30}(?:법률|법|시행령|시행규칙|조례|규칙|고시|훈령|예규|규정))\s*제\s*\d+\s*조", raw):
            s, e = m.start("name"), m.end("name")
            if any(a <= s < b or a < e <= b for a, b in covered):
                continue
            nm = m.group("name")
            if STOP.match(nm) or re.match(r"^(?:같은|동)", nm):
                continue
            lid, basis = self.resolve(nm)
            mentions.append({"start": s, "end": e, "law_id": lid, "law_name_raw": nm, "bracket": False,
                             "ref_type": "direct", "basis": basis or "미해석", "name_prev": None if lid else _prev_name_word(raw, s)})
            covered.append((s, e))
        # 지시 표현
        for m in REL.finditer(raw):
            s, e = m.start(), m.end()
            if any(a <= s < b for a, b in covered):
                continue
            mentions.append({"start": s, "end": e, "law_id": None, "law_name_raw": raw[s:e], "bracket": False,
                             "ref_type": "relative", "basis": None, "rel": STRIP.sub("", raw[s:e])})
        mentions.sort(key=lambda x: x["start"])
        # 지시 표현 해소 — 같은 답변 안의 직전 언급을 종류별로 되짚는다.
        hist = []  # (정규화 이름, law_id, 원문 이름)
        for m in mentions:
            if m["ref_type"] != "relative":
                nm = norm_name(self.lawname.get(m["law_id"], m["law_name_raw"]))
                hist.append((nm, m["law_id"], m["law_name_raw"]))
                continue
            lid, src = self._resolve_rel(m["rel"], hist)
            m["basis"] = "unresolved_ref" if src is None else "지시:" + m["rel"]
            m["law_id"] = lid
            if src is not None and lid is None:
                m["law_name_raw_ref"] = src  # 직전 언급이 저장소 밖(조례·고시 등)이면 그 이름을 물려받는다
            if lid is not None:
                hist.append((norm_name(self.lawname.get(lid, "")), lid, m["law_name_raw"]))
        # 조 번호 붙이기
        cites = []
        for m in mentions:
            am = ART.match(raw, m["end"])
            refs = []
            if am and (am.group("jo") or am.group("bp") or am.group("bp2")):
                bp = am.group("bp") or am.group("bp2")
                refs.append({"jo": am.group("jo"), "job": am.group("job"), "hang": am.group("hang"), "ho": am.group("ho"),
                             "bp": bp, "end": am.end()})
                pos = am.end()
                while am.group("jo"):
                    cm = CHAIN.match(raw, pos)
                    if not cm:
                        break
                    refs.append({"jo": cm.group("jo"), "job": cm.group("job"), "hang": cm.group("hang"),
                                 "ho": cm.group("ho"), "bp": None, "end": cm.end()})
                    pos = cm.end()
            if not refs:
                if m["ref_type"] == "relative" or not m["bracket"]:
                    continue  # 맨 법령명 언급(괄호도 조 번호도 없음)은 인용으로 보지 않는다
                refs = [{"jo": None, "job": None, "hang": None, "ho": None, "bp": None, "end": m["end"]}]
            for r in refs:
                cites.append({
                    "law_name_raw": m["law_name_raw"], "law_name_raw_ref": m.get("law_name_raw_ref"),
                    "law_id": m["law_id"], "ref_type": m["ref_type"],
                    "basis": m["basis"], "jo": int(r["jo"]) if r["jo"] else None, "jo_branch": int(r["job"]) if r["job"] else 0,
                    "hang": int(r["hang"]) if r["hang"] else None, "ho": int(r["ho"]) if r["ho"] else None,
                    "byeolpyo": int(r["bp"]) if r["bp"] else None,
                    "start": m["start"], "end": r["end"], "span": raw[m["start"]:r["end"]],
                    **({"name_prev": m["name_prev"]} if m.get("name_prev") else {}),
                })
        return cites

    # ---- 상태 --------------------------------------------------------------------------------
    def status(self, c: dict) -> dict:
        c = dict(c)
        if c["law_id"] is None:
            k = kind_guess(c.get("law_name_raw_ref") or c["law_name_raw"])
            c["kind"] = k
            c["cite_status"] = "text_unavailable" if k != "법령" else "unresolved"
            c["note"] = "스냅샷에 자치법규·행정규칙 없음" if k != "법령" else ("지시 표현 해소 실패" if c["ref_type"] == "relative" else "법령명 해석 실패")
            if k == "법령" and c["ref_type"] != "relative":
                # 규칙 단계(enforce_rules)에서만 쓰는 표시 — 판정 모델에 주는 상태 문구는 바꾸지 않는다(D-24)
                c["name_absent"] = self.name_absent(c["law_name_raw"]) or bool(
                    c.get("name_prev") and self.name_absent(c["name_prev"] + " " + c["law_name_raw"]))
            return c
        law = self.store.law(c["law_id"])
        c["kind"], c["law_name"] = law["kind"], law["name"]
        if c["jo"] is None:
            c["cite_status"] = "text_unavailable" if c["byeolpyo"] else "name_only"
            c["note"] = "별표 원문 없음(스냅샷)" if c["byeolpyo"] else ""
            return c
        art = self.store.get_article(c["law_id"], c["jo"], c["jo_branch"])
        c["article_key"] = article_key(c["law_id"], c["jo"], c["jo_branch"])
        c["jo_label"] = jo_label(c["jo"], c["jo_branch"])
        if art is None:
            c["cite_status"] = "nonexistent"
        elif art["deleted"]:
            c["cite_status"] = "repealed"
        else:
            c["cite_status"] = "valid"
        if c["byeolpyo"]:
            c["note"] = "별표 원문 없음(스냅샷) — 조문만 확인"
        return c
