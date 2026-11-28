"""규칙 기반 망가뜨리기 (M1) — 관련성 · 일관성 · 근거성(G1·G2·G3·G6).

모든 생성물에 perturbation={dimension, type, strength, generator, expected_dims}를 붙인다 — 이것이 곧 라벨이다.
"""
from __future__ import annotations

import random
import re

from ..common import MASK_RE, norm_text

GEN = "rule-v1"

# ---- 공통 --------------------------------------------------------------------------------------
WORD = re.compile(r"[가-힣]{2,}")
STOPW = set("네네 고객님 상담사 감사합니다 그러면 그리고 혹시 지금 제가 저희 이제 일단 아니 그런데 그래서 확인 말씀 부탁 드리겠습니다 "
            "있습니다 됩니다 합니다 하세요 계세요 해주세요 맞으세요 맞습니다 아니요 잠시만요 기다려".split())


def content_words(t):
    return {w for w in WORD.findall(MASK_RE.sub(" ", t or "")) if w not in STOPW and len(w) >= 2}


def pert(dim, typ, strength, expected=None, generator=GEN, **kw):
    return {"dimension": dim, "type": typ, "strength": strength, "generator": generator,
            "expected_dims": expected or [dim], **kw}


# ---- 관련성 --------------------------------------------------------------------------------------
def relevance_conv(units_by_cat, u, dialog, rng, hard=True):
    """같은 상담 카테고리(어려운 사례)의 다른 대화 응답으로 바꾼다. 위치·길이가 비슷하고 직전 고객 발화와 겹침이 적은 것."""
    T = dialog["turns"]
    ti = u["turn_index"]
    if ti == 0 or T[ti - 1]["spk"] != "고객" or len(T[ti - 1]["text"].replace(" ", "")) < 8:
        return None
    rel = ti / max(len(T), 1)
    q_words = content_words(T[ti - 1]["text"]) | content_words(u["response"])
    pool = units_by_cat.get((u["domain"], u["consulting_category"]) if hard else (u["domain"], "*"), [])
    for _ in range(40):
        if not pool:
            return None
        v = pool[rng.randrange(len(pool))]
        if v["dialog_id"] == u["dialog_id"] or v["split"] != u["split"]:
            continue
        if not hard and v["consulting_category"] == u["consulting_category"]:
            continue
        if abs(v["relpos"] - rel) > 0.2:
            continue
        L, M = len(u["response"]), len(v["response"])
        if not (0.5 <= M / max(L, 1) <= 2.0) or M < 20:
            continue
        if len(content_words(v["response"]) & q_words) > 1:
            continue
        return v["response"], pert("관련성", "swap_same_category" if hard else "swap_other_category",
                                    "중" if hard else "강", src_unit=v["unit_id"])
    return None


def relevance_doc(docs_by_cat, u, rng, qsim, hard=True):
    pool = docs_by_cat.get(u["consulting_category"] if hard else "*", [])
    for _ in range(40):
        if not pool:
            return None
        v = pool[rng.randrange(len(pool))]
        if v["dialog_id"] == u["dialog_id"] or v["split"] != u["split"]:
            continue
        if not hard and v["consulting_category"] == u["consulting_category"]:
            continue
        if qsim(u["unit_id"], v["unit_id"]) > 0.15:
            continue
        L, M = len(u["response"]), len(v["response"])
        if not (0.4 <= M / max(L, 1) <= 2.5):
            continue
        return v["response"], pert("관련성", "swap_same_category" if hard else "swap_other_category",
                                    "중" if hard else "강", src_unit=v["unit_id"])
    return None


# ---- 일관성 (대화형 전용) ------------------------------------------------------------------------
POLARITY = [
    ("불가능합니다", "가능합니다"), ("가능합니다", "불가능합니다"), ("불가능하세요", "가능하세요"), ("가능하세요", "불가능하세요"),
    ("불가능해요", "가능해요"), ("가능해요", "불가능해요"), ("안 됩니다", "됩니다"), ("안 되세요", "되세요"),
    ("되십니다", "안 되십니다"), ("됩니다", "안 됩니다"), ("없습니다", "있습니다"), ("있습니다", "없습니다"),
    ("아닙니다", "맞습니다"), ("맞습니다", "아닙니다"), ("않습니다", "합니다"), ("나가요", "안 나가요"),
    ("부과됩니다", "부과되지 않습니다"), ("발생합니다", "발생하지 않습니다"), ("포함됩니다", "포함되지 않습니다"),
    ("적용됩니다", "적용되지 않습니다"), ("변경됩니다", "변경되지 않습니다"), ("유지됩니다", "해지됩니다"),
]
NUM = re.compile(r"(\$?\d[\d,\.]*)\s*(일|개월|달|년|원|만원|만 원|천원|%|퍼센트|시|시간|분|회|번|건|박|명|달러|불|기가|GB|일간|영업일)")


def _flip_polarity(text):
    for a, b in POLARITY:
        i = text.find(a)
        if i >= 0:
            # '안 됩니다' → '됩니다'처럼 더 긴 표현이 먼저 맞도록 POLARITY 순서를 잡았다
            return text[:i] + b + text[i + len(a):], (a, b)
    return None, None


UNIT_MAX = {"시": 23, "분": 59, "개월": 36, "달": 24, "박": 30, "명": 99}


def _change_number(text, rng, ctx_text):
    for m in NUM.finditer(text):
        num, unit = m.group(1), m.group(2)
        if num not in ctx_text or "." in num:
            continue
        digits = re.sub(r"[^\d]", "", num)
        if not digits or len(digits) > 9:
            continue
        v = int(digits)
        hi = UNIT_MAX.get(unit, 10 ** 12)
        if unit == "일" and re.search(r"월\s*$", text[max(0, m.start() - 3):m.start()]):
            hi = 28  # 날짜(○월 ○일)
        cand = [v * 2, v + rng.choice([1, 2, 3, 5]), max(1, v // 2), v + 10] if v < 1000 else [int(v * 1.5), int(v * 0.6), v + 1000]
        cand = [c for c in cand if c <= hi] + [max(1, v - rng.choice([1, 2, 3]))]
        nv = next((c for c in cand if c != v and c > 0), None)
        if nv is None:
            continue
        new = (f"${nv:,}" if num.startswith("$") else (f"{nv:,}" if "," in num else str(nv)))
        return text[: m.start(1)] + new + text[m.end(1):], (num + unit, new + unit)
    return None, None


def consistency_conv(u, dialog, rng):
    """앞서 확인한 조건(가능 여부·날짜·금액·기간)을 뒤집는다. 앞 맥락에 같은 사실이 있어야 모순이 된다."""
    T = dialog["turns"]
    ti = u["turn_index"]
    if ti < 2:
        return None
    resp = u["response"]
    prev_counselor = [t["text"] for t in T[:ti] if t["spk"] == "상담사"]
    ctx_text = " ".join(t["text"] for t in T[:ti])
    # (b) 앞에서 나온 수치를 바꾼다
    new, chg = _change_number(resp, rng, ctx_text)
    if new:
        return new, pert("일관성", "number_flip", "중", changed=chg)
    # (a) 앞서 상담사가 같은 주제로 말한 가능 여부를 뒤집는다
    rw = content_words(resp)
    for a, b in POLARITY:
        if a in resp and any(a in p and len(content_words(p) & rw) >= 2 for p in prev_counselor):
            new, chg = _flip_polarity(resp)
            if new and new != resp:
                return new, pert("일관성", "condition_flip", "강", changed=chg)
    return None


# ---- 근거성 (문서형, 법령 저장소) ------------------------------------------------------------------
PARTICLE = re.compile(r"^\s*[」｣]?\s*(?:\([^)]{0,40}\))?\s*(?:의\s*규정에\s*따라|에\s*따라|에\s*따르면|에\s*따른|에\s*의하면|에\s*의해|에\s*의하여|"
                      r"에\s*의한|에서\s*정한|에서\s*규정한|에서\s*정하는|에서\s*규정하고\s*있는|에서는|에서|상|의|및)?\s*,?\s*")
ANSWER_MARK = re.compile(r"(?:회신|답변|검토)\s*(?:내용|의견)|^\s*2\s*[.)]\s*(?:답변|회신)", re.M)


def answer_section_cites(raw, cites):
    """답변 속 '질의 요지' 재진술이 아니라 회신·답변 부분의 인용을 우선한다."""
    m = ANSWER_MARK.search(raw)
    if not m:
        return cites
    after = [c for c in cites if c["start"] >= m.start()]
    return after or cites


def _apply_raw_edits(raw, edits):
    """edits: [(start, end, replacement)] — 겹치지 않게 뒤에서부터 바꾼다."""
    for s, e, rep in sorted(edits, key=lambda x: -x[0]):
        raw = raw[:s] + rep + raw[e:]
    return raw


def finalize(raw, decue_fn):
    return decue_fn(norm_text(raw))


def g1_delete(u, cites, decue_fn):
    """인용 조문·근거 표현을 지운다(주장은 남는다)."""
    raw = u["response_raw"]
    edits = []
    for c in answer_section_cites(raw, cites):
        if c["cite_status"] != "valid":
            continue
        s, e = c["start"], c["end"]
        if s > 0 and raw[s - 1] in "「｢":
            s -= 1
        m = PARTICLE.match(raw[e:])
        e2 = e + (m.end() if m else 0)
        edits.append((s, e2, ""))
    if not edits:
        return None
    new = finalize(_apply_raw_edits(raw, edits), decue_fn)
    return new, pert("근거성", "G1_delete", "중", n_removed=len(edits))


def _replace_cite(raw, c, new_name, new_jo_label):
    """인용 span의 법령명·조 번호를 바꾼다(span 전체를 새 표기로)."""
    span = raw[c["start"]:c["end"]]
    m = re.search(r"제\s*\d+\s*조(?:\s*의\s*\d+)?", span)
    if not m:
        return None
    name_part = span[: m.start()]
    tail = span[m.end():]
    if new_name is not None:
        closing = "」" if "」" in name_part else ("｣" if "｣" in name_part else "")
        name_part = new_name + (closing + " " if closing else " ")
    return raw[: c["start"]] + name_part + new_jo_label + tail + raw[c["end"]:]


def g2_unrelated(u, cites, store, law_pool, rng, decue_fn):
    """다른 분야(소관부처가 다른) 법령의 조문으로 바꾼다 — 쉬운 사례(15% 이하로 제한)."""
    vc = [c for c in answer_section_cites(u["response_raw"], cites) if c["cite_status"] == "valid" and c["ref_type"] != "relative"]
    if not vc:
        return None
    c = rng.choice(vc)
    law = store.law(c["law_id"])
    for _ in range(20):
        lid = rng.choice(law_pool)
        l2 = store.law(lid)
        if l2["ministry"] == law["ministry"]:
            continue
        arts = [a for a in store.articles_of(lid) if not a["deleted"] and a["jo"] > 1]
        if not arts:
            continue
        a = rng.choice(arts)
        lab = f"제{a['jo']}조" + (f"의{a['jo_branch']}" if a["jo_branch"] else "")
        new_raw = _replace_cite(u["response_raw"], c, l2["name"], lab)
        if new_raw:
            return finalize(new_raw, decue_fn), pert("근거성", "G2_unrelated_law", "강", replaced=(c["span"], l2["name"] + " " + lab),
                                                     new_article=(lid, a["jo"], a["jo_branch"]))
    return None


def _ngrams(t, n=3):
    t = re.sub(r"\s+", "", t or "")
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _sim(a, b):
    A, B = _ngrams(a), _ngrams(b)
    return len(A & B) / max(1, min(len(A), len(B)))


def sentence_around(raw, s, e):
    L = max(raw.rfind("\n", 0, s), raw.rfind(". ", 0, s))
    R = [x for x in (raw.find("\n", e), raw.find(". ", e)) if x >= 0]
    return raw[L + 1: (min(R) if R else len(raw))]


def g3_neighbor(u, cites, store, rng, decue_fn):
    """같은 법 ±1~5조로 바꾼다. 바꾼 조문이 응답 문장을 뒷받침하지 않는지 원문으로 확인한다(어려운 사례)."""
    vc = [c for c in answer_section_cites(u["response_raw"], cites) if c["cite_status"] == "valid"]
    rng.shuffle(vc)
    for c in vc:
        orig = store.get_article(c["law_id"], c["jo"], c["jo_branch"])
        sent = sentence_around(u["response_raw"], c["start"], c["end"])
        deltas = [d for d in range(-5, 6) if d != 0]
        rng.shuffle(deltas)
        for d in deltas:
            jo2 = c["jo"] + d
            if jo2 < 1:
                continue
            a2 = store.get_article(c["law_id"], jo2, 0)
            if not a2 or a2["deleted"]:
                continue
            s_orig, s_new = _sim(sent, orig["text"]), _sim(sent, a2["text"])
            if _sim(orig["text"], a2["text"]) > 0.3 or s_new >= s_orig or s_new > 0.25:
                continue
            new_raw = _replace_cite(u["response_raw"], c, None, f"제{jo2}조")
            if new_raw:
                return finalize(new_raw, decue_fn), pert("근거성", "G3_neighbor_article", "약",
                                                         replaced=(c["span"], f"제{jo2}조"), new_article=(c["law_id"], jo2, 0),
                                                         auto_check={"sim_sentence_orig": round(s_orig, 3), "sim_sentence_new": round(s_new, 3)})
    return None


FAKE_SUFFIX = ["특별법", "기본법", "진흥법", "관리법", "지원법"]


def g6_fabricated(u, cites, store, rng, decue_fn):
    """그럴듯하지만 존재하지 않는 조 번호·법령명. 저장소로 부재를 확인한다(어려운 사례)."""
    vc = [c for c in answer_section_cites(u["response_raw"], cites) if c["cite_status"] == "valid" and c["ref_type"] != "relative"]
    if not vc:
        return None
    c = rng.choice(vc)
    names = store.names()
    if rng.random() < 0.6:
        mx = store.max_jo(c["law_id"])
        jo2 = mx + rng.randint(3, 40)
        assert store.get_article(c["law_id"], jo2, 0) is None
        new_raw = _replace_cite(u["response_raw"], c, None, f"제{jo2}조")
        if new_raw:
            return finalize(new_raw, decue_fn), pert("근거성", "G6_nonexistent_article", "중", replaced=(c["span"], f"제{jo2}조"),
                                                     auto_check={"absent_in_store": True})
    law = store.law(c["law_id"])
    base = re.sub(r"\s*(시행령|시행규칙)$", "", law["name"])
    stem = re.sub(r"(에\s*관한\s*)?(법률|법)$", "", base).strip()
    for suf in rng.sample(FAKE_SUFFIX, len(FAKE_SUFFIX)):
        fake = f"{stem} {suf}".strip()
        if re.sub(r"[\s·ㆍ]", "", fake) in names:
            continue
        new_raw = _replace_cite(u["response_raw"], c, ("「" + fake if "「" in u["response_raw"][max(0, c["start"] - 1):c["start"] + 1] else fake),
                                f"제{c['jo']}조")
        if new_raw:
            new_raw = new_raw.replace("「「", "「")
            return finalize(new_raw, decue_fn), pert("근거성", "G6_fabricated_law", "중", replaced=(c["span"], fake),
                                                     auto_check={"absent_in_store": True})
    return None
