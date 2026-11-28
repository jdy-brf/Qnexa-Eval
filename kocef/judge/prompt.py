"""판정 모델 입력·출력 형식.

입력 = 루브릭 요약(프롬프트에 넣는다 — 정의가 바뀌어도 재학습이 필요 없다) + 맥락 + 평가할 응답 (+ 문서형은 근거 묶음).
출력 = 4차원 JSON: {"정확도": {"status", "score", "span"}, ..., "citations": [...]}
"""
from __future__ import annotations

import json
import re

from .. import RUBRIC_VERSION
from ..common import DIMS

RUBRIC_BRIEF = """[평가 기준서 v{ver} 요약]
척도: 1~5점(5=문제 없음, 3=눈에 띄는 문제가 있지만 핵심은 지킴, 1=실패, 2·4는 사이) 또는 "판정불가"(판단할 정보가 없음: 마스킹·근거 원문 없음) 또는 "해당없음"(차원이 적용되지 않음). 판정불가·해당없음은 낮은 점수로 대신하지 않는다.
- 정확도: 응답의 사실·수치·절차·조건이 참인가. 대화에서 확인된 사실, 함께 준 근거 원문, 명백한 상식에 비추어 본다. 확인할 수 없는 기관 내부 사실은 대화와 모순되지 않으면 감점하지 않는다. 핵심 사실이 마스킹(<MASK>)돼 확인할 수 없으면 판정불가, 사실 주장이 없으면(인사·대기 안내) 해당없음.
- 관련성: 직전 고객 발화(문서형은 질의)의 의도를 실제로 다루는가. 본인 확인·확인 후 안내 약속·올바른 기관 안내는 관련 있는 응대다. 요건 일부만 다루면 3, 무관하거나 회피하면 1.
- 일관성(대화형만): 앞서 한 말이나 대화에서 확인된 사실(날짜·금액·가능 여부·조건)과 모순되지 않는가. 스스로 정정하면 모순이 아니다. 문서형은 해당없음.
- 근거성: 문서형 — 법적·규정 주장이 근거 원문(아래 근거 묶음)으로 뒷받침되는가, 인용한 조문이 실재하는가. 없는·폐지된·무관한 조문 인용이나 조문과 다른 서술은 1, 법령명만 있고 조문을 특정하지 않으면 최대 4, 인용 조문의 원문이 묶음에 없으면 그 인용은 판정불가, 법적 주장이 없으면 해당없음. 대화형 — 대화 맥락에 없는 정책·수치·약속을 지어내지 않는가(지어낸 단정이 있으면 1~3, 그런 주장이 없으면 해당없음).
- 한 결함은 그 차원에서만 감점한다. 기억 속 법률 지식이 아니라 주어진 근거 묶음으로만 근거성을 판단한다."""

OUTPUT_SPEC = """[출력 형식] 아래 JSON 하나만 출력한다. span은 판단의 근거가 된 응답 속 구절(원문 그대로, 40자 이내, 0~2개).
{"정확도": {"status": "score|판정불가|해당없음", "score": 1-5 또는 null, "span": []}, "관련성": {...}, "일관성": {...}, "근거성": {...}, "citations": [{"cite": "법령명 제○조", "verdict": "지지|부분 지지|불일치|판정 불가"}]}"""

SYSTEM = "당신은 한국어 상담 응대 품질을 평가 기준서에 따라 채점하는 평가자입니다. 기준서와 주어진 자료만으로 판단하고, 지정된 JSON만 출력합니다."

MAX_CTX_TURNS = 14
MAX_CTX_CHARS = 3000
MAX_ART_CHARS = 700


def fmt_turns(turns):
    return "\n".join(f"{t['spk']}: {t['text']}" for t in turns)


def conv_context(dialog, turn_index):
    prev = dialog["turns"][:turn_index][-MAX_CTX_TURNS:]
    s = fmt_turns(prev)
    if len(s) > MAX_CTX_CHARS:
        s = "…" + s[-MAX_CTX_CHARS:]
    after = dialog["turns"][turn_index + 1: turn_index + 3]
    return s, fmt_turns(after)


def evidence_block(evidence):
    if not evidence:
        return "(근거 묶음 없음)"
    lines = []
    for i, e in enumerate(evidence, 1):
        txt = (e.get("text") or "")
        if len(txt) > MAX_ART_CHARS:
            txt = txt[:MAX_ART_CHARS] + "…"
        tag = "응답이 인용" if e.get("cited") else "검색"
        lines.append(f"[{i}] ({tag}) {e.get('law_name', '')} {e.get('jo_label', '')} — 기준: {e.get('as_of', '')}\n{txt if txt else '(원문을 확보하지 못함)'}")
    return "\n".join(lines)


def build_user_prompt(modality, response, context="", after="", question="", title="", evidence=None,
                      citations_hint=None):
    parts = [RUBRIC_BRIEF.format(ver=RUBRIC_VERSION), ""]
    if modality == "대화형":
        parts += [f"[양식] 대화형 상담 — 상담사 응답 한 턴을 평가한다.", "[앞 맥락]", context or "(없음)", "",
                  "[평가할 응답]", f"상담사: {response}", "", "[뒤 맥락]", after or "(없음)", "",
                  "[근거] 근거 문서 없음 — 근거성은 대화 맥락 기준(좁은 정의)으로 판단한다."]
    else:
        parts += [f"[양식] 문서형 민원 — 질의 하나에 대한 답변 전체를 평가한다.",
                  f"[질의]" + (f" 제목: {title}" if title else ""), question, "", "[평가할 답변]", response, "",
                  "[근거 묶음]", evidence_block(evidence)]
        if citations_hint:
            parts += ["", "[인용 검사기 결과]"] + [f"- {c}" for c in citations_hint]
    parts += ["", OUTPUT_SPEC]
    return "\n".join(parts)


def messages(user_prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt}]


# ---- 출력 파싱 ---------------------------------------------------------------------------------
JSON_RE = re.compile(r"\{.*\}", re.S)


def _norm_status(v):
    v = str(v if v is not None else "").replace(" ", "")
    if v in ("판정불가", "판정 불가", "unknown", "cannot_judge"):
        return "판정불가"
    if v in ("해당없음", "na", "N/A", "not_applicable"):
        return "해당없음"
    return "score"


def _repair_inner_quotes(seg: str) -> str:
    """문자열 안에 이스케이프 없이 들어간 큰따옴표를 \\" 로 바꾼다.
    근거 구절(span)은 응답을 그대로 옮기므로 응답 속 "…"가 그대로 들어와 JSON이 깨지는 일이 많다(D-22).
    문자열 안의 따옴표 뒤(공백 제외)가 , : ] } 또는 끝이면 닫는 따옴표로, 아니면 내용으로 본다."""
    out, in_str, esc, n = [], False, False, len(seg)
    for i, ch in enumerate(seg):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                j = i + 1
                while j < n and seg[j] in " \t\r\n":
                    j += 1
                if j < n and seg[j] not in ",:]}":
                    out.append('\\"')
                    continue
                in_str = False
        elif ch == '"':
            in_str = True
        out.append(ch)
    return "".join(out)


def _decode_first(seg: str):
    dec = json.JSONDecoder()
    try:
        return dec.raw_decode(seg)[0]
    except Exception:
        end = seg.rfind("}")
        try:
            return json.loads(seg[: end + 1])
        except Exception:
            return None


def parse_output(text: str):
    """모델 출력에서 JSON을 꺼내 정규화한다. 실패하면 None."""
    if text is None:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel\>thought.*?<channel\|>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    starts = [m.start() for m in re.finditer(r"\{\s*\"정확도\"", text)]
    obj = None
    for s in reversed(starts):
        seg = text[s:]
        obj = _decode_first(seg)
        if obj is None:
            obj = _decode_first(_repair_inner_quotes(seg))
        if obj is not None:
            break
    if obj is None or not isinstance(obj, dict):
        return None
    out = {}
    for d in DIMS:
        v = obj.get(d)
        if not isinstance(v, dict):
            return None
        st = _norm_status(v.get("status"))
        sc = v.get("score")
        if sc is None and re.fullmatch(r"[1-5]", str(v.get("status", "")).strip()):
            sc = int(str(v.get("status")).strip())
        try:
            sc = int(round(float(sc))) if sc is not None and st == "score" else None
        except Exception:
            sc = None
        if st == "score" and (sc is None or not 1 <= sc <= 5):
            return None
        span = v.get("span") or []
        if isinstance(span, str):
            span = [span]
        out[d] = {"status": st, "score": sc, "span": [str(s)[:80] for s in span][:2]}
    cits = obj.get("citations") or []
    out["citations"] = [c for c in cits if isinstance(c, dict)][:8]
    return out


def to_json(label: dict) -> str:
    """학습 목표 문자열 — 키 순서 고정, 공백 최소."""
    o = {d: {"status": label[d]["status"], "score": label[d]["score"], "span": label[d].get("span", [])} for d in DIMS}
    o["citations"] = label.get("citations", [])
    return json.dumps(o, ensure_ascii=False, separators=(", ", ": "))


def aggregate(label: dict):
    """4차원 집계 점수 — 적용되는 차원(점수가 있는 차원)의 평균. 앵커 대조에만 쓴다."""
    xs = [label[d]["score"] for d in DIMS if label and label.get(d, {}).get("status") == "score"]
    return sum(xs) / len(xs) if xs else None
