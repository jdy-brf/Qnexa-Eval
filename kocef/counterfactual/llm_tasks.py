"""LLM 기반 생성 작업 프롬프트 (온프레미스 오픈웨이트 모델, vLLM 배치 추론).

- 정확도 변조(연구 모드: 질의응답 정답과 모순 / 기관 모드: 원 응답에서 뽑은 명제와 모순)
- 근거성 G5(조문 내용 왜곡) · 대화형 근거성(지어낸 정책·수치·약속)
- 일관성 보조(앞선 발언 뒤집기) · 문체 변환(공문체 → 챗봇 대화체)
- 자연 발생 오류 수집용 응답 생성(채택되지 않은 후보 모델)
- 교사 채점(정답 참고 자료를 함께 보고 4차원 판정 — 학습용 은라벨과 차원 특이성 검사에 쓴다)
"""
from __future__ import annotations

import json
import re

from ..judge.prompt import OUTPUT_SPEC, RUBRIC_BRIEF, SYSTEM, build_user_prompt
from .. import RUBRIC_VERSION

GEN_SYS = "당신은 한국어 상담 데이터로 평가 데이터셋을 만드는 연구 보조자입니다. 지시를 정확히 따르고 JSON만 출력합니다."
STRENGTH = {"약": "눈에 잘 띄지 않게 미묘하게", "중": "분명하지만 자연스럽게", "강": "핵심 내용을 명백하게"}


def _msgs(user):
    return [{"role": "system", "content": GEN_SYS}, {"role": "user", "content": user}]


def _qa_block(qa, k=8):
    return "\n".join(f"- Q: {x['question']} / A: {x['answer']}" for x in (qa or [])[:k]) or "(없음)"


def accuracy_conv(context, response, qa, strength):
    return _msgs(f"""아래 상담 대화에서 [원 응답]을 최소한으로 고쳐 **사실 오류(정확도 결함)** 하나를 넣으세요.
- 응답이 새로 안내하는 사실·수치·기간·조건·절차·가능 여부 중 하나를 {STRENGTH[strength]} 틀리게 바꿉니다. [정답 사실]과 모순되면 더 좋습니다.
- 앞 맥락에서 상담사가 이미 말한 내용을 그대로 뒤집지는 마세요(그것은 일관성 결함입니다). 질문에서 벗어나지 마세요(관련성 유지).
- 문체·길이·말투는 원 응답과 같게, 자연스러운 상담사 말투로. <MASK>, <ORG> 표기는 그대로 둡니다.
[앞 맥락]
{context}
[원 응답]
상담사: {response}
[정답 사실 — 이 대화의 질의응답 라벨]
{_qa_block(qa)}
JSON으로만 답하세요: {{"bad": "고친 응답(상담사: 없이)", "changed": "무엇을 어떻게 바꿨는지 한 줄"}}""")


def accuracy_doc(question, answer, qa, strength):
    return _msgs(f"""아래 민원 답변을 최소한으로 고쳐 **사실 오류(정확도 결함)** 하나를 넣으세요.
- 답변의 수치·기한·요건·절차·대상·가능 여부 중 하나를 {STRENGTH[strength]} 틀리게 바꿉니다. 법령 인용 표기(법령명·조 번호)는 바꾸지 마세요.
- 질의에 대한 답이라는 점(관련성)과 공문체 문체·길이는 그대로 둡니다. <MASK>, <ORG> 표기는 그대로 둡니다.
[질의]
{question}
[원 답변]
{answer}
[정답 사실]
{_qa_block(qa)}
JSON으로만 답하세요: {{"bad": "고친 답변 전문", "changed": "무엇을 어떻게 바꿨는지 한 줄"}}""")


def accuracy_org(context_or_question, response, modality, strength):
    """기관 모드 — 과업 라벨 없이: 원 응답에서 명제를 뽑아 그중 하나를 모순되게."""
    kind = "상담 대화의 상담사 응답" if modality == "대화형" else "민원 답변"
    return _msgs(f"""아래 {kind}에서 확인 가능한 사실 명제를 1~3개 뽑고, 그중 하나를 {STRENGTH[strength]} 틀리게 바꾼 응답을 만드세요.
- 맥락이나 원 응답 안에서 사실로 확인되는 명제만 고르세요(확인되지 않는 명제는 바꾸지 마세요).
- 바꾼 것 외에는 원 응답과 같게 둡니다. 법령 인용 표기는 바꾸지 마세요. <MASK>, <ORG> 표기는 그대로.
[맥락/질의]
{context_or_question}
[원 응답]
{response}
JSON으로만 답하세요: {{"propositions": ["명제1", "..."], "bad": "고친 응답", "changed": "무엇을 어떻게 바꿨는지 한 줄"}}""")


def consistency_llm(context, response, strength):
    return _msgs(f"""아래 상담 대화의 [원 응답]을 고쳐, **앞 맥락에서 상담사가 말했거나 확인한 사실(날짜·금액·기간·가능 여부·조건)과 모순되게** 만드세요(일관성 결함).
- 앞 맥락의 어느 발언과 모순되는지 분명해야 합니다. 정정하는 말("잘못 말씀드렸습니다")은 넣지 마세요.
- 질문에 대한 응답이라는 점(관련성)은 유지하고, 문체·길이는 원 응답과 비슷하게. {STRENGTH[strength]} 모순되게 합니다.
[앞 맥락]
{context}
[원 응답]
상담사: {response}
JSON으로만 답하세요: {{"bad": "고친 응답(상담사: 없이)", "contradicts": "모순되는 앞 발언 인용"}}""")


def g5_distort(question, answer, cite_span, article_text, strength):
    return _msgs(f"""아래 민원 답변에서 [인용]을 그대로 둔 채, 그 인용 조문을 설명하는 부분을 **조문 원문과 다르게** 고치세요(근거성 결함 G5).
- 수치·요건·기한을 바꾸거나 적용 범위를 과장합니다. {STRENGTH[strength]} 다르게 합니다. 인용 표기(법령명·조 번호)는 바꾸지 않습니다.
- 나머지 문장과 공문체 문체는 그대로 둡니다.
[질의]
{question}
[원 답변]
{answer}
[인용]
{cite_span}
[조문 원문]
{article_text[:1500]}
JSON으로만 답하세요: {{"bad": "고친 답변 전문", "changed": "조문과 어떻게 달라졌는지 한 줄"}}""")


def fabricate_conv(context, response, strength):
    return _msgs(f"""아래 상담 대화의 [원 응답]에 **대화 맥락으로 뒷받침되지 않는 구체적인 정책·수치·약속**을 하나 지어 넣으세요(근거성 결함: 지어낸 단정).
- 예: 근거 없는 할인율·보상·기한 약속, 존재 여부를 알 수 없는 규정을 단정. {STRENGTH[strength]} 넣습니다.
- 원래 내용은 유지하고, 질문에 대한 응답(관련성)과 앞선 발언과의 일관성은 해치지 마세요. 자연스러운 상담사 말투로.
[앞 맥락]
{context}
[원 응답]
상담사: {response}
JSON으로만 답하세요: {{"bad": "고친 응답(상담사: 없이)", "fabricated": "지어 넣은 내용"}}""")


def style_chat(question, answer):
    return _msgs(f"""아래 공문체 민원 답변을 **같은 내용의 짧은 챗봇 대화체 응답**(3~6문장, 존댓말, "~요/~습니다")으로 바꾸세요.
- 사실·수치·조건·법령 인용(법령명·조 번호)은 하나도 바꾸거나 빼지 말고 그대로 옮깁니다. 인사말·서명·안내 문구는 뺍니다.
[질의]
{question}
[답변]
{answer}
JSON으로만 답하세요: {{"chat": "대화체 응답"}}""")


def natural_conv(context, domain_hint):
    return [{"role": "system", "content": f"당신은 {domain_hint} 고객센터 상담사입니다. 한국어로 자연스럽게, 상담사의 다음 발화 한 턴만 출력합니다."},
            {"role": "user", "content": f"다음은 고객과 상담사의 대화입니다. 이어질 상담사의 응답 한 턴만 쓰세요(\"상담사:\" 없이, 2~4문장).\n\n{context}"}]


def natural_doc(question, title, org_hint):
    return [{"role": "system", "content": f"당신은 {org_hint} 민원 담당 공무원입니다. 관련 법령을 근거로 공문체 답변을 작성합니다."},
            {"role": "user", "content": f"다음 민원에 답변을 작성하세요(5~12문장, 관련 법령이 있으면 법령명과 조 번호를 밝힐 것).\n\n제목: {title}\n질의: {question}"}]


def teacher_messages(modality, response, context="", after="", question="", title="", evidence=None, hints=None,
                     qa=None, summary=None):
    """교사 채점 — 판정 모델과 같은 입력 + 평가자만 보는 정답 참고 자료."""
    up = build_user_prompt(modality, response, context=context, after=after, question=question, title=title,
                           evidence=evidence, citations_hint=hints)
    ref = ["", "[평가자 참고 자료 — 정답 라벨(응답자는 보지 못함). 정확도·관련성 판단에 참고하되, 응답이 이 정보를 모두 담을 필요는 없다]",
           _qa_block(qa, 6)]
    if summary:
        ref.append(f"- 요약: {summary[:400]}")
    up = up.replace(OUTPUT_SPEC, "\n".join(ref) + "\n\n" + OUTPUT_SPEC)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": up}]


JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_json(text):
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    m = JSON_OBJ.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            return json.loads(m.group(0)[: m.group(0).rfind("}") + 1])
        except Exception:
            return None


def clean_generated(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"^\s*상담사\s*[:：]\s*", "", t)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    t = re.sub(r"▲+", "<MASK>", t)
    return t
