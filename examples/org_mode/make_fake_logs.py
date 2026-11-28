#!/usr/bin/env python3
"""기관 모드 예제용 가짜 로그 — 가상의 '가상구청'. **모든 문장은 템플릿으로 직접 만든 합성 데이터다(AI-Hub 원문 아님).**

출력
  fake_logs_document.jsonl      문서형 민원 120건 {doc_id, question, answer, title, date, org}
  fake_logs_conversation.jsonl  콜센터 대화 60건 {dialog_id, turns:[{speaker, text}]}
  anchors_100.jsonl             품질 판정(앵커) 100건 {id, satisfied} — 문서형 70 + 대화형 30
과업 라벨(분류·요약·질의응답)은 없다 — 기관 모드는 과업 라벨 없이 동작한다.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = random.Random(7)

DOC_TOPICS = [
    ("주차", "아파트 단지 앞 도로에 장기 주차된 차량 신고", "단지 앞 이면도로에 같은 차량이 2주째 주차돼 있습니다. 단속이 가능한가요?",
     "「도로교통법」 제32조에 따라 교차로·횡단보도·건널목 등에서는 정차와 주차가 금지되며, 그 밖의 장소는 주차금지 표지가 있는 경우 단속 대상입니다. 현장을 확인한 뒤 단속 여부를 판단하겠습니다.",
     "도로교통법", 32),
    ("건축", "단독주택 증축 시 신고 대상인지 문의", "단독주택에 15제곱미터 정도 방을 늘리려 합니다. 허가를 받아야 하나요, 신고로 되나요?",
     "「건축법」 제14조에 따라 바닥면적 합계 85제곱미터 이내의 증축은 건축신고로 갈음할 수 있습니다. 다만 대지가 지구단위계획구역 등에 해당하면 별도 검토가 필요합니다.",
     "건축법", 14),
    ("폐기물", "생활폐기물 배출 요일 문의", "우리 동네는 일반 쓰레기를 무슨 요일에 내놓아야 하나요?",
     "「폐기물관리법」 제15조에 따라 생활폐기물 배출자는 구 조례로 정하는 방법과 시간에 맞춰 배출해야 합니다. 가상동은 일·화·목요일 저녁 7시부터 자정까지 배출하시면 됩니다.",
     "폐기물관리법", 15),
    ("여권", "여권 재발급 시 필요 서류", "여권을 잃어버렸는데 재발급하려면 무엇을 가져가야 하나요?",
     "「여권법」 제9조에 따라 여권 발급은 본인이 직접 신청해야 하며, 분실한 경우 여권 분실 신고서와 신분증, 여권용 사진 1매를 지참해 구청 민원여권과로 방문하시면 됩니다.",
     "여권법", 9),
    ("등본", "주민등록등본 대리 발급", "부모님 대신 주민등록등본을 떼어 드릴 수 있나요?",
     "「주민등록법」 제29조에 따라 본인이나 세대원이 아닌 경우 위임장과 위임자·대리인의 신분증이 있어야 등본을 발급받을 수 있습니다.",
     "주민등록법", 29),
    ("소음", "공사장 소음 민원", "새벽 6시부터 공사장 소음이 심합니다. 제재할 수 없나요?",
     "「소음ㆍ진동관리법」 제21조에 따라 특정공사 사전신고 대상 공사장은 생활소음 규제기준을 지켜야 하며, 조석(05시~07시)에는 기준이 더 엄격합니다. 현장 측정 후 기준 초과 시 행정처분하겠습니다.",
     "소음ㆍ진동관리법", 21),
    ("간판", "상가 간판 설치 허가", "1층 상가에 돌출 간판을 달고 싶습니다. 허가가 필요한가요?",
     "「옥외광고물 등의 관리와 옥외광고산업 진흥에 관한 법률」 제3조에 따라 일정 규모 이상의 돌출간판은 허가 또는 신고 대상입니다. 크기와 설치 위치를 확인할 수 있는 도면을 지참해 주시기 바랍니다.",
     "옥외광고물 등의 관리와 옥외광고산업 진흥에 관한 법률", 3),
    ("도로점용", "가게 앞 인도에 테이블 설치", "가게 앞 인도에 테이블 두 개를 놓아도 되나요?",
     "「도로법」 제61조에 따라 도로에 물건을 설치해 점용하려면 도로관리청의 점용허가를 받아야 하며, 보행에 지장을 주는 경우 허가되지 않을 수 있습니다.",
     "도로법", 61),
]
POOR = ["담당 부서에서 검토 후 별도 안내드리겠습니다.", "관련 법령을 참고하시기 바랍니다.", "해당 사항은 저희 소관이 아닌 것으로 보입니다."]

CONV_TOPICS = [
    ("대형폐기물을 버리려는데 어떻게 하나요?", "대형폐기물은 구청 누리집에서 배출 신고 후 스티커를 출력해 붙여 내놓으시면 됩니다.",
     "매트리스는 수수료가 얼마예요?", "싱글 매트리스는 {a}원, 더블은 {b}원입니다.", "언제 수거해 가나요?", "신고하신 날부터 {d}일 안에 수거합니다."),
    ("불법 주차 신고는 어디로 하나요?", "안전신문고 앱이나 구청 교통지도과로 신고하실 수 있습니다.",
     "사진은 몇 장 필요해요?", "1분 이상 간격을 두고 같은 위치에서 찍은 사진 {d}장이 필요합니다.", "처리 결과는 언제 알 수 있죠?", "보통 {e}일 안에 문자로 알려 드립니다."),
    ("여권 발급 수수료가 얼마예요?", "10년 복수여권 58면은 {a}원, 26면은 {b}원입니다.",
     "발급까지 며칠 걸려요?", "접수일부터 영업일 기준 {d}일 정도 걸립니다.", "대리 수령도 되나요?", "네, 위임장과 대리인 신분증이 있으면 가능합니다."),
]


def fmt(t, v):
    return t.format(**v)


def main():
    docs, anchors = [], []
    for i in range(120):
        cat, title, q, a, law, jo = DOC_TOPICS[i % len(DOC_TOPICS)]
        quality = rng.random()
        if quality < 0.25:
            ans = f"안녕하십니까. 가상구청입니다. 귀하의 민원에 대하여 답변드립니다. {rng.choice(POOR)} 감사합니다."
            sat = int(rng.random() < 0.2)
        elif quality < 0.4:
            wrong = a.replace(f"제{jo}조", f"제{jo + rng.randint(1, 4)}조")
            ans = f"안녕하십니까. 가상구청 {cat} 담당입니다. {wrong} 추가 문의는 담당 부서로 연락 주시기 바랍니다."
            sat = int(rng.random() < 0.5)
        else:
            ans = f"안녕하십니까. 가상구청 {cat} 담당입니다. 귀하의 민원에 대하여 아래와 같이 답변드립니다.\n{a}\n추가 문의는 담당 부서(☎ 02-000-0000)로 연락 주시기 바랍니다."
            sat = int(rng.random() < 0.8)
        did = f"doc{i:03d}"
        docs.append({"doc_id": did, "title": title, "question": q + (" 빠른 답변 부탁드립니다." if i % 3 == 0 else ""), "answer": ans,
                     "date": f"2025{(i % 12) + 1:02d}{(i % 27) + 1:02d}", "org": "가상구청"})
        if len(anchors) < 70:
            anchors.append({"id": did, "satisfied": sat})
    convs = []
    for i in range(60):
        t = CONV_TOPICS[i % len(CONV_TOPICS)]
        v = {"a": rng.choice([5000, 6000, 7000]), "b": rng.choice([8000, 9000, 10000]), "d": rng.choice([2, 3, 5]), "e": rng.choice([7, 10, 14])}
        poor = rng.random() < 0.3
        turns = [{"speaker": "상담사", "text": "네, 가상구청 콜센터입니다. 무엇을 도와드릴까요?"},
                 {"speaker": "고객", "text": t[0]}, {"speaker": "상담사", "text": fmt(t[1], v)},
                 {"speaker": "고객", "text": t[2]},
                 {"speaker": "상담사", "text": "그 부분은 제가 잘 모르겠습니다. 다시 전화 주시겠어요?" if poor else fmt(t[3], v)},
                 {"speaker": "고객", "text": t[4]}, {"speaker": "상담사", "text": fmt(t[5], v)},
                 {"speaker": "고객", "text": "네, 알겠습니다. 감사합니다."}, {"speaker": "상담사", "text": "감사합니다. 좋은 하루 보내세요."}]
        did = f"conv{i:03d}"
        convs.append({"dialog_id": did, "turns": turns, "org": "가상구청"})
        if len(anchors) < 100:
            anchors.append({"id": did, "satisfied": int(rng.random() < (0.25 if poor else 0.8))})
    for name, rows in (("fake_logs_document.jsonl", docs), ("fake_logs_conversation.jsonl", convs), ("anchors_100.jsonl", anchors)):
        (HERE / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(len(docs), "docs,", len(convs), "conversations,", len(anchors), "anchors")


if __name__ == "__main__":
    main()
