"""AI-Hub 「민간·공공 민원 상담」 원본 읽기 (읽기 전용, zip 직접 읽기).

원본 구조 (두 데이터셋 동일)
  Training/01.원천데이터/TS_<도메인>.zip           원천 대화
  Training/02.라벨링데이터/TL_<도메인>_{분류|요약|질의응답}.zip
  Validation/01.원천데이터/VS_<도메인>.zip
  Validation/02.라벨링데이터/VL_<도메인>_{분류|요약|질의응답}.zip
JSON은 utf-8-sig. 레코드는 source_id로 원천↔라벨이 조인된다(전수 확인: 20,165 대화 100% 조인).
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict

from ..common import find_zip

SPLITS = [("Training", "TS", "TL"), ("Validation", "VS", "VL")]
TASKS = ["분류", "요약", "질의응답"]
SPK = re.compile(r"^\s*(고객|손님|상담사|상담원)\s*[:：]\s*")


def iter_zip_records(zip_name: str):
    with zipfile.ZipFile(find_zip(zip_name)) as z:
        for nm in sorted(z.namelist()):
            if not nm.endswith(".json"):
                continue
            data = json.loads(z.read(nm).decode("utf-8-sig"))
            for r in (data if isinstance(data, list) else [data]):
                yield r


def load_domain(domain: str) -> dict:
    """도메인 하나를 읽어 {(orig_split, source_id): record} 를 돌려준다.
    record = 원천 필드 + labels{분류: {task_category: output}, 요약: [...], 질의응답: [...]}"""
    recs = {}
    for split, sp, lp in SPLITS:
        for r in iter_zip_records(f"{sp}_{domain}.zip"):
            key = (split, str(r["source_id"]))
            r = dict(r)
            r["_split"] = split
            r["labels"] = {"분류": {}, "요약": [], "질의응답": []}
            recs[key] = r
        for task in TASKS:
            for r in iter_zip_records(f"{lp}_{domain}_{task}.zip"):
                key = (split, str(r["source_id"]))
                if key not in recs:
                    continue
                for ins in r.get("instructions", []):
                    for x in ins.get("data", []):
                        cat = (x.get("task_category") or "").strip()
                        out = (x.get("output") or "").strip()
                        if task == "분류":
                            recs[key]["labels"]["분류"][cat] = out
                        else:
                            recs[key]["labels"][task].append({
                                "task_category": cat,
                                "instruction": (x.get("instruction") or "").strip(),
                                "output": out,
                            })
    return recs


def parse_dialog(content: str):
    """대화형 원문을 발화 목록으로 나눈다(화자 표기 통일: 손님→고객, 상담원→상담사).
    빈 줄이 아닌 연속 줄은 직전 발화에 붙인다."""
    utts = []
    for line in (content or "").replace("_x000D_", "").replace("\r", "").split("\n"):
        m = SPK.match(line)
        if m:
            role = "고객" if m.group(1) in ("고객", "손님") else "상담사"
            utts.append({"spk": role, "text": line[m.end():].strip()})
        elif line.strip():
            if utts:
                utts[-1]["text"] += "\n" + line.strip()
            else:
                utts.append({"spk": "기타", "text": line.strip()})
    return utts


def merge_turns(utts):
    """같은 화자의 연속 발화를 한 턴으로 합친다. 각 턴에 원래 발화 위치(utt_idx)를 남긴다."""
    turns = []
    for i, u in enumerate(utts):
        if turns and turns[-1]["spk"] == u["spk"]:
            turns[-1]["text"] = (turns[-1]["text"] + " " + u["text"]).strip()
            turns[-1]["utt_idx"].append(i)
        else:
            turns.append({"spk": u["spk"], "text": u["text"], "utt_idx": [i]})
    return turns


def parse_doc(content: str):
    """문서형 원문(제목 : / Q : / A :)을 나눈다. 형식이 맞지 않으면 None."""
    c = (content or "").replace("_x000D_", "").replace("\r", "")
    m_a = re.search(r"(?:^|\n)\s*A\s*[:：]", c)
    m_q = re.search(r"(?:^|\n)\s*Q\s*[:：]", c)
    m_t = re.search(r"(?:^|\n)\s*제목\s*[:：]\s*([^\n]*)", c)
    if not (m_a and m_q) or m_q.end() > m_a.start():
        return None
    q = c[m_q.end():m_a.start()].strip()
    a = c[m_a.end():].strip()
    if not q or not a:
        return None
    return {"title": m_t.group(1).strip() if m_t else "", "q": q, "a": a, "a_offset": m_a.end()}
