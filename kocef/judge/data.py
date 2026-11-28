"""P5.1 — 판정 모델 학습 데이터 구성 (SFT · DPO).

SFT 목표(D-09): 교사 판정(은라벨) — 좋은 쪽·나쁜 쪽 모두. 규칙으로 덮어쓰는 것:
  - 엘지유플러스 금액 마스킹(<CHARGE>) 턴: 정확도 = 판정불가 (계획서 표 7)
  - 근거 원문을 일부러 뺀 문서형 사례: 근거성 = 판정불가 (기억 속 법률 지식으로 판정하지 않도록)
DPO(차원을 나눠 가려내는 힘): 같은 입력에 대해
  - 나쁜 응답 입력: chosen = 나쁜 쪽 판정, rejected = 망가뜨린 차원을 좋은 쪽 점수로 되돌린 판정(결함을 놓침)
  - 좋은 응답 입력: chosen = 좋은 쪽 판정, rejected = 망가뜨린 차원을 나쁜 쪽 점수로 바꾼 판정(헛경보)
입력은 학습·실사용이 같다(같은 근거 묶음 절차, 같은 루브릭 요약).
"""
from __future__ import annotations

import collections
import copy
import random

from ..common import SEED, read_jsonl, stage_dir
from .prompt import build_user_prompt, conv_context, messages, to_json


def judge_content_from_teacher(content: str) -> str:
    """교사 요청의 사용자 메시지에서 '평가자 참고 자료' 블록만 빼면 판정 모델 입력과 글자 단위로 같다."""
    i = content.find("\n[평가자 참고 자료")
    j = content.find("[출력 형식]")
    return content[:i] + content[j:] if i >= 0 and j > i else content


def load_teacher_inputs(modality):
    """rkey(unit_id, response) → 판정 입력 messages (교사 채점 때 만든 근거 묶음을 그대로 재사용)."""
    out = {}
    w = stage_dir("04_counterfactual/work")
    for p in (w / "teacher_requests.jsonl", w / "r2_teacher_requests.jsonl"):  # 1차 + 보강 라운드(D-19)
        if p.exists():
            out.update(_load_inputs(p, modality))
    return out


def _load_inputs(p, modality):
    out = {}
    for r in read_jsonl(p):
        if r["id"].startswith("iso|"):
            continue
        m = r["messages"]
        if (modality == "문서형") != ("[양식] 문서형" in m[1]["content"]):
            continue
        out[r["id"]] = [m[0], {"role": "user", "content": judge_content_from_teacher(m[1]["content"])}]
    return out


class InputBuilder:
    def __init__(self, dialogs, grounder, cache=None):
        self.dialogs = dialogs
        self.g = grounder
        self.cache = cache or {}

    def build(self, u, response, raw=None, drop_cited=False):
        if not drop_cited:
            from ..counterfactual.build import rkey
            hit = self.cache.get(rkey(u["unit_id"], response))
            if hit is not None:
                return hit, {}
        if u["modality"] == "대화형":
            ctx, after = conv_context(self.dialogs[u["dialog_id"]], u["turn_index"])
            return messages(build_user_prompt("대화형", response, context=ctx, after=after)), {}
        ev, hints, cites = self.g.bundle(raw if raw is not None else response, u["question"], u.get("title", ""))
        if drop_cited:
            ev = [e for e in ev if not e["cited"]]
            hints = [h.replace("저장소에 있음", "원문을 받지 못함") for h in hints]
        up = build_user_prompt("문서형", response, question=u["question"], title=u.get("title", ""), evidence=ev, citations_hint=hints)
        return messages(up), {"n_cited_ev": sum(e["cited"] for e in ev)}


def apply_rules(label, u, response):
    lab = copy.deepcopy(label)
    if u["domain"] == "엘지유플러스" and u.get("has_charge_mask") and response == u["response"]:
        lab["정확도"] = {"status": "판정불가", "score": None, "span": []}
    if u["modality"] == "문서형":
        lab["일관성"] = {"status": "해당없음", "score": None, "span": []}
    return lab


def swap_dims(src, dst_from, dims):
    out = copy.deepcopy(src)
    for d in dims:
        out[d] = copy.deepcopy(dst_from[d])
    return out


def build_datasets(modality, max_sft=None, max_dpo=None, seed=SEED, splits=("train",), exclude_domains=(), tokenizer=None,
                   think_off=True):
    """modality 어댑터용 SFT·DPO 레코드 목록. tokenizer가 있으면 채팅 템플릿으로 prompt 문자열을 만든다."""
    from ..grounding.bundle import Grounder
    rng = random.Random(seed)
    c = stage_dir("01_corpus")
    units = {u["unit_id"]: u for u in read_jsonl(c / "units.jsonl") if u["modality"] == modality and u["split"] in splits
             and u["domain"] not in exclude_domains}
    dialogs = {d["dialog_id"]: d for d in read_jsonl(c / "dialogs.jsonl") if d["modality"] == modality and d["split"] in splits}
    labels = {x["key"]: x["label"] for x in read_jsonl(stage_dir("04_counterfactual") / "labels.jsonl")}
    pairs = [p for p in read_jsonl(stage_dir("04_counterfactual") / "pairs.jsonl")
             if p["modality"] == modality and p["split"] in splits and p["domain"] not in exclude_domains]
    ib = InputBuilder(dialogs, Grounder() if modality == "문서형" else None, cache=load_teacher_inputs(modality))

    def render(msgs):
        if tokenizer is None:
            return msgs
        kw = {"enable_thinking": False} if think_off else {}
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    sft, dpo, seen = [], [], set()
    rng.shuffle(pairs)
    for p in pairs:
        u = units[p["unit_id"]]
        lg, lb = labels.get(p["label_good"]), labels.get(p["label_bad"])
        if not lg or not lb:
            continue
        lg, lb = apply_rules(lg, u, u["response"]), apply_rules(lb, u, p["response_bad"])
        exp = [d for d in p["perturbation"]["expected_dims"] if not (d == "일관성" and modality == "문서형")]
        mg, _ = ib.build(u, u["response"], raw=u["response_raw"])
        mb, _ = ib.build(u, p["response_bad"])
        pg, pb = render(mg), render(mb)
        if p["unit_id"] not in seen:
            seen.add(p["unit_id"])
            sft.append({"prompt": pg, "completion": to_json(lg), "unit_id": u["unit_id"], "kind": "good", "domain": u["domain"]})
        sft.append({"prompt": pb, "completion": to_json(lb), "unit_id": u["unit_id"], "kind": "bad:" + p["perturbation"]["type"],
                    "domain": u["domain"]})
        dpo.append({"prompt": pb, "chosen": to_json(lb), "rejected": to_json(swap_dims(lb, lg, exp)), "dimension": p["dimension"],
                    "side": "bad", "domain": u["domain"]})
        dpo.append({"prompt": pg, "chosen": to_json(lg), "rejected": to_json(swap_dims(lg, lb, exp)), "dimension": p["dimension"],
                    "side": "good", "domain": u["domain"]})
    # 판정불가 학습 — 문서형: 인용 조문 원문을 일부러 뺀 묶음
    if modality == "문서형":
        cand = [x for x in sft if x["kind"] == "good"]
        rng.shuffle(cand)
        n_add = 0
        for x in cand:
            u = units[x["unit_id"]]
            msgs, meta = ib.build(u, u["response"], raw=u["response_raw"], drop_cited=True)
            key_lab = None
            for p in pairs:
                if p["unit_id"] == u["unit_id"]:
                    key_lab = labels.get(p["label_good"])
                    break
            if not key_lab or key_lab["근거성"]["status"] != "score":
                continue
            lab = apply_rules(key_lab, u, u["response"])
            lab["근거성"] = {"status": "판정불가", "score": None, "span": []}
            lab["citations"] = [dict(c, verdict="판정 불가") for c in lab.get("citations", [])]
            sft.append({"prompt": render(msgs), "completion": to_json(lab), "unit_id": u["unit_id"], "kind": "unavailable_evidence",
                        "domain": u["domain"]})
            n_add += 1
            if n_add >= max(200, len(cand) // 8):
                break
    # 판정불가 학습 — 엘지유플러스 금액 마스킹 턴은 apply_rules가 처리(좋은 쪽)
    rng.shuffle(sft)
    rng.shuffle(dpo)
    if max_sft:
        sft = sft[:max_sft]
    if max_dpo:
        dpo = dpo[:max_dpo]
    stats = {"sft": len(sft), "dpo": len(dpo), "sft_kinds": dict(collections.Counter(x["kind"].split(":")[0] for x in sft)),
             "sft_domains": dict(collections.Counter(x["domain"] for x in sft))}
    return sft, dpo, stats
