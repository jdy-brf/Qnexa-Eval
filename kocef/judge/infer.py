"""판정 실행 — 베이스 1벌 + 양식별 어댑터(adapter_conv / adapter_doc)를 vLLM으로 올려 4차원 JSON을 낸다.

라이브러리 사용:
    from kocef.judge.infer import Judge
    j = Judge(base="Qwen/Qwen3.5-9B", adapters={"대화형": ".../adapter_conv", "문서형": ".../adapter_doc"})
    out = j.score([{"modality": "문서형", "question": "...", "response": "..."}, ...])
근거성: 문서형은 법령 저장소(있으면)로 근거 묶음을 만든다. 저장소가 없으면(오프라인) 근거성은 「판정 불가」.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ..common import read_jsonl, write_jsonl
from .prompt import aggregate, build_user_prompt, messages, parse_output

ADAPTER_NAME = {"대화형": "conv", "문서형": "doc"}


def record_to_messages(rec, grounder=None):
    """rec: {modality, response, (context|turns, turn_index) | (question, title, response_raw)}"""
    if rec["modality"] == "대화형":
        if "turns" in rec:
            ti = rec.get("turn_index", len(rec["turns"]))
            prev = rec["turns"][:ti][-14:]
            ctx = "\n".join(f"{t.get('spk') or t.get('speaker')}: {t['text']}" for t in prev)
            after = "\n".join(f"{t.get('spk') or t.get('speaker')}: {t['text']}" for t in rec["turns"][ti + 1: ti + 3])
        else:
            ctx, after = rec.get("context", ""), rec.get("after", "")
        return messages(build_user_prompt("대화형", rec["response"], context=ctx, after=after)), {}
    ev, hints, cites = ([], ["오프라인 모드 — 법령 저장소 없음: 근거성은 판정불가"], [])
    if grounder is not None:
        ev, hints, cites = grounder.bundle(rec.get("response_raw") or rec["response"], rec.get("question", ""), rec.get("title", ""))
    up = build_user_prompt("문서형", rec["response"], question=rec.get("question", ""), title=rec.get("title", ""),
                           evidence=ev, citations_hint=hints)
    return messages(up), {"cites": [{k: c.get(k) for k in ("law_name", "law_name_raw", "jo", "jo_branch", "cite_status", "name_absent")} for c in cites]}


def enforce_rules(label, meta, offline):
    """규칙으로 확정하는 것: 오프라인이면 문서형 근거성 판정불가 / 인용 검사기가 nonexistent·repealed를 찾거나
    현행 법령 목록에 없는 법령명(name_absent, D-24)을 찾으면 근거성 상한 1. 날조 인용은 모델이 아니라 조회로 잡는다."""
    if label is None:
        return None
    if offline and "근거성" in label:
        label["근거성"] = {"status": "판정불가", "score": None, "span": []}
    cites = meta.get("cites", [])
    if label["근거성"]["status"] == "score":
        if any(c.get("cite_status") in ("nonexistent", "repealed") for c in cites):
            label["근거성"]["score"] = 1
            label["근거성"]["rule"] = "인용 검사기: 없는/삭제된 조문 인용"
        elif any(c.get("cite_status") == "unresolved" and c.get("name_absent") for c in cites):
            label["근거성"]["score"] = 1
            label["근거성"]["rule"] = "인용 검사기: 현행 법령 목록에 없는 법령명 인용"
    return label


def run_batch(recs, base, adapters, out_path, grounder=None, py=sys.executable, offline=False, extra=()):
    """recs → vLLM 하위 프로세스로 일괄 판정 → [{id, label, aggregate, meta}]"""
    reqs, metas = [], {}
    for i, r in enumerate(recs):
        msgs, meta = record_to_messages(r, grounder)
        rid = r.get("id", str(i))
        reqs.append({"id": rid, "messages": msgs, "lora": ADAPTER_NAME[r["modality"]] if adapters else None})
        metas[rid] = meta
    tmp = Path(tempfile.mkdtemp()) / "in.jsonl"
    write_jsonl(tmp, reqs)
    cmd = [py, "-m", "kocef.judge.vllm_run", "--model", base, "--inp", str(tmp), "--out", str(out_path) + ".raw",
           "--think", "off", "--max-tokens", "600", "--max-model-len", "12288", *extra]
    from .adapters import resolve_adapter
    for m, p in (adapters or {}).items():
        cmd += ["--lora", f"{ADAPTER_NAME[m]}={resolve_adapter(str(p))}"]
    subprocess.run(cmd, check=True)
    res = []
    for o in read_jsonl(str(out_path) + ".raw"):
        lab = enforce_rules(parse_output(o["text"]), metas[o["id"]], offline)
        res.append({"id": o["id"], "label": lab, "aggregate": aggregate(lab) if lab else None, "meta": metas[o["id"]],
                    "valid_json": lab is not None})
    write_jsonl(out_path, res)
    return res


class Judge:
    """프로세스 안에서 vLLM을 올려 쓰는 판정기(작은 일괄·대화형 사용)."""

    def __init__(self, base, adapters=None, grounder=None, gpu_mem=0.85, max_model_len=12288):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        self.tok = AutoTokenizer.from_pretrained(base)
        kw = dict(model=base, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=max_model_len)
        if "3.5" in base or "gemma-4" in base.lower():
            kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        self.lora = {}
        if adapters:
            kw.update(enable_lora=True, max_lora_rank=64, max_loras=2)
            from .adapters import ensure_vllm_compatible, resolve_adapter
            for i, (m, p) in enumerate(adapters.items(), 1):
                # HF 하위폴더 지정 허용 · 가중치 이름이 vLLM 구조와 다르면 맞춘다(안 맞으면 vLLM이 경고 없이 버린다)
                self.lora[m] = LoRARequest(ADAPTER_NAME[m], i, ensure_vllm_compatible(resolve_adapter(str(p)), base))
        self.llm = LLM(**kw)
        self.g = grounder

    def score(self, recs):
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=600)
        out = []
        for mod in ("대화형", "문서형"):
            idx = [i for i, r in enumerate(recs) if r["modality"] == mod]
            if not idx:
                continue
            ms = [record_to_messages(recs[i], self.g) for i in idx]
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m, _ in ms]
            gens = self.llm.generate(prompts, sp, lora_request=self.lora.get(mod))
            for i, (m, meta), g in zip(idx, ms, gens):
                lab = enforce_rules(parse_output(g.outputs[0].text), meta, self.g is None)
                out.append((i, {"label": lab, "aggregate": aggregate(lab) if lab else None, "meta": meta}))
        return [x for _, x in sorted(out, key=lambda t: t[0])]
