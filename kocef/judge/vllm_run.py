"""vLLM 일괄 추론 (온프레미스). 판정·생성 공용.

입력 JSONL: {"id": ..., "messages": [{"role","content"}...]}  (또는 "prompt": 문자열)
출력 JSONL: {"id", "text", "n_out_tokens", "finish_reason"}
LoRA 어댑터를 주면 베이스 1벌 위에 어댑터를 전환해 쓴다(--lora name=path, 레코드의 "lora" 필드로 선택).

예) python -m kocef.judge.vllm_run --model Qwen/Qwen3.5-9B --inp in.jsonl --out out.jsonl --think off
"""
from __future__ import annotations

import argparse
import json
import os
import time

MODEL_ALIASES = {
    "qwen3.5-9b": "Qwen/Qwen3.5-9B", "gemma-4-12b": "google/gemma-4-12B-it", "phi-4-reasoning": "microsoft/Phi-4-reasoning",
    "gemma-4-31b": "google/gemma-4-31B-it", "qwen3-32b": "Qwen/Qwen3-32B",
}


def family(model: str) -> str:
    m = model.lower()
    if "phi-4" in m:
        return "phi"
    if "gemma" in m:
        return "gemma"
    return "qwen"


def render(tok, msgs, fam, think: str):
    if fam == "phi":
        # Phi-4-reasoning 템플릿은 자체 시스템 프롬프트를 강제하고 system 역할을 버린다 → 사용자 메시지 앞에 붙인다.
        sys_txt = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        msgs = [{"role": "user", "content": (sys_txt + "\n\n" if sys_txt else "") +
                 "\n".join(m["content"] for m in msgs if m["role"] == "user")}] + \
               [m for m in msgs if m["role"] == "assistant"]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    kw = {}
    if think in ("on", "off"):
        kw["enable_thinking"] = think == "on"
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--think", default="off", choices=["on", "off", "native"])
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--lora", action="append", default=[], help="name=path (여러 번)")
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--max-num-seqs", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from kocef.common import resolve_model
    model = resolve_model(MODEL_ALIASES.get(args.model, args.model))
    fam = family(model)
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    tok = AutoTokenizer.from_pretrained(model)
    prompts = [r["prompt"] if "prompt" in r else render(tok, r["messages"], fam, args.think) for r in rows]
    kw = dict(model=model, dtype="bfloat16", seed=args.seed, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enable_prefix_caching=True)
    if args.kv_cache_dtype != "auto":
        kw["kv_cache_dtype"] = args.kv_cache_dtype
    if args.max_num_seqs:
        kw["max_num_seqs"] = args.max_num_seqs
    if fam in ("qwen", "gemma") and ("3.5" in model or "gemma-4" in model.lower() or "3.8" in model):
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0} if fam == "qwen" else {"image": 0, "audio": 0}
    loras = {}
    if args.lora:
        from vllm.lora.request import LoRARequest

        from kocef.judge.adapters import ensure_vllm_compatible
        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=max(1, len(args.lora)))
        for i, spec in enumerate(args.lora, 1):
            name, path = spec.split("=", 1)
            # 가중치 이름이 vLLM 모델 구조와 다르면 vLLM은 어댑터를 경고 없이 버린다 → 실행 전에 맞춘다
            loras[name] = LoRARequest(name, i, ensure_vllm_compatible(path, model))
    llm = LLM(**kw)
    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, n=args.n,
                        seed=args.seed)
    t0 = time.time()
    # 중간 저장·재개: 청크마다 <out>.partial에 덧붙이고, 다시 실행하면 끝난 id는 건너뛴다. 끝나면 <out>으로 이름을 바꾼다.
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    part = args.out + ".partial"
    done = set()
    if os.path.exists(part):
        for l in open(part, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    # (어댑터, 온도, 시드)별로 묶어 생성한다. 레코드에 "lora"·"temperature"·"seed"가 있으면 그 값을 쓴다.
    groups = {}
    for i, r in enumerate(rows):
        if r["id"] in done:
            continue
        key = (r.get("lora") if r.get("lora") in loras else None, float(r.get("temperature", args.temperature)),
               int(r.get("seed", args.seed)))
        groups.setdefault(key, []).append(i)
    n_tok, CH = 0, 4000
    with open(part, "a", encoding="utf-8") as f:
        for (name, temp, seed), idx in groups.items():
            spg = SamplingParams(temperature=temp, top_p=args.top_p if temp > 0 else 1.0, max_tokens=args.max_tokens, n=args.n,
                                 seed=seed)
            for c0 in range(0, len(idx), CH):
                chunk = idx[c0:c0 + CH]
                res = llm.generate([prompts[i] for i in chunk], spg, lora_request=loras.get(name) if name else None)
                for i, o in zip(chunk, res):
                    n_tok += sum(len(c.token_ids) for c in o.outputs)
                    rec = {"id": rows[i]["id"], "text": o.outputs[0].text, "n_out_tokens": len(o.outputs[0].token_ids),
                           "finish_reason": o.outputs[0].finish_reason, "n_prompt_tokens": len(o.prompt_token_ids)}
                    if args.n > 1:
                        rec["texts"] = [c.text for c in o.outputs]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    dt = time.time() - t0
    os.replace(part, args.out)
    meta = {"model": model, "think": args.think, "n": len(rows), "seconds": round(dt, 1),
            "out_tokens": n_tok, "tok_per_s": round(n_tok / max(dt, 1e-6), 1), "max_tokens": args.max_tokens,
            "temperature": args.temperature, "lora": list(loras)}
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
