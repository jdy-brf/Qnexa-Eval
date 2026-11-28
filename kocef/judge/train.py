"""P5.1 — 판정 모델 학습: 베이스 1개(bf16 고정) + 양식별 LoRA 어댑터(adapter_conv / adapter_doc).

1단계 SFT(루브릭 요약 + 맥락 + 응답 → 4차원 JSON) → 2단계 DPO(P4 쌍으로 차원 판별).
학습은 항상 기본 LoRA(QLoRA 사용 안 함). 대상: 언어 모델의 어텐션·MLP 선형층 전부(비전 인코더 제외).
DPO 기준 모델: SFT 어댑터의 사본("ref" 어댑터) — 베이스는 한 벌만 올린다(D-12).

예) python -m kocef.judge.train --modality 대화형 --out ../05_judge/adapter_conv
    python -m kocef.judge.train --modality 문서형 --out ../05_judge/adapter_doc
    python -m kocef.judge.train --modality 대화형 --exclude-domain 하나카드 --no-dpo --max-sft 3000 --out ../05_judge/lodo/하나카드
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from ..common import SEED, stage_dir, write_json

TARGET_RE = (r"^(?!.*(?:visual|vision|audio|mtp)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
             r"in_proj_qkv|in_proj_z|out_proj|qkv_proj|gate_up_proj|dense)$")


def base_model_name():
    sel = json.load(open(stage_dir("05_judge/p50") / "selection.json", encoding="utf-8"))
    return sel["base_model"]


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    try:
        m = AutoModelForCausalLM.from_pretrained(name, **kw)
    except Exception:
        m = AutoModelForImageTextToText.from_pretrained(name, **kw)
    m.config.use_cache = False
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=["대화형", "문서형"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--exclude-domain", action="append", default=[])
    ap.add_argument("--max-sft", type=int, default=0)
    ap.add_argument("--max-dpo", type=int, default=3000)
    ap.add_argument("--no-dpo", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dpo-lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    from .data import build_datasets

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from ..common import resolve_model
    base_id = args.base or base_model_name()
    base = resolve_model(base_id)
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    sft, dpo, stats = build_datasets(args.modality, max_sft=args.max_sft or None, max_dpo=args.max_dpo,
                                     exclude_domains=tuple(args.exclude_domain), tokenizer=tok)
    eos = tok.eos_token or ""
    # Qwen 계열은 <|im_end|>로 턴이 끝난다 — 완성 뒤에 붙여 생성 종료를 학습시킨다.
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else ("<turn|>" if "<turn|>" in tok.get_vocab() else eos)
    for x in sft:
        x["completion"] = x["completion"] + end
    for x in dpo:
        x["chosen"] += end
        x["rejected"] += end
    # 길이 초과 예시는 버린다(잘리면 완성 JSON이 손상된다)
    L = lambda x: len(tok(x, add_special_tokens=False)["input_ids"])
    n0, m0 = len(sft), len(dpo)
    sft = [x for x in sft if L(x["prompt"]) + L(x["completion"]) <= args.max_length]
    dpo = [x for x in dpo if L(x["prompt"]) + max(L(x["chosen"]), L(x["rejected"])) <= args.max_length]
    stats["dropped_too_long"] = {"sft": n0 - len(sft), "dpo": m0 - len(dpo)}
    stats["build_seconds"] = round(time.time() - t0, 1)
    print("data", json.dumps(stats, ensure_ascii=False), flush=True)
    write_json(out / "data_stats.json", stats)

    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=TARGET_RE, task_type="CAUSAL_LM")
    model = load_model(base)
    sft_ds = Dataset.from_list([{"prompt": x["prompt"], "completion": x["completion"]} for x in sft])
    cfg = SFTConfig(output_dir=str(out / "sft_ckpt"), num_train_epochs=args.epochs, learning_rate=args.lr,
                    per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
                    lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * len(sft) / (args.bs * args.grad_accum))),
                    logging_steps=10, save_strategy="no", report_to=[],
                    bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                    max_length=args.max_length, completion_only_loss=True, seed=SEED, dataloader_num_workers=2)
    tr = SFTTrainer(model=model, args=cfg, train_dataset=sft_ds, processing_class=tok, peft_config=lora)
    tr.model.print_trainable_parameters()
    res = tr.train()
    sft_dir = out / "sft_adapter"
    tr.model.save_pretrained(str(sft_dir))
    tok.save_pretrained(str(sft_dir))
    log = {"base": base_id, "base_path": base, "modality": args.modality, "exclude": args.exclude_domain, "sft": res.metrics,
           "lora": {"r": args.rank, "alpha": 2 * args.rank, "target_modules": TARGET_RE}, "data": stats}
    write_json(out / "train_log.json", log)
    final_dir = sft_dir
    if not args.no_dpo and dpo:
        model = tr.model  # SFT 어댑터("default")가 붙은 PeftModel — 그대로 이어서 DPO
        assert isinstance(model, PeftModel)
        del tr
        torch.cuda.empty_cache()
        dcfg = DPOConfig(output_dir=str(out / "dpo_ckpt"), num_train_epochs=1, learning_rate=args.dpo_lr,
                         per_device_train_batch_size=max(1, args.bs // 2), gradient_accumulation_steps=args.grad_accum * 2,
                         lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * len(dpo) / (max(1, args.bs // 2) * args.grad_accum * 2))),
                         logging_steps=10, save_strategy="no", report_to=[],
                         bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                         max_length=args.max_length, beta=0.1, seed=SEED)
        dpo_ds = Dataset.from_list([{"prompt": x["prompt"], "chosen": x["chosen"], "rejected": x["rejected"]} for x in dpo])
        dt = DPOTrainer(model=model, ref_model=None, args=dcfg, train_dataset=dpo_ds, processing_class=tok)
        r2 = dt.train()
        final_dir = out / "dpo_adapter"
        dt.model.save_pretrained(str(final_dir), selected_adapters=["default"])
        tok.save_pretrained(str(final_dir))
        log["dpo"] = r2.metrics
    # 최종 어댑터 위치를 고정 이름으로
    link = out / "final"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(final_dir.name if final_dir.parent == out else str(final_dir), link)
    log["final_adapter"] = str(final_dir)
    log["seconds"] = round(time.time() - t0, 1)
    write_json(out / "train_log.json", log)
    print("done", json.dumps({k: v for k, v in log.items() if k in ("final_adapter", "seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
