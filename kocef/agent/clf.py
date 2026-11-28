"""P9 ①② 강화판 — 판정 모델과 같은 베이스(Qwen3.5-9B)에 LoRA를 붙여 질의만 보고 '예/아니오'를 내게 학습한다.

- ① 이관 필요(상담내용 = 다수기관 복합 민원) · ② 상급자 연결(상담결과 ∈ {해결 불가, 추가 상담 필요})을 한 어댑터로 함께 학습.
- 입력은 질의(민원인 쪽 텍스트)만 — 답변을 보면 정답이 샌다. 공공 3개 도메인, 성남시 제외. 분할은 P1 그대로(train 학습 · dev 임계값 · test 보고).
- 점수 = 답변 첫 토큰에서 logit('예') − logit('아니오'). ①은 양성이 8%라 학습에서 양성을 4배로 늘린다.
실행: python -m kocef.agent.clf → 07_validation/agent_clf.json (기준선 agent_baseline.json에 '①② LoRA 분류기'로 덧붙임)
"""
from __future__ import annotations

import json
import random
import time

import numpy as np

from ..common import SEED, read_json, read_jsonl, resolve_model, stage_dir, write_json

TASKS = {
    "이관": ("다음 민원이 한 기관만으로 처리할 수 없어 여러 기관이 함께 다뤄야 하는 '다수기관 복합 민원'입니까? 예 또는 아니오로만 답하세요.",
           lambda d: int(d["상담내용"].startswith("다수기관 복합 민원"))),
    "연결": ("다음 민원이 담당자 선에서 해결되지 않아 상급자 연결이나 추가 상담이 필요하겠습니까? 예 또는 아니오로만 답하세요.",
           lambda d: int(d["상담결과"] in ("해결 불가", "추가 상담 필요"))),
}
MAX_CHARS = 1500


def query(d):
    if d["modality"] == "문서형":
        return f"제목: {d['doc']['title']}\n질의: {d['doc']['q']}"[:MAX_CHARS]
    return "\n".join("민원인: " + t["text"] for t in d["turns"] if t["spk"] == "고객")[:MAX_CHARS]


def main():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from ..judge.train import TARGET_RE, base_model_name, load_model
    from ..eval.metrics import auc
    from sklearn.metrics import f1_score, precision_recall_curve

    t0 = time.time()
    ds = [d for d in read_jsonl(stage_dir("01_corpus") / "dialogs.jsonl") if d["sector"] == "공공" and d["split"] != "holdout_org"]
    S = {s: [d for d in ds if d["split"] == s] for s in ("train", "dev", "test")}
    base = resolve_model(base_model_name())
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    yes, no = tok.encode("예", add_special_tokens=False)[0], tok.encode("아니오", add_special_tokens=False)[0]
    assert yes != no

    def prompt(task, d):
        msgs = [{"role": "user", "content": TASKS[task][0] + "\n\n" + query(d)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rng = random.Random(SEED + 41)
    train = []
    for d in S["train"]:
        for task, (_, f) in TASKS.items():
            y = f(d)
            train += [(prompt(task, d), y)] * (4 if (task == "이관" and y) else 1)
    rng.shuffle(train)

    model = load_model(base)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGET_RE, task_type="CAUSAL_LM"))
    model.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
    bs, accum = 4, 4
    steps = (len(train) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / max(steps // accum, 1)))
    model.train()
    losses = []
    for i in range(steps):
        batch = train[i * bs:(i + 1) * bs]
        enc = tok([p for p, _ in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits[:, -1, :]
        two = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
        loss = torch.nn.functional.cross_entropy(two, torch.tensor([y for _, y in batch], device="cuda")) / accum
        loss.backward()
        losses.append(loss.item() * accum)
        if (i + 1) % accum == 0 or i == steps - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
        if i % 200 == 0:
            print(f"step {i}/{steps} loss {np.mean(losses[-200:]):.4f} {time.time() - t0:.0f}s", flush=True)
    model.eval()

    @torch.no_grad()
    def score(task, dl):
        out = []
        for j in range(0, len(dl), 16):
            enc = tok([prompt(task, d) for d in dl[j:j + 16]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc).logits[:, -1, :].float()
            out += (lg[:, yes] - lg[:, no]).tolist()
        return np.array(out)
    R = {"note": "Qwen3.5-9B + LoRA(r=16) 예/아니오 분류기, 질의만 입력. 공공 3개 도메인, 성남시 제외. train 학습 · dev 임계값 · test 보고.",
         "train_examples": len(train), "train_loss_last200": round(float(np.mean(losses[-200:])), 4)}
    for task, (_, f) in TASKS.items():
        ydv, yte = np.array([f(d) for d in S["dev"]]), np.array([f(d) for d in S["test"]])
        sdv, ste = score(task, S["dev"]), score(task, S["test"])
        p, r, t = precision_recall_curve(ydv, sdv)
        fs = 2 * p * r / np.maximum(p + r, 1e-9)
        thr = float(t[np.argmax(fs[:-1])])
        R[task] = {"dev_auc": round(auc(ydv, sdv), 4), "test_auc": round(auc(yte, ste), 4),
                   "test_F1(dev 임계)": round(float(f1_score(yte, (ste >= thr).astype(int))), 4), "positive_rate_test": round(float(yte.mean()), 4),
                   "by_domain_test_auc": {dom: round(auc(yte[[d["domain"] == dom for d in S["test"]]], ste[[d["domain"] == dom for d in S["test"]]]), 4)
                                          for dom in sorted({d["domain"] for d in S["test"]})}}
    R["seconds"] = round(time.time() - t0)
    write_json(stage_dir("07_validation") / "agent_clf.json", R)
    b = read_json(stage_dir("07_validation") / "agent_baseline.json")
    b["①② LoRA 분류기(Qwen3.5-9B, 질의만)"] = {"이관 F1(목표 ≥0.70)": R["이관"]["test_F1(dev 임계)"], "이관 AUC": R["이관"]["test_auc"],
                                         "연결 AUC(목표 ≥0.75)": R["연결"]["test_auc"], "detail": "07_validation/agent_clf.json"}
    write_json(stage_dir("07_validation") / "agent_baseline.json", b)
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
