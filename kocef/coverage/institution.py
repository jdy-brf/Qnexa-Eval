"""기관용 커버리지 진단 — `kocef diagnose`.

참조 통계(coverage/reference/)는 판정 모델 학습 분포에서 만든 것이다(원문 문장은 들어 있지 않다):
  {conv|doc}_centroid.npy, stats.json(분포 내 거리 평균·표준편차, 길이 표본, 흔들림 기준값), vocab_{conv|doc}.txt.gz, train_laws.json
기관 로그만 있으면 라벨 없이 차원별 {사용 가능 | 주의 | 사용 불가}를 낸다. 판정 안정성은 GPU·판정 모델이 있을 때만 잰다.
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import numpy as np

from ..common import CODE_ROOT, SEED, read_json, read_jsonl, write_json
from .diagnose import WORD, Embedder, detect_modality, ks_length, load_policy, verdict

REF_DIR = CODE_ROOT / "coverage" / "reference"
KEY = {"대화형": "conv", "문서형": "doc"}


def build_reference(out_dir=REF_DIR, n_train=4000, n_ref=800):
    """(개발자용) 학습 분포 참조 통계를 만든다 — P8에서 한 번 실행."""
    from ..common import CONV_DOMAINS, DOC_DOMAINS, stage_dir
    rng = random.Random(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    units = [u for u in read_jsonl(stage_dir("01_corpus") / "units.jsonl") if u["eligible"] and u["split"] in ("train", "dev")]
    emb = Embedder()
    stats = {"embedder": emb.kind}
    res7 = read_json(stage_dir("07_validation") / "results.json") if (stage_dir("07_validation") / "results.json").exists() else {}
    for mod in ("대화형", "문서형"):
        tr = [u for u in units if u["modality"] == mod and u["split"] == "train"]
        ref = [u for u in units if u["modality"] == mod and u["split"] == "dev"]
        rng.shuffle(tr)
        rng.shuffle(ref)
        if emb.m is None:
            emb.fit_fallback([u["response"] for u in tr[:n_train]])
        Et = emb.encode([u["response"][:1500] for u in tr[:n_train]])
        c = Et.mean(axis=0)
        c = c / np.linalg.norm(c)
        Er = emb.encode([u["response"][:1500] for u in ref[:n_ref]])
        d = 1 - Er @ c
        np.save(out / f"{KEY[mod]}_centroid.npy", c.astype(np.float32))
        from collections import Counter
        cnt = Counter(w for u in tr for w in WORD.findall(u["response"]))
        with gzip.open(out / f"vocab_{KEY[mod]}.txt.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(w for w, n in cnt.items() if n >= 3))
        vocab = {w for w, n in cnt.items() if n >= 3}
        from .diagnose import oov_ratio
        stats[mod] = {"ref_dist_mean": float(d.mean()), "ref_dist_std": float(d.std()),
                      "ref_oov": oov_ratio([u["response"] for u in ref[:n_ref]], vocab),
                      "ref_lengths": [len(u["response"]) for u in ref[:600]],
                      "ref_instability": (res7.get("stability_main_ref") or {}).get(mod)}
    laws = sorted({c["law_id"] for c in read_jsonl(stage_dir("03_grounding") / "citations.jsonl") if c["split"] == "train" and c.get("law_id")})
    write_json(out / "train_laws.json", laws)
    write_json(out / "stats.json", stats)
    return stats


def _records_texts(records, modality):
    out = []
    for r in records:
        if modality == "대화형" and r.get("turns"):
            out += [t["text"] for t in r["turns"] if (t.get("speaker") or t.get("spk")) in ("상담사", "상담원", "agent", "assistant")]
        elif r.get("answer"):
            out.append(r["answer"])
    return [t for t in out if len(t.replace(" ", "")) >= 12]


def diagnose(input_path, adapter_modality=None, law_store=None, policy_path=None, ref_dir=REF_DIR, instability=None, max_n=800):
    """기관 로그 → 진단. instability: (대상 흔들림 값)을 미리 쟀으면 넘긴다(없으면 그 신호는 빼고 판정)."""
    rng = random.Random(SEED)
    records = list(read_jsonl(input_path))
    mod, conf, votes = detect_modality(records)
    adapter_modality = adapter_modality or mod
    stats = read_json(Path(ref_dir) / "stats.json")
    st = stats[mod] if mod in stats else stats[adapter_modality]
    texts = _records_texts(records, mod)
    rng.shuffle(texts)
    texts = texts[:max_n]
    emb = Embedder()
    sig = {"modality": mod, "modality_confidence": round(conf, 3), "n_texts": len(texts), "has_store": bool(law_store)}
    if emb.m is not None and texts:
        c = np.load(Path(ref_dir) / f"{KEY[adapter_modality]}_centroid.npy")
        d = 1 - emb.encode([t[:1500] for t in texts]) @ c
        sig["distance_effect"] = round(float((d.mean() - st["ref_dist_mean"]) / (st["ref_dist_std"] + 1e-9)), 3)
    else:
        sig["distance_effect"] = None
    with gzip.open(Path(ref_dir) / f"vocab_{KEY[adapter_modality]}.txt.gz", "rt", encoding="utf-8") as f:
        vocab = set(f.read().split("\n"))
    from .diagnose import oov_ratio
    sig["oov_diff"] = round(oov_ratio(texts, vocab) - st["ref_oov"], 4) if texts else None
    sig["ks_length"] = round(ks_length(texts, ["x" * n for n in st["ref_lengths"]]), 4) if texts else None
    if instability is not None and st.get("ref_instability"):
        sig["instability_ratio"] = round(instability / st["ref_instability"], 4)
    if mod == "문서형":
        answers = [r for r in records if r.get("answer")]
        if law_store:
            from ..grounding.cite import CitationExtractor
            from ..grounding.store import LawStore
            store = LawStore(law_store)
            ex = CitationExtractor(store)
            cs = [[ex.status(c) for c in ex.extract(r["answer"])] for r in answers[:max_n]]
            sig["citation_rate"] = round(float(np.mean([bool(x) for x in cs])), 4) if cs else 0.0
            art = [c for x in cs for c in x if c["jo"] is not None]
            sig["store_availability"] = round(float(np.mean([c["cite_status"] == "valid" for c in art])), 4) if art else None
            train_laws = set(read_json(Path(ref_dir) / "train_laws.json"))
            idx_path = Path(law_store).parent / "article_index.pkl"
            if idx_path.exists():
                from ..grounding.search import ArticleIndex
                index = ArticleIndex.load(idx_path)
                hits = [h["law_id"] in train_laws for r in answers[:200] for h in index.search(f"{r.get('title', '')} {r.get('question', '')}", k=3)]
                sig["law_coverage"] = round(float(np.mean(hits)), 4) if hits else None
            sig["n_citations"] = len([c for x in cs for c in x])
            sig["unavailable_kinds"] = dict(__import__("collections").Counter(c.get("kind") for x in cs for c in x if c["cite_status"] in ("text_unavailable", "unresolved")))
        else:
            sig["citation_rate"] = None
    pol = load_policy(policy_path or (CODE_ROOT / "coverage" / "policy.json"))
    v = verdict(sig, pol, adapter_modality=adapter_modality)
    return {"signals": sig, **v, "policy_version": pol.get("version"), "votes": votes}
