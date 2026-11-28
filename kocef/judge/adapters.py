"""LoRA 어댑터 가중치 이름 맞추기 (vLLM · transformers 공용).

Qwen3.5 체크포인트(`Qwen/Qwen3.5-9B`)는 멀티모달 구조(Qwen3_5ForConditionalGeneration)라 언어 모델 층의 이름이
`model.language_model.layers.N…`이다. 그런데 transformers의 AutoModelForCausalLM으로 올려 학습하면 텍스트 전용 구조
(Qwen3_5ForCausalLM)라 PEFT가 `model.layers.N…`로 저장한다. vLLM은 체크포인트 구조(ConditionalGeneration)로 모델을 올리고
이름이 맞지 않는 LoRA 가중치를 **경고 없이 버린다** — 어댑터가 안 붙은 베이스 그대로 추론된다.

이 모듈은 어댑터를 체크포인트 이름(`model.language_model.layers`)으로 바꾼다. 배포 어댑터는 이 이름으로 저장돼 있고,
vllm_run.py는 실행 전에 자동으로 확인·변환한다.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

CAUSAL_PREFIX = "base_model.model.model.layers."
COND_PREFIX = "base_model.model.model.language_model.layers."
FILES = ("adapter_model.safetensors", "adapter_config.json")


def _config_path(model: str):
    p = Path(model) / "config.json"
    if p.exists():
        return p
    try:  # 허브 ID(예: Qwen/Qwen3.5-9B) — 캐시에 있으면 캐시, 없으면 config.json만 받는다
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(model, "config.json"))
    except Exception:
        return None


def base_is_conditional(model_path: str) -> bool:
    """베이스 체크포인트가 멀티모달(…ForConditionalGeneration) 구조인가."""
    p = _config_path(model_path)
    if p is None:
        return False
    cfg = json.load(open(p))
    return any(a.endswith("ForConditionalGeneration") for a in cfg.get("architectures", []))


def resolve_adapter(spec: str) -> str:
    """로컬 폴더면 그대로, 'owner/repo/하위폴더'(예: shareit/Qnexa-Eval/adapter_conv)면 HF에서 그 폴더만 받아 경로를 돌려준다."""
    if Path(spec).exists():
        return str(spec)
    parts = spec.strip("/").split("/")
    if len(parts) >= 3:
        from huggingface_hub import snapshot_download
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        root = snapshot_download(repo, allow_patterns=[f"{sub}/*"])
        return str(Path(root) / sub)
    raise FileNotFoundError(f"어댑터를 찾을 수 없다: {spec} (로컬 폴더 또는 owner/repo/하위폴더)")


def adapter_naming(adapter_dir) -> str:
    from safetensors import safe_open
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), "pt") as f:
        ks = list(f.keys())
    if any(k.startswith(COND_PREFIX) for k in ks):
        return "conditional"
    if any(k.startswith(CAUSAL_PREFIX) for k in ks):
        return "causal"
    return "other"


def convert(src, dst, to: str = "conditional"):
    """src 어댑터를 to 이름("conditional" | "causal")으로 바꿔 dst에 쓴다. 나머지 파일(토크나이저 등)은 복사한다."""
    from safetensors.torch import load_file, save_file
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    a, b = (CAUSAL_PREFIX, COND_PREFIX) if to == "conditional" else (COND_PREFIX, CAUSAL_PREFIX)
    sd = load_file(str(src / "adapter_model.safetensors"))
    out = {(b + k[len(a):] if k.startswith(a) else k): v.contiguous() for k, v in sd.items()}
    save_file(out, str(dst / "adapter_model.safetensors"), metadata={"format": "pt"})
    for f in src.iterdir():
        if f.is_file() and f.name != "adapter_model.safetensors":
            shutil.copy2(f, dst / f.name)
    return dst


def ensure_vllm_compatible(adapter_dir: str, model_path: str, cache_root: str | None = None) -> str:
    """vLLM이 실제로 적용할 수 있는 어댑터 경로를 돌려준다(필요하면 캐시에 변환본을 만든다)."""
    if not base_is_conditional(model_path) or adapter_naming(adapter_dir) != "causal":
        return adapter_dir
    real = os.path.realpath(adapter_dir)
    st = os.stat(Path(real) / "adapter_model.safetensors")
    h = hashlib.sha1(f"{real}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    root = Path(cache_root or os.environ.get("KOCEF_CACHE", Path.home() / ".cache" / "kocef")) / "lora_vllm"
    dst = root / h
    if not (dst / "adapter_model.safetensors").exists():
        convert(real, dst, "conditional")
    print(f"[adapters] {adapter_dir}: 가중치 이름을 체크포인트 구조(model.language_model.layers)로 바꿔 사용 → {dst}", flush=True)
    return str(dst)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="LoRA 어댑터 가중치 이름 변환 (Qwen3.5 텍스트 전용 ↔ 체크포인트 구조)")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--to", default="conditional", choices=["conditional", "causal"])
    a = ap.parse_args()
    convert(a.src, a.dst, a.to)
    print(a.dst, adapter_naming(a.dst))


if __name__ == "__main__":
    main()
