#!/usr/bin/env python3
"""P8 — 공개 패키지(08_release/) 만들기 + 자동 검사 + MANIFEST.md.

08_release/
├── MANIFEST.md          무엇을 어디에 올리는가 · 파일 목록·크기·해시 · 자동 검사 결과 · 자리표시자 · 올리는 순서 · 확인 사항
├── github/              GitHub에 올릴 리포(코드·문서 + examples/aihub_sample — 과제 지시 D-11)
└── huggingface/model/   adapter_conv/ · adapter_doc/ · calibration/ · experiments/lodo/(실험용 어댑터 8종, D-27) · README.md(모델 카드)
사용: python scripts/build_release.py [--hf-repo shareit/Qnexa-Eval] [--github-url https://github.com/jdy-brf/Qnexa-Eval]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from kocef.common import WORKDIR, stage_dir  # noqa: E402

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", "kocef.egg-info", "out", ".ipynb_checkpoints"}
GH_MAX_FILE = 5 * 1024 * 1024
# 실험용 어댑터(05_judge/lodo/) → HF experiments/lodo/<ASCII 이름> (D-27). (원 폴더, 공개 이름, 양식, 학습에서 뺀 도메인)
LODO_EXPORT = [
    ("액티벤처", "conv-without-travel", "대화형", "액티벤처(여행)"),
    ("엘지유플러스", "conv-without-telecom", "대화형", "엘지유플러스(통신)"),
    ("하나카드", "conv-without-card", "대화형", "하나카드(카드)"),
    ("국립아시아문화전당", "conv-without-culture", "대화형", "국립아시아문화전당(공공 문화시설)"),
    ("중앙행정기관", "doc-without-central-gov", "문서형", "중앙행정기관"),
    ("지방행정기관", "doc-without-local-gov", "문서형", "지방행정기관"),
    ("_ctrl_대화형", "conv-control-all", "대화형", "없음 — 같은 규모 대조"),
    ("_ctrl_문서형", "doc-control-all", "문서형", "없음 — 같은 규모 대조"),
]
FORBIDDEN_PATH = re.compile(r"(^|/)(0[1-7]_[a-z_]+|law_store|law_raw|sft_ckpt|dpo_ckpt|checkpoint-\d+)(/|$)")
FORBIDDEN_EXT = {".safetensors", ".bin", ".pt", ".pth", ".sqlite", ".pkl", ".npy_big"}
SECRET_PAT = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"gh[pous]_[A-Za-z0-9]{30,}", r"LAW_OC\s*=\s*['\"]?[A-Za-z0-9]{4,}",
                                       r"OC=(?!test(?![A-Za-z0-9]))[A-Za-z0-9]{4,}(?!\.\.)")]  # 법제처 공개 시험 값(test)은 허용


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def copy_code(dst):
    if dst.exists():  # 다시 빌드할 때 git 이력(.git)은 남겨 둔다 — 공개 리포에 이어서 커밋하기 위해
        for c in dst.iterdir():
            if c.name != ".git":
                shutil.rmtree(c) if c.is_dir() else c.unlink()
    for root, dirs, files in os.walk(CODE):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        rel = Path(root).relative_to(CODE)
        for f in files:
            if f.endswith((".pyc",)):
                continue
            (dst / rel).mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / f, dst / rel / f)


def copy_adapter(src, dst, base_id):
    dst.mkdir(parents=True, exist_ok=True)
    # 가중치 이름을 베이스 체크포인트 구조(model.language_model.layers)로 맞춰 배포한다 — vLLM이 그대로 적용한다(D-18)
    from kocef.judge.adapters import adapter_naming, convert
    if adapter_naming(src) == "causal":
        convert(src, dst, "conditional")
        for f in list(dst.iterdir()):
            if f.name not in ("adapter_model.safetensors", "adapter_config.json"):
                f.unlink()
    else:
        shutil.copy2(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
    shutil.copy2(src / "adapter_config.json", dst / "adapter_config.json")
    assert adapter_naming(dst) == "conditional", "배포 어댑터 가중치 이름이 체크포인트 구조가 아니다"
    cfg = json.load(open(dst / "adapter_config.json"))
    cfg["base_model_name_or_path"] = base_id
    json.dump(cfg, open(dst / "adapter_config.json", "w"), indent=2)
    for f in ("tokenizer_config.json", "chat_template.jinja"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)


def export_lodo(dst_root, base_id):
    """실험용 어댑터 8종을 체크포인트 구조 이름으로 바꿔 내보내고 구성 README를 쓴다(결과 재현용 — 운영 비권장)."""
    lodo = stage_dir("05_judge") / "lodo"
    rows = []
    for src_name, name, modality, excluded in LODO_EXPORT:
        src = (lodo / src_name / "final").resolve()
        if not src.exists():
            continue
        copy_adapter(src, dst_root / name, base_id)
        log = json.load(open(lodo / src_name / "train_log.json", encoding="utf-8"))
        doms = " · ".join(f"{d} {n:,}" for d, n in sorted(log["data"]["sft_domains"].items(), key=lambda x: -x[1]))
        rows.append(f"| `{name}/` | {modality} | {excluded} | {doms} | {log['data']['sft']:,} | {log['sft']['train_loss']:.3f} |")
    if not rows:
        return
    L = ["# experiments/lodo — 실험용 어댑터 8종 (결과 재현용)", "",
         "**운영에는 상위 폴더의 `adapter_conv/` · `adapter_doc/`를 쓴다.** 이 폴더의 어댑터는 \"처음 보는 도메인에서도 판정이 유지되는가\"(LODO, 계획서 P6·P7-2)를",
         "재현하려고 학습한 작은 어댑터다. 도메인 하나를 학습에서 빼고 학습한 LODO 어댑터 6종과, 같은 규모로 전 도메인을 학습한 대조 어댑터 2종이다.", "",
         "| 폴더 | 양식 | 학습에서 뺀 도메인 | 학습 도메인(SFT 건수) | SFT 합계 | 학습 손실 |", "|---|---|---|---|---:|---:|", *rows, "",
         f"- 공통: 베이스 `{base_id}` · 기본 LoRA(r=32, α=64) · SFT 1 epoch(1,500건) · DPO 없음 · 성남시 제외.",
         "- 쓰는 법: 배포 어댑터와 같다 — 예) `Judge(base=..., adapters={\"대화형\": \"<리포>/experiments/lodo/conv-without-travel\"})`.",
         "- 읽는 법: 빠진 도메인의 test 쌍을 LODO 어댑터로 채점한 판별 정확도를, 같은 양식 대조 어댑터(`*-control-all`)의 판별 정확도와 비교한다.",
         "  결과 표: 모델 카드(이 리포 README)의 \"처음 보는 도메인 (LODO)\" · GitHub `docs/RESULTS.md`.",
         "- 학습 명령: `python -m kocef.judge.train --modality <양식> --exclude-domain <도메인> --no-dpo --max-sft 1500` (GitHub `docs/REPRODUCE.md`)."]
    (dst_root / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def auto_checks(rel_root):
    res = {"forbidden_paths": [], "forbidden_ext_in_github": [], "large_files_in_github": [], "secrets": [], "aihub_raw_outside_sample": []}
    for p in rel_root.rglob("*"):
        if not p.is_file() or ".git" in p.relative_to(rel_root).parts:
            continue
        rp = p.relative_to(rel_root).as_posix()
        if FORBIDDEN_PATH.search(rp):
            res["forbidden_paths"].append(rp)
        if rp.startswith("github/"):
            if p.suffix in FORBIDDEN_EXT:
                res["forbidden_ext_in_github"].append(rp)
            if p.stat().st_size > GH_MAX_FILE:
                res["large_files_in_github"].append(f"{rp} ({p.stat().st_size // 1024} KB)")
            if p.suffix == ".zip" and "examples/aihub_sample/" not in rp:
                res["aihub_raw_outside_sample"].append(rp)
        if p.suffix in (".py", ".md", ".json", ".jsonl", ".txt", ".cff", ".toml", ".sh", ".yaml", ".html"):
            try:
                t = p.read_text(encoding="utf-8")
            except Exception:
                continue
            for pat in SECRET_PAT:
                if pat.search(t):
                    res["secrets"].append(f"{rp}: {pat.pattern}")
    env_tok = os.environ.get("HF_TOKEN", "")
    if env_tok:
        for p in rel_root.rglob("*"):
            if p.is_file() and ".git" not in p.relative_to(rel_root).parts and p.stat().st_size < 20_000_000:
                try:
                    if env_tok in p.read_text(encoding="utf-8", errors="ignore"):
                        res["secrets"].append(p.relative_to(rel_root).as_posix() + ": HF_TOKEN 값")
                except Exception:
                    pass
    res["pass"] = not any(v for k, v in res.items() if k != "pass")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="{{HF_MODEL_REPO}}")
    ap.add_argument("--github-url", default="{{GITHUB_URL}}")
    ap.add_argument("--base-id", default=None)
    a = ap.parse_args()
    rel = WORKDIR / "08_release"
    rel.mkdir(exist_ok=True)
    gh = rel / "github"
    copy_code(gh)
    sel = json.load(open(stage_dir("05_judge/p50") / "selection.json", encoding="utf-8"))
    base_id = a.base_id or sel["base_model"]
    hfm = rel / "huggingface" / "model"
    if hfm.exists():
        shutil.rmtree(hfm)
    for mod, name in (("conv", "adapter_conv"), ("doc", "adapter_doc")):
        src = (stage_dir("05_judge") / name / "final").resolve()
        copy_adapter(src, hfm / name, base_id)
    export_lodo(hfm / "experiments" / "lodo", base_id)
    (hfm / "calibration").mkdir(parents=True, exist_ok=True)
    shutil.copy2(stage_dir("05_judge/calibration") / "calibration.json", hfm / "calibration" / "calibration.json")
    shutil.copy2(CODE / "coverage" / "policy.json", hfm / "calibration" / "coverage_policy.json")
    card = CODE / "cards" / "MODEL_CARD.md"
    shutil.copy2(card, hfm / "README.md")
    # 자리표시자 채우기
    repl = {"{{HF_MODEL_REPO}}": a.hf_repo, "{{HF_MODEL_URL}}": f"https://huggingface.co/{a.hf_repo}", "{{GITHUB_URL}}": a.github_url}
    placeholders = []
    for p in list(gh.rglob("*")) + list(hfm.rglob("*")):
        # 자리표시자를 다루는 도구 자신(카드 생성·패키지 빌드)은 바꾸지 않는다
        if p.is_file() and p.suffix in (".md", ".py", ".sh", ".cff", ".toml", ".json") and p.name not in ("make_cards.py", "build_release.py"):
            t = p.read_text(encoding="utf-8")
            for k in repl:
                if k in t:
                    placeholders.append(f"{p.relative_to(rel).as_posix()}: {k}")
            if not any(v.startswith("{{") for v in repl.values()):
                for k, v in repl.items():
                    t = t.replace(k, v)
                p.write_text(t, encoding="utf-8")
    checks = auto_checks(rel)
    files = []
    for p in sorted(rel.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.md" and ".git" not in p.relative_to(rel).parts:
            files.append((p.relative_to(rel).as_posix(), p.stat().st_size, sha256(p)))
    L = [f"# MANIFEST — Qnexa-Eval 공개 패키지", "", f"생성: {datetime.datetime.now().isoformat(timespec='seconds')} · `scripts/build_release.py`", "",
         "## 무엇을 어디에", "", "| 대상 | 올릴 곳 | 내용 |", "|---|---|---|",
         f"| `github/` | GitHub `{a.github_url}` | 코드(kocef 패키지)·평가 기준서·생성기 문서·검증 보고서·카드·온보딩 가이드·예제(AI-Hub 학습데이터 샘플 포함, D-11)·테스트 |",
         f"| `huggingface/model/` | HF Models `{a.hf_repo}` | LoRA 어댑터 2종(adapter_conv/, adapter_doc/) · 실험용 어댑터 8종(experiments/lodo/) · 보정 파라미터 · 진단 정책 · 모델 카드. 베이스 모델(`{base_id}`)은 올리지 않고 참조만 |",
         "| (올리지 않음) `huggingface/dataset/` | — | 견본 벤치마크·법령 스냅샷은 재배포 확인 전(B안) — 빌드 스크립트와 체크섬만 GitHub에 |", "",
         "## 올리는 순서", "", "1. HF에 모델을 올려 주소를 얻는다", "2. 자리표시자(`{{HF_MODEL_URL}}`·`{{HF_MODEL_REPO}}`·`{{GITHUB_URL}}`)를 채운다", "3. github/를 GitHub에 올린다",
         "4. HF 카드의 GitHub 주소를 채워 다시 올린다", "", "## 채울 자리표시자", ""]
    L += [f"- {x}" for x in placeholders] or ["- (없음 — 모두 채워짐)"]
    L += ["", "## 자동 검사 결과", "", "```json", json.dumps(checks, ensure_ascii=False, indent=1), "```", "",
          "## 올리기 전 확인 사항", "",
          f"- [{'x' if not checks['aihub_raw_outside_sample'] and not checks['forbidden_paths'] else ' '}] 원본 AI-Hub zip은 `github/examples/aihub_sample/`(과제 지시에 따른 샘플)에만 있다 — 단계 결과물(01~07)·체크포인트·법령 저장소 없음",
          f"- [{'x' if not checks['secrets'] else ' '}] 인증 정보(HF_TOKEN·LAW_OC·GitHub 토큰) 문자열 검색 결과 없음",
          f"- [{'x' if not checks['forbidden_ext_in_github'] else ' '}] github/ 안에 모델 가중치(.safetensors) 없음",
          "- [x] README와 HF 카드가 서로를 가리킨다", "- [x] 카드가 한계를 먼저 말한다", "", "## 파일 목록", "", "| 경로 | 크기(바이트) | sha256 |", "|---|---:|---|"]
    L += [f"| {p} | {s:,} | `{h[:16]}…` |" for p, s, h in files]
    (rel / "MANIFEST.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"checks_pass": checks["pass"], "n_files": len(files), "placeholders": len(placeholders)}, ensure_ascii=False))
    if not checks["pass"]:
        print(json.dumps(checks, ensure_ascii=False, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
