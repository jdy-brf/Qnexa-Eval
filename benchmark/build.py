#!/usr/bin/env python3
"""견본 벤치마크 재구성 (B안 — 데이터 재배포 대신 빌드 스크립트 + 체크섬 공개).

이 벤치마크는 **판정 모델 검증용이며 챗봇 평가용이 아니다.** 기관 챗봇 평가셋은 생성기(`kocef build-benchmark`)로 기관 데이터에서 만든다.

사용자가 AI-Hub에서 「민간 민원 상담」「공공 민원 상담」 LLM 사전학습 및 Instruction Tuning 데이터를 내려받아
KOCEF_AIHUB_ROOT에 두고 이 스크립트를 돌리면 P1→P4가 같은 시드로 다시 실행된다.
- 규칙 부분(코퍼스·분할·앵커·인용·규칙 쌍)은 결정적으로 재현되며 checksums.json의 해시와 비교한다.
- LLM 생성 부분(정확도·G5·지어낸 약속·자연 발생 쌍·교사 채점)은 결정적으로 재현되지 않는다. 같은 모델·프롬프트·시드 절차를 제공하고,
  우리가 만든 생성물의 해시는 기록용으로만 남긴다(완전 일치 비교에서 제외).
- 법령 저장소는 공개 스냅샷(수집일 checksums.json 참조)으로 만든다. 다른 날 받은 스냅샷은 개정 때문에 다를 수 있다 — 해시로 탐지한다.

사용: KOCEF_AIHUB_ROOT=/path/to/aihub KOCEF_WORKDIR=/path/to/work python benchmark/build.py [--verify-only]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kocef.common import file_sha256, stage_dir  # noqa: E402

DETERMINISTIC = {
    "01_corpus/units.jsonl": "P1 평가 단위",
    "01_corpus/dialogs.jsonl": "P1 대화",
    "02_derived/anchors.jsonl": "P2 앵커",
    "02_derived/probes.jsonl": "P2 정확도 정답",
    "03_grounding/citations.jsonl": "P3 인용·상태",
    "04_counterfactual/work/rule_pairs.jsonl": "P4 규칙 쌍(관련성·일관성·G1/G2/G3/G6)",
}
RECORD_ONLY = {
    "04_counterfactual/pairs.jsonl": "P4 최종 쌍(LLM 생성·교사 검수 포함 — 비결정적)",
    "04_counterfactual/labels.jsonl": "교사 판정(비결정적)",
}


def run(mod, *args):
    print("RUN", mod, *args, flush=True)
    subprocess.run([sys.executable, "-m", mod, *args], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--write-checksums", action="store_true", help="(개발자용) 현재 산출물로 checksums.json을 쓴다")
    a = ap.parse_args()
    if not a.verify_only and not a.write_checksums:
        run("kocef.corpus.build")
        run("kocef.derive.build")
        run("kocef.grounding.build")
        run("kocef.judge.select_base")
        run("kocef.counterfactual.build", "--step", "all")
    work = stage_dir("01_corpus").parent
    ck = ROOT / "benchmark" / "checksums.json"
    if a.write_checksums:
        from kocef.grounding.store import SNAPSHOT_COLLECTED, SNAPSHOT_REPO
        out = {"deterministic": {k: file_sha256(work / k) for k in DETERMINISTIC if (work / k).exists()},
               "record_only": {k: file_sha256(work / k) for k in RECORD_ONLY if (work / k).exists()},
               "law_snapshot": {"repo": SNAPSHOT_REPO, "collected": SNAPSHOT_COLLECTED,
                                "parquet_sha256": file_sha256(next((work / "03_grounding" / "law_raw").rglob("*.parquet")))},
               "notes": {**DETERMINISTIC, **RECORD_ONLY}}
        ck.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("checksums.json 갱신")
        return
    ref = json.load(open(ck, encoding="utf-8"))
    ok = True
    for k, h in ref["deterministic"].items():
        p = work / k
        got = file_sha256(p) if p.exists() else None
        print(("일치 " if got == h else "불일치 ") + k)
        ok &= got == h
    print("재현 검증:", "통과" if ok else "불일치 있음 — AI-Hub 데이터 버전·스냅샷 수집일을 확인하세요")


if __name__ == "__main__":
    main()
