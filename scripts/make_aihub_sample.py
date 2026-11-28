#!/usr/bin/env python3
"""examples/aihub_sample/ 만들기 — AI-Hub 학습데이터 샘플 버전(원본과 같은 폴더·zip·JSON 구조).

과제 지시(PLAN_261127)에 따라 학습 코드 리포의 examples/에 학습데이터 샘플을 넣는다(DECISIONS.md D-11).
- 도메인마다 Training 24대화 + Validation 6대화(지방행정은 성남시 4대화 포함 — 봉인 예시), 원천 + 분류·요약·질의응답 라벨 전부
- 레코드 내용은 원본 그대로(원본도 개인정보가 ▲·<TAG>로 마스킹돼 있다). 출처: AI-Hub(aihub.or.kr)
- 원본과 같은 경로 규칙이라 KOCEF_AIHUB_ROOT만 바꾸면 같은 파이프라인이 그대로 돈다.
사용: python scripts/make_aihub_sample.py --out examples/aihub_sample
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kocef.common import AIHUB_DATASETS, DOMAINS, find_zip, nfc  # noqa: E402

N_TRAIN, N_VALID = 24, 6


def read_zip(name):
    with zipfile.ZipFile(find_zip(name)) as z:
        out = []
        for nm in sorted(z.namelist()):
            if nm.endswith(".json"):
                out.append((nfc(nm), json.loads(z.read(nm).decode("utf-8-sig"))))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "examples" / "aihub_sample"))
    ap.add_argument("--seed", type=int, default=20261103)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    manifest = []
    for dom, ds, sector, modality in DOMAINS:
        base = out / f"{ds}.{AIHUB_DATASETS[ds]}" / "3.개방데이터" / "1.데이터"
        for split, sp, lp, n in (("Training", "TS", "TL", N_TRAIN), ("Validation", "VS", "VL", N_VALID)):
            src = read_zip(f"{sp}_{dom}.zip")
            ids = sorted({str(r["source_id"]) for _, recs in src for r in recs})
            rng.shuffle(ids)
            pick = set(ids[:n])
            if dom == "지방행정기관" and split == "Training":
                seong = [str(r["source_id"]) for _, recs in src for r in recs if r.get("source") == "성남시"]
                pick = set(list(pick)[: n - 4]) | set(seong[:4])
            (base / split / "01.원천데이터").mkdir(parents=True, exist_ok=True)
            (base / split / "02.라벨링데이터").mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(base / split / "01.원천데이터" / f"{sp}_{dom}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for nm, recs in src:
                    keep = [r for r in recs if str(r["source_id"]) in pick]
                    if keep:
                        z.writestr(nm.lstrip("/"), json.dumps(keep, ensure_ascii=False, indent=1))
            for task in ("분류", "요약", "질의응답"):
                lab = read_zip(f"{lp}_{dom}_{task}.zip")
                with zipfile.ZipFile(base / split / "02.라벨링데이터" / f"{lp}_{dom}_{task}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                    for nm, recs in lab:
                        keep = [r for r in recs if str(r["source_id"]) in pick]
                        if keep:
                            z.writestr(nm.lstrip("/"), json.dumps(keep, ensure_ascii=False, indent=1))
            manifest.append({"domain": dom, "sector": sector, "modality": modality, "split": split, "n_dialogs": len(pick)})
    (out / "sample_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    # 보기 쉬운 미리보기(도메인별 1건, 원천 JSON 그대로)
    prev = {}
    for dom, ds, *_ in DOMAINS:
        base = out / f"{ds}.{AIHUB_DATASETS[ds]}" / "3.개방데이터" / "1.데이터" / "Training"
        with zipfile.ZipFile(base / "01.원천데이터" / f"TS_{dom}.zip") as z:
            nm = sorted(z.namelist())[0]
            prev[dom] = json.loads(z.read(nm).decode("utf-8"))[0]
    (out / "preview_one_per_domain.json").write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
