"""공통 설정·경로·입출력 도우미.

경로 규칙
- 작업 폴더(KOCEF_WORKDIR): 단계별 결과물(01_corpus/ ~ 07_validation/)이 놓이는 곳.
  기본값은 이 코드 폴더(kocef/)의 상위 폴더다. 코드와 결과물을 섞지 않는다.
- AI-Hub 원본 루트(KOCEF_AIHUB_ROOT): 「민간 민원 상담」「공공 민원 상담」 데이터셋 폴더들이 들어 있는 상위 폴더.
  원본은 읽기 전용이다. zip을 풀지 않고 zipfile로 직접 읽는다.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

def _resolve_nfc(p: Path) -> Path:
    """경로가 없으면 각 구성 요소를 NFC로 비교해 실제 경로(NFD 저장 폴더)를 찾는다."""
    if p.exists():
        return p
    cur = Path(p.anchor or "/")
    for part in p.parts[1:] if p.is_absolute() else p.parts:
        cand = cur / part
        if not cand.exists() and cur.is_dir():
            hit = [c for c in cur.iterdir() if unicodedata.normalize("NFC", c.name) == unicodedata.normalize("NFC", part)]
            cand = hit[0] if hit else cand
        cur = cand
    return cur


CODE_ROOT = Path(__file__).resolve().parents[1]           # kocef/ (리포 루트)
WORKDIR = Path(os.environ.get("KOCEF_WORKDIR", CODE_ROOT.parent)).resolve()
AIHUB_ROOT = _resolve_nfc(Path(os.environ.get("KOCEF_AIHUB_ROOT", WORKDIR.parent / "260701_AIHub데이터")).resolve())

SEED = 20261103
HOLDOUT_ORG = os.environ.get("KOCEF_HOLDOUT_ORG", "성남시")   # 가상 신규 기관 (표 5). 바꾸려면 이 값만 고친다.

# 도메인 표 (표 1) — (도메인, 데이터셋 번호, 섹터, 양식)
DOMAINS = [
    ("액티벤처", "23", "민간", "대화형"),
    ("엘지유플러스", "23", "민간", "대화형"),
    ("하나카드", "23", "민간", "대화형"),
    ("국립아시아문화전당", "24", "공공", "대화형"),
    ("중앙행정기관", "24", "공공", "문서형"),
    ("지방행정기관", "24", "공공", "문서형"),
]
DOMAIN_SHORT = {"액티벤처": "액티벤처", "엘지유플러스": "엘지유플러스", "하나카드": "하나카드",
                "국립아시아문화전당": "문화전당", "중앙행정기관": "중앙행정", "지방행정기관": "지방행정"}
MODALITY = {d[0]: d[3] for d in DOMAINS}
SECTOR = {d[0]: d[2] for d in DOMAINS}
CONV_DOMAINS = [d[0] for d in DOMAINS if d[3] == "대화형"]
DOC_DOMAINS = [d[0] for d in DOMAINS if d[3] == "문서형"]
DIMS = ["정확도", "관련성", "일관성", "근거성"]
DIM_EN = {"정확도": "accuracy", "관련성": "relevance", "일관성": "consistency", "근거성": "groundedness"}
OUTCOMES = ["만족", "미흡", "추가 상담 필요", "해결 불가"]

AIHUB_DATASETS = {
    "23": "민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터",
    "24": "공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터",
}


def stage_dir(name: str) -> Path:
    p = WORKDIR / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


_ZIP_INDEX: dict[str, Path] | None = None


def find_zip(name: str, root: Path | None = None) -> Path:
    """AI-Hub zip 파일을 이름으로 찾는다. macOS에서 내려받은 폴더는 파일명이 NFD로 저장돼 있어
    문자열 경로가 맞지 않으므로, NFC로 정규화한 색인으로 찾는다."""
    global _ZIP_INDEX
    root = root or AIHUB_ROOT
    if _ZIP_INDEX is None:
        _ZIP_INDEX = {}
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.endswith(".zip"):
                    _ZIP_INDEX[nfc(f)] = Path(dp) / f
    key = nfc(name)
    if key not in _ZIP_INDEX:
        raise FileNotFoundError(f"AI-Hub zip을 찾을 수 없습니다: {name} (KOCEF_AIHUB_ROOT={root})")
    return _ZIP_INDEX[key]


def read_jsonl(path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path, obj, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


def run_manifest(path, script: str, params: dict, outputs: dict | None = None):
    """모든 중간 산출물에 생성 스크립트·파라미터를 함께 기록한다(재현성)."""
    import datetime
    import platform
    write_json(path, {
        "script": script,
        "params": params,
        "outputs": outputs or {},
        "seed": SEED,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
    })


MASK_RE = re.compile(r"▲+|<[A-Z][A-Z_]*>")


def norm_text(t: str) -> str:
    """P1 정리 규칙: 제어문자 제거, 마스킹 통일(▲·<TAG> → <MASK>), 공백 정리."""
    t = (t or "").replace("_x000D_", "").replace("\r", "")
    t = MASK_RE.sub("<MASK>", t)
    t = re.sub(r"(<MASK>\s*){2,}", "<MASK> ", t)
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def resolve_model(name: str) -> str:
    """KOCEF_LOCAL_MODELS(로컬 디스크에 복사한 모델 폴더들의 상위 폴더)가 있으면 같은 이름의 로컬 사본을 쓴다(NFS 로딩이 느릴 때)."""
    root = os.environ.get("KOCEF_LOCAL_MODELS")
    if root and name and not os.path.isdir(name):
        cand = Path(root) / name.split("/")[-1].split("@")[0]
        if cand.is_dir():
            return str(cand)
    return name
