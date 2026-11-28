#!/usr/bin/env python3
"""H1 파일럿 표본(1회차 30건 + 2회차 50건)을 뽑고, 라벨링 도구(HTML 단일 파일)를 만든다.

- 원본 zip은 읽기만 한다(압축 해제·수정 없음).
- 같은 시드로 다시 실행하면 같은 표본이 나온다. 기준서를 고친 뒤 다시 실행하면 표본은 그대로이고
  도구에 들어간 기준서만 바뀐다. 기존 표본과 달라지면 덮어쓰지 않고 멈춘다(--force로 강제).
- 출력(07_validation/pilot_h1/)에는 원 데이터 문장이 들어 있다. 외부 공개 금지.

사용: python -I kocef/scripts/build_pilot_set.py
"""
import argparse
import datetime
import hashlib
import json
import random
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIV = Path(r"C:/Users/qeras/Downloads/23.민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터/3.개방데이터/1.데이터")
PUB = Path(r"C:/Users/qeras/Downloads/24.공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터/3.개방데이터/1.데이터")
DOMAINS = [  # (도메인, 데이터 루트, 양식)
    ("액티벤처", PRIV, "대화형"),
    ("엘지유플러스", PRIV, "대화형"),
    ("하나카드", PRIV, "대화형"),
    ("국립아시아문화전당", PUB, "대화형"),
    ("중앙행정기관", PUB, "문서형"),
    ("지방행정기관", PUB, "문서형"),
]
SPLITS = [("Training", "TS", "TL"), ("Validation", "VS", "VL")]
HOLDOUT_ORG = "성남시"
SET_ID = "kocef-pilot-h1"

# 회차별 구성 — 대화형: (만족, 비만족, 금액 마스킹 대상 수) / 문서형: 인용(만족, 비만족), 비인용(만족, 비만족), 이관 안내 수(비인용에 포함)
PLAN = {
    1: {"conv": {"액티벤처": (2, 2, 0), "엘지유플러스": (2, 2, 2), "하나카드": (2, 2, 0), "국립아시아문화전당": (2, 2, 0)},
        "doc": {"중앙행정기관": {"cite": (3, 2), "nocite": (1, 1), "transfer": 1},
                "지방행정기관": {"cite": (2, 2), "nocite": (1, 2), "transfer": 1}}},
    2: {"conv": {"액티벤처": (4, 3, 0), "엘지유플러스": (3, 4, 3), "하나카드": (4, 3, 0), "국립아시아문화전당": (3, 4, 0)},
        "doc": {"중앙행정기관": {"cite": (4, 4), "nocite": (1, 2), "transfer": 1},
                "지방행정기관": {"cite": (3, 3), "nocite": (2, 3), "transfer": 1}}},
}

SPK = re.compile(r"^\s*(고객|손님|상담사|상담원)\s*[:：]\s*")
SUFFIX = r"(?:법률|법|시행령|시행규칙|령|규칙|조례|고시|훈령|예규|규정|지침|기준|요령|세칙)"
RE_BRACKET = re.compile(r"[「｢]\s*([^」｣\n]{2,60}?)\s*[」｣](\s*(?:시행령|시행규칙))?(?:\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?)?")
RE_BARE = re.compile(r"(?<![가-힣])([가-힣]{2,30}" + SUFFIX + r")\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
RE_LAWNAME = re.compile(SUFFIX + r"$")
STOP = re.compile(r"^(?:같은|동|이|해당|위|본|당해|관계|관련)?(?:법률|법|법령|시행령|시행규칙|령|규칙|조례)$|^(?:같은|동|이|위|본|당해|해당)법")
RE_TRANSFER = re.compile(r"소관|이송|이관|관할\s*(?:기관|부서|행정청)")
RE_FACT = re.compile(r"\d|▲|<CHARGE>|<DATE>|가능|불가|적용|기간|까지|부터")


def clean(s):
    return (s or "").replace("_x000D_", "").replace("\r", "")


def parse_dialog(content):
    utts = []
    for line in clean(content).split("\n"):
        m = SPK.match(line)
        if m:
            role = "고객" if m.group(1) in ("고객", "손님") else "상담사"
            utts.append({"spk": role, "text": line[m.end():].strip()})
        elif line.strip():
            if utts:
                utts[-1]["text"] += "\n" + line.strip()
            else:
                utts.append({"spk": "기타", "text": line.strip()})
    return utts


def parse_doc(content):
    c = clean(content)
    m_a = re.search(r"(?:^|\n)\s*A\s*[:：]", c)
    m_q = re.search(r"(?:^|\n)\s*Q\s*[:：]", c)
    m_t = re.search(r"(?:^|\n)\s*제목\s*[:：]\s*([^\n]*)", c)
    if not (m_a and m_q) or m_q.end() > m_a.start():
        return None
    q = c[m_q.end():m_a.start()].strip()
    a = c[m_a.end():].strip()
    if not q or not a:
        return None
    return {"title": m_t.group(1).strip() if m_t else "", "q": q, "a": a}


def find_citations(text):
    out, seen = [], set()
    for m in RE_BRACKET.finditer(text):
        name = re.sub(r"\s+", " ", m.group(1)).strip() + ((" " + m.group(2).strip()) if m.group(2) else "")
        if not RE_LAWNAME.search(name.replace(" ", "")) or STOP.match(name.replace(" ", "")):
            continue
        art = ("제" + m.group(3) + "조" + ("의" + m.group(4) if m.group(4) else "")) if m.group(3) else None
        key = (name.replace(" ", ""), art)
        if key not in seen:
            seen.add(key)
            out.append({"law": name, "art": art, "raw": m.group(0)})
    for m in RE_BARE.finditer(text):
        name = m.group(1)
        if STOP.match(name):
            continue
        art = "제" + m.group(2) + "조" + ("의" + m.group(3) if m.group(3) else "")
        key = (name, art)
        if key not in seen and not any(k[0].endswith(name) and k[1] == art for k in seen):
            seen.add(key)
            out.append({"law": name, "art": art, "raw": m.group(0)})
    return out


def load_domain(dom, root):
    recs = {}
    for split, src_pre, lab_pre in SPLITS:
        zp = root / split / "01.원천데이터" / f"{src_pre}_{dom}.zip"
        with zipfile.ZipFile(zp) as z:
            for nm in sorted(z.namelist()):
                if not nm.endswith(".json"):
                    continue
                for r in json.loads(z.read(nm).decode("utf-8-sig")):
                    recs[(split, str(r["source_id"]))] = r
        lp = root / split / "02.라벨링데이터" / f"{lab_pre}_{dom}_분류.zip"
        with zipfile.ZipFile(lp) as z:
            for nm in z.namelist():
                if not nm.endswith(".json"):
                    continue
                for r in json.loads(z.read(nm).decode("utf-8-sig")):
                    key = (split, str(r["source_id"]))
                    for ins in r.get("instructions", []):
                        for x in ins.get("data", []):
                            if x.get("task_category") == "상담 결과" and key in recs:
                                recs[key]["_outcome"] = x.get("output", "").strip()
    return recs


def pick_target(utts, rng, need_charge):
    n = len(utts)
    cands = []
    for i, u in enumerate(utts):
        t = u["text"].strip()
        if u["spk"] != "상담사" or len(t) < 12 or i < 3:
            continue
        if need_charge and "<CHARGE>" not in t:
            continue
        cands.append(i)
    if not cands:
        return None

    def prior_fact(i):
        return any(utts[j]["spk"] == "상담사" and RE_FACT.search(utts[j]["text"]) for j in range(i))

    best = [i for i in cands if 0.25 * n <= i <= 0.85 * n and len(utts[i]["text"]) >= 25 and prior_fact(i)]
    ok = [i for i in cands if len(utts[i]["text"]) >= 20]
    pool = best or ok or cands
    return rng.choice(pool)


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--out", default=str(ROOT / "07_validation" / "pilot_h1"))
    ap.add_argument("--rubric", default=str(ROOT / "kocef" / "spec" / "rubric.md"))
    ap.add_argument("--template", default=str(ROOT / "kocef" / "tools" / "labeling" / "pilot_template.html"))
    ap.add_argument("--force", action="store_true", help="기존 표본과 달라도 덮어쓴다")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rubric_md = Path(args.rubric).read_text(encoding="utf-8")
    mv = re.search(r"v(\d+(?:\.\d+)+)", rubric_md)
    rubric_version = mv.group(1) if mv else "unknown"

    # 1) 후보 풀 만들기
    pools = {}
    for dom, root, modality in DOMAINS:
        recs = load_domain(dom, root)
        pool = []
        for (split, sid), r in sorted(recs.items()):
            outcome = r.get("_outcome")
            if not outcome or str(r.get("consulting_turns", "")) in ("0", ""):
                continue
            org = r.get("source", dom)
            if org == HOLDOUT_ORG:
                continue
            base = {"domain": dom, "org": org, "modality": modality, "split": split, "source_id": sid,
                    "date": str(r.get("consulting_date", "")), "outcome": outcome, "sat": outcome == "만족"}
            if modality == "대화형":
                utts = parse_dialog(r.get("consulting_content", ""))
                if len(utts) < 6:
                    continue
                base["utts"] = utts
                base["has_charge"] = any(u["spk"] == "상담사" and "<CHARGE>" in u["text"] and len(u["text"].strip()) >= 12 for u in utts[3:])
            else:
                doc = parse_doc(r.get("consulting_content", ""))
                if not doc:
                    continue
                cites = find_citations(doc["a"])
                base.update({"doc": doc, "citations": cites, "has_cite": bool(cites),
                             "transfer": (not cites) and bool(RE_TRANSFER.search(doc["a"]))})
            pool.append(base)
        pools[dom] = pool
        print(f"[풀] {dom}: {len(pool)}건")

    # 2) 회차별로 뽑기 (회차 사이 중복 없음)
    rng = random.Random(args.seed)
    used = set()
    chosen = []

    def take(cands, k, tag):
        cands = [c for c in cands if (c["domain"], c["split"], c["source_id"]) not in used]
        if len(cands) < k:
            raise SystemExit(f"후보 부족: {tag} — 필요 {k}, 있음 {len(cands)}")
        picked = rng.sample(cands, k)
        for c in picked:
            used.add((c["domain"], c["split"], c["source_id"]))
        return picked

    for rnd in (1, 2):
        plan = PLAN[rnd]
        for dom, (n_sat, n_uns, n_charge) in plan["conv"].items():
            pool = pools[dom]
            c_sat = min(n_charge - n_charge // 2, n_sat) if n_charge else 0
            c_uns = n_charge - c_sat
            groups = [
                (True, True, c_sat), (False, True, c_uns),
                (True, False, n_sat - c_sat), (False, False, n_uns - c_uns),
            ]
            for sat, charge, k in groups:
                if k <= 0:
                    continue
                cands = [c for c in pool if c["sat"] == sat and (c["has_charge"] if charge else True)]
                for c in take(cands, k, f"R{rnd} {dom} 만족={sat} 마스킹={charge}"):
                    c = dict(c)
                    c["need_charge"] = charge
                    c["round"] = rnd
                    c["stratum"] = ("만족" if sat else "비만족") + ("|금액마스킹" if charge else "")
                    chosen.append(c)
        for dom, spec in plan["doc"].items():
            pool = pools[dom]
            (cs, cu), (ns, nu), nt = spec["cite"], spec["nocite"], spec["transfer"]
            # 이관 안내 먼저 (비인용 칸에서 차감)
            tr = take([c for c in pool if c["transfer"]], nt, f"R{rnd} {dom} 이관")
            for c in tr:
                if c["sat"] and ns > 0:
                    ns -= 1
                elif nu > 0:
                    nu -= 1
                else:
                    ns -= 1
            groups = [(True, True, cs, "인용"), (False, True, cu, "인용"), (True, False, ns, "비인용"), (False, False, nu, "비인용")]
            batch = [(c, "이관") for c in tr]
            for sat, cite, k, lab in groups:
                if k <= 0:
                    continue
                cands = [c for c in pool if c["sat"] == sat and c["has_cite"] == cite and not c["transfer"]]
                batch += [(c, lab) for c in take(cands, k, f"R{rnd} {dom} 만족={sat} {lab}")]
            for c, lab in batch:
                c = dict(c)
                c["round"] = rnd
                c["stratum"] = ("만족" if c["sat"] else "비만족") + "|" + lab
                chosen.append(c)

    # 3) 회차 안에서 섞고 번호 매기기 + 대화형 평가 턴 고르기
    items, manifest = [], []
    for rnd in (1, 2):
        lst = [c for c in chosen if c["round"] == rnd]
        random.Random(args.seed + rnd).shuffle(lst)
        for i, c in enumerate(lst, 1):
            iid = f"P{rnd}-{i:02d}"
            date = c["date"]
            date_fmt = f"{date[:4]}-{date[4:6]}-{date[6:8]}" if len(date) == 8 else date
            item = {"item_id": iid, "round": rnd, "modality": c["modality"], "domain": c["domain"], "org": c["org"], "date": date_fmt}
            man = {"item_id": iid, "round": rnd, "modality": c["modality"], "domain": c["domain"], "org": c["org"],
                   "split": c["split"], "source_id": c["source_id"], "consulting_date": c["date"],
                   "상담결과": c["outcome"], "stratum": c["stratum"]}
            if c["modality"] == "대화형":
                trng = random.Random(f"{args.seed}|{c['domain']}|{c['split']}|{c['source_id']}")
                t = pick_target(c["utts"], trng, c["need_charge"])
                if t is None:
                    raise SystemExit(f"평가할 턴 없음: {iid}")
                utts = c["utts"]
                item.update({"context": utts[:t], "target": utts[t], "after": utts[t + 1:t + 3], "target_index": t, "n_utts": len(utts)})
                man.update({"turn_index": t, "n_utts": len(utts), "target_sha1": sha1(utts[t]["text"]),
                            "has_charge_in_target": "<CHARGE>" in utts[t]["text"]})
            else:
                item.update({"doc": c["doc"], "citations": c["citations"]})
                man.update({"answer_sha1": sha1(c["doc"]["a"]), "n_citations": len(c["citations"]),
                            "citations": [x["law"] + (" " + x["art"] if x["art"] else "") for x in c["citations"]]})
            items.append(item)
            manifest.append(man)

    # 4) 기존 표본과 비교
    man_path = out / "pilot_samples.jsonl"
    new_lines = [json.dumps(m, ensure_ascii=False) for m in manifest]
    new_hash = sha1("\n".join(new_lines))
    if man_path.exists():
        old_hash = sha1("\n".join(l for l in man_path.read_text(encoding="utf-8").splitlines() if l.strip()))
        if old_hash != new_hash and not args.force:
            raise SystemExit("기존 pilot_samples.jsonl과 표본이 다릅니다. 의도한 변경이면 --force로 다시 실행하세요.")
    man_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    # 5) 도구 만들기 (상담 결과·층 정보는 넣지 않는다 — 평가자 눈가림)
    meta = {"set_id": SET_ID, "seed": args.seed, "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "rubric_version": rubric_version, "rubric_md": rubric_md, "samples_sha1": new_hash,
            "counts": {"1": sum(1 for x in items if x["round"] == 1), "2": sum(1 for x in items if x["round"] == 2)}}
    payload = json.dumps({"meta": meta, "items": items}, ensure_ascii=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    tpl = Path(args.template).read_text(encoding="utf-8")
    if "__KOCEF_DATA__" not in tpl:
        raise SystemExit("템플릿에 __KOCEF_DATA__ 자리가 없습니다.")
    (out / "pilot_labeling.html").write_text(tpl.replace("__KOCEF_DATA__", payload), encoding="utf-8")

    # 6) 요약
    def cnt(rnd, pred):
        return sum(1 for m in manifest if m["round"] == rnd and pred(m))
    for rnd in (1, 2):
        print(f"[R{rnd}] 전체 {cnt(rnd, lambda m: True)} · 대화형 {cnt(rnd, lambda m: m['modality'] == '대화형')} · 문서형 {cnt(rnd, lambda m: m['modality'] == '문서형')}"
              f" · 만족 {cnt(rnd, lambda m: m['상담결과'] == '만족')} · 금액마스킹 {cnt(rnd, lambda m: m.get('has_charge_in_target'))}"
              f" · 인용 {cnt(rnd, lambda m: m.get('n_citations', 0) > 0)} · 이관 {cnt(rnd, lambda m: m['stratum'].endswith('이관'))}")
    print(f"기준서 v{rubric_version} · 표본 해시 {new_hash[:12]} · 출력 {out}")


if __name__ == "__main__":
    main()
