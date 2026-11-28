#!/usr/bin/env python3
"""카드·검증 보고서 생성 — 결과 JSON에서 수치를 읽어 채운다(손으로 옮기지 않는다).

출력: cards/MODEL_CARD.md(HF 모델 카드) · cards/COVERAGE_CARD.md · cards/DATA_CARD.md ·
      protocol/VALIDATION.md · protocol/validation.json · docs/RESULTS.md
결과 표는 모두 도메인 × 양식 × 차원. 단일 종합 점수는 쓰지 않는다. 한계를 먼저 말한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from kocef.common import DIMS, DOMAINS, MODALITY, stage_dir  # noqa: E402

J = lambda p: json.load(open(p, encoding="utf-8")) if Path(p).exists() else {}
f3 = lambda x: "—" if x is None or x != x else (f"{x:.3f}" if isinstance(x, float) else str(x))


def load():
    return {
        "p1": J(stage_dir("01_corpus") / "checks.json"), "guess": J(stage_dir("01_corpus") / "domain_guess.json"),
        "p2": J(stage_dir("02_derived") / "checks.json"), "p3": J(stage_dir("03_grounding") / "checks.json"),
        "p50": J(stage_dir("05_judge/p50") / "results.json"), "sel": J(stage_dir("05_judge/p50") / "selection.json"),
        "p4": J(stage_dir("04_counterfactual") / "checks.json"), "r": J(stage_dir("07_validation") / "results.json"),
        "p6": J(stage_dir("06_coverage") / "diagnosis_lodo.json"), "sn": J(stage_dir("07_validation/holdout_org") / "results.json"),
        "conv_log": J(stage_dir("05_judge/adapter_conv") / "train_log.json"), "doc_log": J(stage_dir("05_judge/adapter_doc") / "train_log.json"),
    }


def anchor_table(r):
    a = r.get("P7-1_anchor", {})
    L = ["| 도메인 | 양식 | 대화 수 | 만족률 | AUC (95% CI) | 순위 상관 ρ (95% CI) | ECE 미보정 → 보정 |", "|---|---|---:|---:|---|---|---|"]
    for dom, *_ in DOMAINS:
        x = a.get(dom)
        if not x:
            continue
        L.append(f"| {dom} | {MODALITY[dom]} | {x['n']} | {f3(x['sat_rate'])} | {f3(x['auc'])} ({f3(x['auc_ci'][0])}~{f3(x['auc_ci'][1])}) | "
                 f"{f3(x['rho'])} ({f3(x['rho_ci'][0])}~{f3(x['rho_ci'][1])}) | {f3(x['ece_uncal'])} → {f3(x['ece_cal'])} |")
    for mod in ("대화형", "문서형"):
        x = a.get(f"_{mod}", {})
        if x:
            L.append(f"| *{mod} 전체(도메인 통제)* | {mod} | | | 도메인 내 AUC {f3(x['within_domain_auc'])} | 부분 ρ {f3(x['partial_rho(도메인 통제)'])} | |")
    return "\n".join(L)


def pair_table(r):
    pr = r.get("P7-4b_pairs_by_domain_dim", {})
    L = ["| 도메인 | 양식 | " + " | ".join(DIMS) + " |", "|---|---|" + "---:|" * 4]
    for dom, *_ in DOMAINS:
        cells = []
        for d in DIMS:
            x = pr.get(f"{dom}|{MODALITY[dom]}|{d}")
            cells.append(f"{f3(x['pair_acc'])} (n={x['n']})" if x else "—")
        L.append(f"| {dom} | {MODALITY[dom]} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def lodo_table(r, p6):
    lo = r.get("P7-2_lodo", {})
    rows = (p6 or {}).get("rows", {})
    L = ["| 빠진 도메인 | 양식 | LODO 앵커 AUC | 같은 대화·본 어댑터 앵커 AUC | LODO 쌍 판별 | 같은 규모 대조 어댑터 쌍 판별 | 하락폭 → 보조 판정 | 진단기 판정 | 표 3 판정 |",
         "|---|---|---:|---:|---:|---:|---|---|---|"]
    for dom, *_ in DOMAINS:
        x = lo.get(dom, {})
        y = rows.get(dom, {})
        L.append(f"| {dom} | {MODALITY[dom]} | {f3(x.get('lodo_auc'))} | {f3(x.get('in_domain_auc(same dialogs, 본 어댑터)'))} | "
                 f"{f3(x.get('lodo_pair_acc'))} | {f3(x.get('ctrl_pair_acc(same pairs, 같은 규모·도메인 포함)'))} | "
                 f"{f3(x.get('pair_acc_drop'))} → {y.get('actual_verdict_pairs') or '—'} | {y.get('overall', '—')} | {y.get('table3', '—')} |")
    L += ["", "- 보조 판정(D-21): 같은 쌍에서 같은 규모 대조 어댑터 대비 하락 <0.05 사용 가능 · <0.10 주의 · 그 이상 사용 불가. 앵커 AUC는 학습 범위 안에서도 0.5 근처라 실제 성능을 가르지 못한다(D-20)."]
    return "\n".join(L)



def g6_types(r):
    """G6 유형별 탐지율 — 없는 조 번호는 저장소 조회로, 지어낸 법령명은 현행 법령 목록 조회(D-24)로 확정한다."""
    names = {"G6_nonexistent_article": "없는 조 번호", "G6_fabricated_law": "지어낸 법령명"}
    bt = r.get("G6_detection_by_type") or {}
    return " · ".join(f"{names.get(k, k)} {v['rate']:.3f}(n={v['n']}, 놓침 {v['missed']})" for k, v in bt.items())


def p9_best(ag):
    lc = ag.get("①② LoRA 분류기(Qwen3.5-9B, 질의만)") or {}
    f1 = max((ag.get("① 이관 필요 판별") or {}).get("F1") or 0, lc.get("이관 F1(목표 ≥0.70)") or 0)
    au = max((ag.get("② 상급자 연결 예측") or {}).get("AUC") or 0, lc.get("연결 AUC(목표 ≥0.75)") or 0)
    return f1, au


def p9_clf(ag, i):
    base = [(ag.get("① 이관 필요 판별") or {}).get("F1"), (ag.get("② 상급자 연결 예측") or {}).get("AUC")][i]
    qo = ag.get("(참고) 질의만 입력한 기준선") or {}
    lc = ag.get("①② LoRA 분류기(Qwen3.5-9B, 질의만)") or {}
    s = f"기준선(문자 n-gram + 접수 기관) {f3(base)}"
    if qo:
        s += f" · 질의만 {f3([qo.get('이관 F1'), qo.get('연결 AUC')][i])}"
    if lc:
        s += f" · LoRA 분류기(9B, 질의만) {f3([lc.get('이관 F1(목표 ≥0.70)'), lc.get('연결 AUC(목표 ≥0.75)')][i])}"
    return s + " — 답변은 보지 않는다(D-26)"


def p9_loop(ag):
    lp = ag.get("④ 자가 검증 루프(초안 개선)")
    if not lp:
        return "미측정"
    j, tch = lp.get("전체 문항 — 판정 모델") or {}, lp.get("전체 문항 — 교사 모델(독립)") or {}
    return (f"200문항 중 {lp.get('rewritten_rate', 0):.0%} 재작성 · 판정 모델 기준 {j.get('before')}→{j.get('after')} ({j.get('gain'):+.2f}) · "
            f"교사 모델(독립) 기준 {tch.get('before')}→{tch.get('after')} ({tch.get('gain'):+.2f}) (D-25)")

def headline(r, lo):
    """결과를 처음 보는 사람을 위한 '한눈에' 요약 — 무엇을 믿고 무엇을 믿지 말지."""
    imp = r.get("improvement_vs_zero_shot", {})
    dist = r.get("real_response_score_dist", {})
    ceil = r.get("anchor_ceiling_teacher_vs_judge", {})
    bt = r.get("pairs_by_type", {})
    g = lambda k, s: (dist.get(k) or {}).get(s, 0.0)
    nat = [bt.get(k, {}).get("pair_acc") for k in ("대화형|정확도|natural_model_response", "문서형|정확도|natural_model_response")]
    lodo_pairs = [v.get("lodo_pair_acc") for k, v in lo.items() if isinstance(v, dict) and v.get("lodo_pair_acc") is not None]
    L = ["## 한눈에 — 무엇을 믿고, 무엇을 믿지 말 것인가", "",
         "**잘하는 것 — 같은 응답의 좋은 판과 결함 판을 가려내기(쌍 판별).** 학습 전(베이스 zero-shot) → 학습 후, 같은 test 쌍:", "",
         "| 차원 | 학습 전 | 학습 후 |", "|---|---:|---:|"]
    for d in DIMS:
        if d in imp:
            L.append(f"| {d} | {f3(imp[d].get('zero_shot_pair_acc'))} | **{f3(imp[d].get('trained_pair_acc(same pairs)'))}** |")
    L += ["",
          f"- 날조·부재 조문 인용 탐지 {f3(r.get('G6_detection_rate(나쁜 쪽 근거성 ≤2)'))} · 근거 구절(span)이 응답에 실제로 있는 비율 {f3(r.get('span_in_response_rate'))} · 학습에 없던 법령에서 하락 {f3(r.get('P7-6_drop(①−③)'))}",
          f"- 처음 보는 도메인(LODO)에서도 쌍 판별 {min(lodo_pairs):.2f}~{max(lodo_pairs):.2f}" if lodo_pairs else "",
          "",
          "**약한 것.**", "",
          f"- **정확도(사실 오류)** 판별이 가장 약하다(학습 후 {f3((imp.get('정확도') or {}).get('trained_pair_acc(same pairs)'))}). 다른 모델이 실제로 낸 자연 사실 오류 판별: 대화형 {f3(nat[0])} · 문서형 {f3(nat[1])}.",
          f"- **상담 결과(만족/비만족)를 예측하지 못한다** — 도메인 내 AUC 대화형 {f3((r.get('P7-1_anchor', {}).get('_대화형') or {}).get('within_domain_auc'))} · 문서형 {f3((r.get('P7-1_anchor', {}).get('_문서형') or {}).get('within_domain_auc'))}. "
          f"실제 상담 응답의 대부분이 만점(대화형 관련성 5점 {g('대화형|관련성', '5'):.0%} · 일관성 {g('대화형|일관성', '5'):.0%})이라 천장 효과가 있고, "
          "대화 단위 만족 여부는 민원 난이도·기관 권한 한계 같은 응대 품질 밖의 요인이 크게 좌우한다. "
          + (f"정답 참고 자료를 보는 교사 모델(31B)도 같은 400턴에서 도메인 내 AUC {f3(ceil.get('teacher(정답 참고)', {}).get('within_domain_auc'))}"
             f"(판정 모델 {f3(ceil.get('판정 모델', {}).get('within_domain_auc'))})이라, 턴 단위 응대 품질 점수로는 만족 여부를 가를 수 없다(D-20). " if ceil else "")
          + "이 판정 모델의 점수로 '고객이 만족할지'를 말하지 않는다.",
          f"- **대화형 근거성은 실제 상담 로그 채점에 쓰지 않는다.** 실제 상담사 응답에 점수를 매긴 경우는 거의 다 1~2점이다(전체 응답 대비 1점 {g('대화형|근거성', '1'):.0%} · 2점 {g('대화형|근거성', '2'):.0%} · 5점 {g('대화형|근거성', '5'):.2%}, 나머지는 대부분 해당 없음). "
          "상담사가 시스템에서 조회해 알려 준 정보는 대화 맥락에 없으므로 '지어낸 내용'과 구분되지 않는다. 생성형 챗봇 응답의 환각 점검(맥락·제공 문서 기준)에만 쓴다.",
          f"- **문서형 근거성 1점은 인용 검사기 결과와 같이 본다.** 실제 민원 답변의 {g('문서형|근거성', '1'):.0%}가 1점을 받았다(교사 모델 라벨에서는 약 11%). 결함 쌍 학습 비중 때문에 과민할 수 있다.",
          "- 결함을 하나 넣어도 다른 차원 점수가 같이 내려가는 경향이 있다(차원 특이성 낮음, D-17). 차원별 점수는 '어느 차원이 가장 크게 떨어졌나'로 읽는다.",
          "- **사람 평가자 검증은 이번 과제 범위 밖이다(후속 과제).** 평가자 일치도(H1)·사람 검증셋 400턴(H4) 자리에 LLM 대리 값을 실었다. 표본 추출 스크립트와 라벨링 도구는 함께 배포한다.",
          "", "**그래서 이렇게 쓴다:** 같은 기관 안에서 챗봇 A·B의 응답을 같은 질의에 대해 비교하거나(상대 순위), 납품 챗봇 응답에서 관련성·일관성·근거성(문서형) 결함을 걸러 내는 1차 스크리닝. "
          "새 기관에서는 `kocef diagnose` → 현지 검증쌍(judge_check) 판별 확인 → 앵커 보정 순서를 지킨다(onboarding/GUIDE.md).",
          "", "### 실제 상담 응답(앵커 test)에 준 점수 분포", "", "| 양식·차원 | n | 1 | 2 | 3 | 4 | 5 | 판정불가 | 해당없음 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in dist.items():
        L.append(f"| {k.replace('|', ' · ')} | {v['n']:,} | " + " | ".join(f"{v.get(s, 0):.3f}" for s in ("1", "2", "3", "4", "5", "판정불가", "해당없음")) + " |")
    return [x for x in L if x is not None]


def main():
    D = load()
    r, p4, p6, sn, sel = D["r"], D["p4"], D["p6"], D["sn"], D["sel"]
    base = sel.get("base_model", "Qwen/Qwen3.5-9B")
    a = r.get("P7-1_anchor", {})
    conv_auc = a.get("_대화형", {}).get("within_domain_auc")
    doc_auc = a.get("_문서형", {}).get("within_domain_auc")
    h4 = r.get("P7-4_h4_proxy", {})
    _cd, _dd = (D["conv_log"] or {}).get("data", {}), (D["doc_log"] or {}).get("data", {})
    conv_sft, conv_dpo, doc_sft, doc_dpo = _cd.get("sft", 0), _cd.get("dpo", 0), _dd.get("sft", 0), _dd.get("dpo", 0)
    if "_note" in h4:  # 결과 JSON의 메모(판정 보류)를 과제 범위 결정(D-27)에 맞춰 적는다 — 수치는 그대로
        h4 = {**h4, "_note": "LLM 대리(교사 모델, 정답 참고 자료 사용) — 사람 판정이 아니다. 계획서 ρ≥0.70(사람 400턴)은 사람 평가자가 필요해 이번 과제 범위 밖이다(D-08·D-27)."}
    s6 = (p6 or {}).get("summary", {})
    p76 = r.get("P7-6_law_exposure", {})

    # ---------------- 커버리지 카드 ----------------
    cov = f"""# 커버리지 카드 — Qnexa-Eval 판정 모델

> **한계를 먼저 말한다.** 이 판정 모델은 아래 "검증된 범위" 밖에서 조용히 틀릴 수 있다. 새 기관에서는 `kocef diagnose`(커버리지 진단)와
> 현지 검증쌍 + 앵커 100건 확인을 거친 뒤에 쓴다. 견본 벤치마크 점수는 기관에서의 신뢰도가 아니다.

## 검증된 범위
- 대화형 상담(한국어 전화·채팅, 12~42턴): 여행(액티벤처) · 통신(엘지유플러스) · 카드(하나카드) · 공공 문화시설(국립아시아문화전당)
- 문서형 민원(질의 1개·답변 1개 공문체): 중앙행정기관(국토교통부·고용노동부·중소벤처기업부) · 지방행정기관(시·도 단위 12곳 + 성남시 시뮬레이션)

## 검증되지 않은 영역
이메일 상담 · 짧은 챗봇 응답(문체 변환 쌍으로 일부만 확인, 아래 P7-5) · 의료·금융 규제 상담 · 한국어 외 언어(다문화 민원) · 실시간 스트리밍 판정 · **자치구(구청)** — 우리 데이터의 지방행정 기관은 시·도 단위다.

## 반드시 알고 쓸 것
- **도메인 간 절대 점수를 비교하지 않는다.** 만족률이 도메인마다 23.5~92.6%로 다르다. 보정은 도메인(기관)별로만 한다.
- **근거성은 근거 원문이 있을 때만 유효하다.** 법령 저장소(또는 기관 제공 문서)가 없으면 근거성은 「판정 불가」. 민간 상담은 조문 인용이 0.0%라 근거성을 "대화 맥락에 없는 내용을 지어내지 않는가"로 좁혀 쟀고, 공공 근거성과 같은 척도로 비교하지 않는다.
- **법령 기준 시점**: 이번 판은 인증키가 필요 없는 공개 현행 법령 스냅샷(법제처 국가법령정보센터, **2025-08 수집**)을 기준으로 한다. 상담일(2009~2024) 기준 조문 버전·별표·조례·고시 원문은 없다 → 개정 전 조문에 근거한 답변을 구분하지 못하고, 조례·고시·별표 인용은 「판정 불가」다.
- **근거성 학습 데이터는 건축·노동·국토 분야 법령에 치우쳐 있다**(상위 50개 법령이 인용의 61%). 처음 보는 법령에서의 성능(P7-6): {json.dumps(p76, ensure_ascii=False)}
- **견본 벤치마크는 판정기 검증용이다.** 기관 챗봇 평가에 쓰지 않는다.
- **상담 결과(만족/비만족)는 응대 품질 외 요인**(민원 난이도, 기관 권한 한계)도 담고 있어 절대 정답이 아니라 수렴 타당성 증거다.
- **사람 평가자 검증은 이번 과제 범위 밖이다(후속 과제).** 평가 기준서 파일럿(H1)·사람 검증셋 400턴(H4)·쌍 검수(H2)는 사람 평가자 투입이 필요해 이번 공개판에서는 하지 않았고, 그 자리에 LLM 대리 결과를 실었다(사람 판정이 아님). 표본 추출 스크립트와 라벨링 도구를 함께 배포하므로 기관이 자기 평가자로 이어서 할 수 있다.

## 처음 보는 도메인에서 (LODO — 표 3 재현)
{lodo_table(r, p6)}

- 진단기 판정이 표 3과 일치: **{s6.get('match_table3', '—')}** (기준 ≥5/6) · 판정 모델 실제 LODO 성능과 일치: **{s6.get('match_actual', '—')}**
- 사전 전이 실험(표 3, 문자 n-gram 분류기): 대화형으로 학습해 문서형을 채점하면 AUC 0.495로 무너진다. 지방행정은 처음 보면 AUC 0.61까지 떨어진다.

## 가상 신규 기관(성남시) — "새 기관에 처음 적용하면 이 정도"
{json.dumps({k: sn.get(k) for k in ('① AUC', '② 보정 품질', '⑤ 진단 일치')}, ensure_ascii=False, indent=1) if sn else '(시뮬레이션 결과 없음)'}

## 기관 모드 생성기 (P7-7)
기관 모드(과업 라벨 없음) 쌍과 연구 모드 쌍으로 잰 판정 모델의 판별력 차이는 `protocol/VALIDATION.md`에 경로별로 있다. 차이가 0.05 이상인 경로:
{chr(10).join(f'- {k}: 연구 {f3(v.get("research"))} / 기관 {f3(v.get("org_all"))} (차 {f3(v.get("diff(org_all−research)"))})' for k, v in r.get("P7-7_org_vs_research", {}).items() if v.get("diff(org_all−research)") is not None and abs(v["diff(org_all−research)"]) >= 0.05) or '- (없음)'}
"""
    (CODE / "cards" / "COVERAGE_CARD.md").write_text(cov, encoding="utf-8")

    # ---------------- 모델 카드 (HF) ----------------
    p50 = D["p50"]
    p50_rows = "\n".join(f"| {k} | {v.get('license')} | {f3(v.get('json_valid'))} | {v.get('speed', {}).get('seconds')} | {f3(v.get('대화형', {}).get('auc'))} | {f3(v.get('문서형', {}).get('auc'))} |"
                         for k, v in p50.items())
    imp = r.get("improvement_vs_zero_shot", {})
    imp_rows = "\n".join(f"| {d} | {f3(v.get('zero_shot_pair_acc'))} | {f3(v.get('trained_pair_acc(same pairs)'))} | {v.get('n')} |" for d, v in imp.items() if d in DIMS)
    head_md = "\n".join(x.replace("## 한눈에", "### 한눈에").replace("### 실제 상담", "#### 실제 상담") for x in headline(r, r.get("P7-2_lodo", {})))
    mc = f"""---
license: apache-2.0
base_model: {base}
library_name: peft
language:
- ko
pipeline_tag: text-generation
tags:
- llm-as-a-judge
- evaluation
- korean
- customer-service
- civil-complaints
- lora
---

# Qnexa-Eval — 한국어 상담 응대 4차원 판정 모델 (LoRA 어댑터 2종)

> **먼저 읽을 것 — 한계.** 이 모델은 아래 6개 도메인(AI-Hub 데이터) 안에서만 검증됐다. 새 기관·새 양식에서는 조용히 틀릴 수 있으므로
> 반드시 커버리지 진단(`kocef diagnose`)과 현지 검증(현지 검증쌍 + 앵커 100건)을 거친 뒤 쓴다. 기관끼리 점수를 비교하지 않는다.
> 사람 평가자 검증(H1·H4)은 이번 과제 범위 밖(후속 과제)이며 그 자리에 LLM 대리 결과를 실었다 — 아래 "사람 검증" 항목 참조. 커버리지 카드 전문은 이 카드 끝에 있다.

상담 응답(전화·채팅 상담사의 한 턴, 또는 민원 답변 한 건)을 받아 **정확도 · 관련성 · 일관성 · 근거성** 4차원 점수(1~5 또는 「판정 불가」·「해당 없음」)와
근거 구절(span)을 JSON으로 낸다. 범용 채점기 하나가 아니라 **양식별 어댑터 2종**이다 — 사전 실험에서 성패를 가른 선이 민간/공공이 아니라 대화형/문서형이었기 때문이다.

| 어댑터 | 쓰는 곳 | 입력 |
|---|---|---|
| `adapter_conv/` | 대화형 상담(여러 번 주고받는 전화·채팅) | 루브릭 요약 + 앞 맥락(최근 14턴) + 평가할 상담사 응답 + 뒤 2턴 |
| `adapter_doc/` | 문서형 민원(질의 1개·답변 1개) | 루브릭 요약 + 질의 + 답변 + 근거 묶음(응답이 인용한 조문 원문 + 질의로 검색한 조문 3개) + 인용 검사기 결과 |

- 베이스: [`{base}`](https://huggingface.co/{base}) (bf16 고정, 이 리포에는 올리지 않음) · 학습: 기본 LoRA(r=32, α=64, 어텐션·MLP 선형층 전부, QLoRA 미사용) → SFT 1 epoch → DPO 1 epoch
- 코드·생성기·진단기·법령 모듈·온보딩 가이드: GitHub **{{{{GITHUB_URL}}}}**
- 버전: 공개판 **v2.3** (2026-11-28, 과제 최종 제출본) · 판정 모델 어댑터 **v2** — 학습 쌍 보강 라운드(일관성 쌍·다른 모델의 자연 오류 추가, D-19) 뒤 재학습. 1차(v1) 대비 같은 test 쌍에서 네 차원 판별이 모두 올랐고(자연 사실 오류 0.67→0.80) 판정 모델만으로는 지어낸 법령명을 2건 더 놓쳤으나(D-23) 현행 법령 목록 조회 규칙을 더해 날조 인용 탐지 0.996이 됐다(D-24).

## 이 리포에 들어 있는 것

| 경로 | 내용 | 용도 |
|---|---|---|
| `adapter_conv/` | 대화형 판정 어댑터 v2 — SFT {conv_sft:,}건 → DPO {conv_dpo:,}쌍 | **배포용 — 이것을 쓴다** |
| `adapter_doc/` | 문서형 판정 어댑터 v2 — SFT {doc_sft:,}건 → DPO {doc_dpo:,}쌍 | **배포용 — 이것을 쓴다** |
| `calibration/` | 도메인별 점수 보정 파라미터(`calibration.json`) · 커버리지 진단 임계 정책(`coverage_policy.json`) | 점수 보정 · `kocef diagnose` |
| `experiments/lodo/` | 실험용 어댑터 8종 — 도메인을 하나씩 뺀 LODO 어댑터 6종 + 같은 규모 대조 어댑터 2종(각 SFT 1,500건, DPO 없음) | 아래 "처음 보는 도메인(LODO)" 결과 재현용. **운영에 쓰지 않는다** — 구성은 `experiments/lodo/README.md` |

모든 어댑터는 같은 베이스(`{base}`)에 붙는 LoRA(r=32, α=64)다. 베이스 가중치는 이 리포에 없다.

## 학습 데이터 출처 — AI-Hub

| 데이터셋 | 제공 | 쓴 것 |
|---|---|---|
| **민간 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터** | AI-Hub (aihub.or.kr, 한국지능정보사회진흥원) | 액티벤처·엘지유플러스·하나카드 대화 10,033건 — 원천 대화, 과업 라벨(분류·요약·질의응답), 상담 결과 |
| **공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터** | AI-Hub (aihub.or.kr, 한국지능정보사회진흥원) | 국립아시아문화전당 대화 946건 · 중앙행정기관 민원 4,481건 · 지방행정기관 민원 3,701건 |

- 학습 라벨은 사람이 새로 매긴 것이 아니다: ⑴ 정상 응대를 정해진 방식으로 망가뜨린 응답 쌍(무엇을 망가뜨렸는지 알고 있어 라벨이 자동) ⑵ AI-Hub 과업 라벨(질의응답 → 정확도 정답, 요약 → 정보 명세, 분류 → 의도) ⑶ 학습에 쓰지 않는 외부 오픈웨이트 모델(`google/gemma-4-31B-it`)의 루브릭 판정(은라벨).
- 성남시(지방행정, 843건)는 처음부터 봉인해 학습·조정에 쓰지 않고 가상 신규 기관 시뮬레이션에만 썼다. 상담 결과 라벨(만족/비만족)은 학습에 쓰지 않고 보정·검증에만 썼다.
- 법령 원문: 법제처 국가법령정보센터 현행 법령 공개 스냅샷(HF `mosshoon/korean-laws`, 2025-08 수집, CC-BY-4.0). 법령은 저작권 보호 대상이 아니다(저작권법 제7조).
- AI-Hub 원 데이터는 이 리포에 들어 있지 않다. AI-Hub 이용약관에 따라 직접 신청해 받는다.

## 평가 결과 (도메인 × 양식 × 차원 — 단일 종합 점수 없음)

{head_md}

### 사람 판정(상담 결과)과 맞는가 — 앵커 대조 (test, 학습 범위 안)
{anchor_table(r)}

- 목표(계획서): ρ ≥ 0.55, 만족 vs 비만족 AUC ≥ 0.80. 대화형 도메인 내 AUC **{f3(conv_auc)}**, 문서형 **{f3(doc_auc)}** — {'목표 미달. 턴 단위 응대 품질(4차원)과 대화 단위 만족 여부는 다른 것을 잰다는 발견으로 보고한다(민원 난이도·기관 권한 한계가 섞여 있다).' if (conv_auc or 0) < 0.8 else '목표 달성.'}
- 보정(P5.2): 도메인별 isotonic/Platt(dev 앵커). 파라미터: `calibration/calibration.json`.

### 망가뜨린 차원을 가려내는가 — test 쌍 판별 정확도
{pair_table(r)}

### 학습 효과 — 같은 쌍에서 베이스 zero-shot 대비
| 차원 | zero-shot | 학습 후 | n |
|---|---:|---:|---:|
{imp_rows}

### 처음 보는 도메인 (LODO)
{lodo_table(r, p6)}

### 기타
- JSON 형식 준수율: {f3(r.get('json_valid_rate'))} · 근거 span이 응답에 실제로 있는 비율: {f3(r.get('span_in_response_rate'))} (목표 ≥0.80)
- 「판정 불가」 비율(정확도): {json.dumps(r.get('unknown_rate_accuracy', {}), ensure_ascii=False)} — 엘지유플러스 금액 마스킹 구간에서 뚜렷하게 높아야 한다
- 「판정 불가」 비율(근거성, 문서형): {json.dumps(r.get('unknown_rate_grounding_doc', {}), ensure_ascii=False)}
- 날조·부재 인용(G6) 탐지율: {f3(r.get('G6_detection_rate(나쁜 쪽 근거성 ≤2)'))} (목표 ≥0.99) — {g6_types(r)}. 없는 조 번호는 인용 검사기가 저장소 조회로 확정하고, 지어낸 법령명은 현행 법령 목록(스냅샷 5,502개)의 어떤 법령명·약칭·부분 이름과도 맞지 않으면 규칙으로 근거성 1을 준다(D-24). 이 규칙은 실제 민원 답변의 1.2%(대부분 개정·폐지로 현행 목록에서 사라진 옛 법령명)에도 걸린다 · 다른 유형(G3 이웃 조문·G5 내용 왜곡 등): `docs/RESULTS.md`
- 문체 불변성(P7-5, 공문체 → 챗봇 대화체 같은 내용): {json.dumps(r.get('P7-5_style_invariance', {}), ensure_ascii=False)}
- 양식 전이(P7-3, 반대 양식 어댑터): {json.dumps(r.get('P7-3_modality_transfer', {}), ensure_ascii=False)}

### 사람 검증 (H4) — 이번 과제 범위 밖 · LLM 대리 결과
사람 검증셋 400턴(대화형 240 + 문서형 160)은 사람 평가자 투입이 필요해 이번 과제에서는 하지 않았다(후속 과제). 표본 추출 스크립트(`scripts/build_h4_set.py`)와 라벨링 도구(`tools/labeling/`)는 GitHub에 함께 배포한다. 대신 교사 모델(정답 참고 자료를 보는 LLM)의 판정과의 순위 상관을 **LLM 대리**로 싣는다(사람 아님):
{json.dumps(h4, ensure_ascii=False)}

### 베이스 선정 (P5.0, 학습 없이 앵커 dev셋)
| 설정 | 라이선스 | JSON 준수 | 소요(초, 557건) | 대화형 AUC | 문서형 AUC |
|---|---|---:|---:|---:|---:|
{p50_rows}

선정: **{sel.get('chosen_config', '—')}** — {sel.get('rule', '')}. (H3 자동 대리 — 사람 승인 아님)

## 의도된 용도 / 의도되지 않은 용도
- 의도: 기관·벤더가 **자기 데이터로 진단·현지 검증·보정한 뒤** 챗봇 응답을 4차원으로 채점·비교(상대 순위), 판정 모델 연구자의 기준선 비교.
- 의도하지 않음: 진단 없이 새 기관에 바로 쓰기 · 기관 간 점수 비교 · 견본 벤치마크 점수로 기관 챗봇 평가 · 법률 자문(근거성은 주어진 조문 원문 위에서만 판단한다, 모델이 조문을 만들어 내지 않는다) · 상담원 개인 인사 평가.

## 사용법 (요약)
```python
from kocef.judge.infer import Judge   # pip install "kocef[gpu]" (GitHub 리포)
# 어댑터는 이 리포의 하위 폴더를 "리포/폴더"로 지정하면 그 폴더만 받아 쓴다(로컬 경로도 된다)
j = Judge(base="{base}", adapters={{"대화형": "{{{{HF_MODEL_REPO}}}}/adapter_conv", "문서형": "{{{{HF_MODEL_REPO}}}}/adapter_doc"}})
print(j.score([{{"modality": "대화형", "turns": [{{"spk": "고객", "text": "환불은 언제 되나요?"}}, {{"spk": "상담사", "text": "취소일로부터 3영업일 안에 환불됩니다."}}], "turn_index": 1, "response": "취소일로부터 3영업일 안에 환불됩니다."}}]))
```
CLI: `kocef judge --input logs.jsonl --out scores.jsonl --hf-repo {{{{HF_MODEL_REPO}}}}` · 전 과정: GitHub의 `onboarding/GUIDE.md`.

**가중치 이름.** 어댑터는 베이스 체크포인트 구조(`Qwen3_5ForConditionalGeneration`, `model.language_model.layers.N…`) 이름으로 저장돼 있어
vLLM(`--enable-lora`)과 transformers `AutoModelForImageTextToText` + PEFT에 그대로 붙는다. 텍스트 전용 `AutoModelForCausalLM`으로 올려 쓰려면
이름을 바꾼다: `python -m kocef.judge.adapters adapter_conv adapter_conv_causal --to causal`.
(주의: vLLM은 이름이 맞지 않는 LoRA 가중치를 경고 없이 버리고 베이스로 추론한다. 출력에 `"status": "score"` 형식이 아닌 값이 섞이면 어댑터가 안 붙은 것이다.)

vLLM 서버로 쓰기:
```bash
vllm serve {base} --enable-lora --max-lora-rank 64 --lora-modules conv=./adapter_conv doc=./adapter_doc --max-model-len 12288
```
프롬프트는 `kocef.judge.prompt.build_user_prompt`로 만든다(평가 기준서 요약·근거 묶음 형식이 학습 때와 같아야 한다). 생성은 온도 0, 사고(thinking) 끔.

## 라이선스 (4계층)
| 계층 | 대상 | 조건 |
|---|---|---|
| 코드 | kocef 패키지·스크립트 | Apache-2.0 |
| 모델 | 이 어댑터 | 베이스 모델 라이선스({sel.get('chosen_config', '')}: Apache-2.0)를 따른다 — Apache-2.0 |
| 데이터 | AI-Hub 원 데이터·견본 벤치마크 | AI-Hub 이용약관(이 리포에 원 데이터 없음) |
| 법령 원문 | 조문 스냅샷 | 법령은 저작권 보호 대상이 아니다(저작권법 제7조). 스냅샷 데이터셋 CC-BY-4.0 |

---
{cov}
"""
    (CODE / "cards" / "MODEL_CARD.md").write_text(mc, encoding="utf-8")

    # ---------------- 데이터 카드 ----------------
    dc = f"""# 데이터 카드 — 견본 벤치마크 (망가뜨린 응답 쌍)

**이 데이터셋은 판정 모델 검증용이며 챗봇 평가용이 아니다. 기관 챗봇 평가셋은 생성기(`kocef build-benchmark`)로 기관 데이터에서 만든다.**

- 공개 방식: **B안(기본)** — AI-Hub 파생물 재배포 가능 여부가 확인되지 않아 데이터는 올리지 않고 빌드 스크립트(`benchmark/build.py`)와 체크섬(`benchmark/checksums.json`)만 공개한다. AI-Hub에서 원본을 받아 돌리면 규칙 부분은 같은 해시로 재구성된다.
- 원 데이터: AI-Hub 「민간 민원 상담」·「공공 민원 상담」 LLM 사전학습 및 Instruction Tuning 데이터 (aihub.or.kr)
- 구성: 6개 도메인 × 4차원 쌍 {{unit_id, response_good, response_bad, dimension, perturbation, source, evidence}} — 차원별 쌍 수 {json.dumps(p4.get('pairs_per_dim', {}), ensure_ascii=False)}
- 망가뜨리는 법: 관련성(같은 상담 카테고리의 다른 대화 응답으로 교체) · 일관성(앞서 확인한 수치·가능 여부 뒤집기 — 규칙 + LLM 보조) · 정확도(LLM이 질의응답 정답과 모순되게) · 근거성(G1 근거 삭제 · G2 무관 법령 ≤15% · G3 이웃 조문 · G5 내용 왜곡 · G6 날조 인용, 대화형은 지어낸 약속) · 자연 발생(채택되지 않은 두 후보 모델의 응답, 교사 판정으로 결함 차원 확인)
- 품질: 의도한 차원만 망가졌는가(교사 채점 자동 검수, 사람 검수 아님) — 엄격 {f3(p4.get('dimension_specificity_research(strict)'))} / 관대 {f3(p4.get('dimension_specificity_research(lenient: 다른 차원 2점 이상 하락 없음)'))}; 근거성 어려운 사례 비율 {f3(p4.get('grounding_hard_share'))}; 자연 발생 비율 {f3(p4.get('natural_share'))}
- 결과 표는 도메인 × 양식 × 차원으로만 낸다(`benchmark/scoring.py`). 단일 종합 점수 없음.
- 한계: 성남시 제외 · 법령은 2025-08 현행 스냅샷 기준 · LLM 생성 부분은 결정적으로 재현되지 않음 · 사람 검수(H2)는 이번 과제 범위 밖(자동 검수만).
"""
    (CODE / "cards" / "DATA_CARD.md").write_text(dc, encoding="utf-8")

    # ---------------- 생성기 검증 보고서 ----------------
    paths = {}
    rs = p4.get("research_mode_by_path(strict)", {})
    om = p4.get("org_mode_by_path", {})
    p77 = r.get("P7-7_org_vs_research", {})
    for mod in ("대화형", "문서형"):
        for d in DIMS:
            if d == "일관성" and mod == "문서형":
                continue
            k = f"{mod}|{d}"
            x = p77.get(k, {})
            paths[f"{k}|research"] = {"dimension_specificity": rs.get(k), "judge_pair_acc": x.get("research"), "n_pairs": x.get("research_n")}
            paths[f"{k}|org"] = {"dimension_specificity": (om.get(k) or {}).get("strict"), "judge_pair_acc": x.get("org_all"),
                                 "judge_pair_acc_vs_research": x.get("diff(org_all−research)"), "n_pairs": x.get("org_n")}
    sn7 = sn.get("⑦ 기관 모드 생성 품질(사후 차원 특이성)", {}) if sn else {}
    for d, v in sn7.items():
        paths.setdefault(f"문서형|{d}|org", {})["seongnam_posthoc_specificity"] = v
    val = {"scope": "6개 도메인(AI-Hub 민간·공공 민원 상담)과 성남시 시뮬레이션 안에서만 성립. 자치구·짧은 챗봇 응답은 미검증.",
           "paths": paths, "real_bad_contrast": p4.get("real_bad_contrast"), "note": "목표치가 아니라 실측값. 단일 종합 점수 없음."}
    (CODE / "protocol" / "validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=1), encoding="utf-8")
    V = ["# 생성기 검증 보고서 (VALIDATION.md)", "",
         "> **검증 범위**: 6개 도메인(AI-Hub 민간·공공 민원 상담)과 성남시 시뮬레이션 안에서만 성립한다. **자치구(구청)·짧은 챗봇 응답은 미검증**이다.",
         "> 아래는 목표치가 아니라 실측값이며, 단일 종합 점수는 쓰지 않는다. `kocef build-benchmark` 실행 리포트는 입력 양식에 해당하는 경로의 값을 이 파일(validation.json)에서 읽어 함께 출력한다.", "",
         "| 생성 경로 (양식·차원·모드) | 차원 특이성(교사 채점, 엄격) | 판정 모델 쌍 판별 | 연구 모드 대비 | 성남시 사후 특이성 | 쌍 수 |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in paths.items():
        V.append(f"| {k.replace('|', ' · ').replace('research', '연구 모드').replace(' org', ' 기관 모드')} | {f3(v.get('dimension_specificity'))} | {f3(v.get('judge_pair_acc'))} | {f3(v.get('judge_pair_acc_vs_research'))} | "
                 f"{f3(v.get('seongnam_posthoc_specificity'))} | {v.get('n_pairs', '—')} |")
    V += ["", "## 질문별 답", "",
          f"1. **쌍이 의도한 차원만 망가뜨렸나** — 연구 모드 엄격 {f3(p4.get('dimension_specificity_research(strict)'))} · 관대 {f3(p4.get('dimension_specificity_research(lenient: 다른 차원 2점 이상 하락 없음)'))} (기준 0.80). 차원별: `04_counterfactual/stats.md`",
          f"2. **기관 모드가 연구 모드보다 판별력을 얼마나 잃나** — 위 표의 '연구 모드 대비'(P7-7). 기관 모드 차원 특이성 엄격 {f3(p4.get('org_mode_specificity(strict)'))} · 관대 {f3(p4.get('org_mode_specificity(lenient)'))}",
          f"3. **합성 결함이 실제 나쁜 응대와 닮았나** — 합성 나쁜 응답 vs 상담 결과=미흡 실제 응답 분류 AUC(0.5에 가까울수록 현실적): `{json.dumps(p4.get('real_bad_contrast', {}).get('_mean_by_strength', {}), ensure_ascii=False)}` · 기본 강도 {p4.get('real_bad_contrast', {}).get('_default_strength')}",
          f"4. **봉인한 기관에서도 통하나** — 성남시: 현지 검증쌍 판별 {json.dumps((sn or {}).get('④ judge_check 대리 타당성', {}).get('judge_check_pair_acc', {}), ensure_ascii=False)} · 정답지 AUC {f3((sn or {}).get('① AUC'))} · 사후 특이성 {json.dumps(sn7, ensure_ascii=False)}"]
    (CODE / "protocol" / "VALIDATION.md").write_text("\n".join(V), encoding="utf-8")

    # ---------------- 결과 문서 (계획서 09절 목표치 대비) ----------------
    p1, p2, p3, g = D["p1"], D["p2"], D["p3"], D["guess"]
    ag = J(stage_dir("07_validation") / "agent_baseline.json")
    lo = r.get("P7-2_lodo", {})
    ok = lambda b: "✅ 충족" if b else ("❌ 미달" if b is False else "⏸ 범위 밖(사람 작업·후속 과제)")
    an = r.get("P7-1_anchor", {})
    rho_min = min([an[d]["rho"] for d, *_ in DOMAINS if d in an and an[d]["rho"] == an[d]["rho"]] or [float("nan")])
    iso_all = (p4.get("dimension_specificity_isolated(차원 분리 채점, 표본)") or {}).get("_all", {})
    ceil_t = (r.get("anchor_ceiling_teacher_vs_judge") or {}).get("teacher(정답 참고)", {}).get("within_domain_auc")
    rows = [
        ("P1", "평가 단위 ≥80,000 · eligible ≥60,000", f"{p1.get('n_units'):,} · {p1.get('n_eligible'):,}", ok(p1.get("units>=80000") and p1.get("eligible>=60000"))),
        ("P1", "도메인 맞히기 ≤45%", f"표면 형식 {g.get('surface(정리 후, 내용어 제거)')} · 내용 포함 {g.get('clean(정리 후, 내용 포함)')} (정리 전 {g.get('raw(정리 전)')})", ok(False) + " (D-03)"),
        ("P1", "분할 간 source_id 겹침 0 · 성남시 분리", f"겹침 {p1.get('split_source_id_overlap')} · 성남시 {p1.get('holdout_org_dialogs')}건(라벨 844 중 형식 불량 1)", ok(p1.get("split_source_id_overlap") == 0)),
        ("P2", "앵커 커버리지 100% · 정답 연결 ≥70%", f"{f3(p2.get('anchor_coverage'))} · {f3(p2.get('qa_linked_ratio'))}", ok(p2.get("anchor_coverage_100%") and p2.get("qa_linked>=70%"))),
        ("P3", "인용 답변 2,700~3,400(Train)", f"{p3.get('citing_answers_training(성남시 제외)')}", ok(p3.get("citing_answers_in_2700_3400"))),
        ("P3", "span 실재 100% · 법령명 해석 ≥90% · 조문 연결 ≥85%", f"100% · {f3(p3.get('name_resolution_rate(조 번호 인용)'))} · {f3(p3.get('article_link_rate'))}", ok(p3.get("name_resolution>=90%") and p3.get("article_link>=85%"))),
        ("P3", "전송 감사(허용 목록)", f"요청 {p3.get('transmission_audit', {}).get('requests')}건 · 위반 {p3.get('transmission_audit', {}).get('violations')}", ok(p3.get("transmission_audit", {}).get("pass"))),
        ("P4", "차원별 ≥3,000쌍 × 4 · 6개 도메인", json.dumps(p4.get("pairs_per_dim", {}), ensure_ascii=False), ok(p4.get("pairs_per_dim>=3000"))),
        ("P4", "자연 발생 ≥20%", f3(p4.get("natural_share")), ok(p4.get("natural>=20%"))),
        ("P4", "근거성 어려운 사례 ≥50% · G2 ≤15%", f"{f3(p4.get('grounding_hard_share'))} · {f3(p4.get('G2_share'))}", ok(p4.get("grounding_hard>=50%") and p4.get("G2<=15%"))),
        ("P4", "차원 특이성 ≥80% (연구 · 기관 모드)", f"연구 엄격 {f3(p4.get('dimension_specificity_research(strict)'))}/관대 {f3(p4.get('dimension_specificity_research(lenient: 다른 차원 2점 이상 하락 없음)'))} · 기관 엄격 {f3(p4.get('org_mode_specificity(strict)'))}/관대 {f3(p4.get('org_mode_specificity(lenient)'))}"
         + (f" · 보조: 차원 분리 채점(연구 모드 표본 n={iso_all.get('n')}) 엄격 {f3(iso_all.get('strict'))}/관대 {f3(iso_all.get('lenient'))} (D-19)" if iso_all else ""),
         ok(p4.get("specificity>=80%") and p4.get("org_mode>=80%"))),
        ("P5", "앵커 ρ ≥0.55 · AUC ≥0.80 (학습 범위 안)", f"대화형 도메인 내 AUC {f3(conv_auc)} · 문서형 {f3(doc_auc)} · 도메인별 ρ 최소 {f3(rho_min)}"
         + (f" · 상한 점검: 정답을 보는 교사 모델도 AUC {f3(ceil_t)} (D-20)" if ceil_t is not None else ""), ok((conv_auc or 0) >= 0.8 and (doc_auc or 0) >= 0.8 and rho_min >= 0.55)),
        ("P5", "근거 span 실재 ≥80%", f3(r.get("span_in_response_rate")), ok((r.get("span_in_response_rate") or 0) >= 0.8)),
        ("P5", "날조 인용(G6) 탐지 ≥99%", f3(r.get("G6_detection_rate(나쁜 쪽 근거성 ≤2)")) + (" — " + g6_types(r) + " (D-22·D-24)" if r.get("G6_detection_by_type") else ""), ok((r.get("G6_detection_rate(나쁜 쪽 근거성 ≤2)") or 0) >= 0.99)),
        ("P6", "표 3 판정 재현 ≥5/6", s6.get("match_table3", "—"), ok(s6.get("pass_table3(>=5/6)"))),
        ("P7", "사람 400턴 ρ ≥0.70", f"LLM 대리 4차원 평균 ρ {f3(h4.get('_4차원_평균_rho'))} (사람 아님)", ok(None)),
        ("P7", "대화형 LODO AUC ≥0.80", f3(lo.get("_대화형_평균")), ok((lo.get("_대화형_평균") or 0) >= 0.8)),
        ("P7", "진단 일치 ≥5/6", f"{s6.get('match_actual', '—')} (실제 = LODO 앵커 AUC) · 보조: 쌍 판별 하락 기준 {s6.get('match_actual_pairs(보조, D-21)', '—')}", ok(s6.get("pass_actual(>=5/6)"))),
        ("P7", "처음 보는 법령 AUC 하락 <0.10", f3(r.get("P7-6_drop(①−③)")), ok(r.get("P7-6_drop(①−③)") is not None and r["P7-6_drop(①−③)"] < 0.10)),
        ("P7", "성남시 온보딩 완주 + 진단 일치", f"완주 {'예' if sn else '아니오'} · 진단 {((sn or {}).get('⑤ 진단 일치') or {}).get('diagnosis_overall')} vs 실제 {((sn or {}).get('⑤ 진단 일치') or {}).get('actual_by_auc')}", ok(bool(sn) and ((sn or {}).get('⑤ 진단 일치') or {}).get('match'))),
        ("P9", "이관 필요 판별 F1 ≥0.70", p9_clf(ag, 0), ok(p9_best(ag)[0] >= 0.7)),
        ("P9", "상급자 연결 예측 AUC ≥0.75", p9_clf(ag, 1), ok(p9_best(ag)[1] >= 0.75)),
        ("P9", "자가 검증 루프로 초안 4차원 평균 +0.5", p9_loop(ag), ok(((ag.get("④ 자가 검증 루프(초안 개선)") or {}).get("전체 문항 — 교사 모델(독립)") or {}).get("gain", 0) >= 0.5)),
    ]
    R = ["# 결과 — 계획서 09절 목표치 대비", "", "> 부정적 결과도 그대로 싣는다. 미달은 실패가 아니라 이 과제의 발견이다. 사람 확인 지점(H1~H7)은 사람 없이 자동 대리로 진행했다(DECISIONS.md D-06~D-08).", "",
         *headline(r, lo), "", "## 목표치 대비 표", "",
         "| 단계 | 목표 | 실측 | 판정 |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    R += ["", "## P7-1 앵커 대조 (test)", "", anchor_table(r), "", f"- 대화 단위 집계 방식(dev에서 선택): `{json.dumps(r.get('aggregation_dev', {}), ensure_ascii=False)}`",
          f"- 지방행정 기관별 라벨 분포 진단: `{json.dumps(an.get('_지방행정_기관별', {}), ensure_ascii=False)}` · 기관 통제: `{json.dumps(an.get('_지방행정_기관통제', {}), ensure_ascii=False)}`",
          "", "## P7-4b test 쌍 판별 정확도 (도메인 × 양식 × 차원)", "", pair_table(r), "", "## 유형별 쌍 판별", "", "| 양식·차원·유형 | 판별 | n |", "|---|---:|---:|"]
    R += [f"| {k.replace('|', ' · ')} | {f3(v['pair_acc'])} | {v['n']} |" for k, v in r.get("pairs_by_type", {}).items()]
    R += ["", "## P7-2 LODO · P6 진단", "", lodo_table(r, p6), "", "## P7-3 양식 전이", "", "```json", json.dumps(r.get("P7-3_modality_transfer", {}), ensure_ascii=False, indent=1), "```",
          "", "## P7-5 문체 불변성", "", "```json", json.dumps(r.get("P7-5_style_invariance", {}), ensure_ascii=False, indent=1), "```",
          "", "## P7-6 법령 노출 층화", "", "```json", json.dumps(p76, ensure_ascii=False, indent=1), "```",
          "", "## P7-7 기관 모드 vs 연구 모드", "", "```json", json.dumps(r.get("P7-7_org_vs_research", {}), ensure_ascii=False, indent=1), "```",
          "", "## P7-8 가상 신규 기관(성남시)", "", "```json", json.dumps({k: v for k, v in (sn or {}).items() if k != "⑧ 절차 기록"}, ensure_ascii=False, indent=1), "```",
          "", "## 학습 효과(베이스 zero-shot 대비)", "", "```json", json.dumps(r.get("improvement_vs_zero_shot", {}), ensure_ascii=False, indent=1), "```",
          "", "## H4 LLM 대리 (사람 아님)", "", "```json", json.dumps(h4, ensure_ascii=False, indent=1), "```",
          "", "## P9 에이전트 기준선(후속)", "", "```json", json.dumps(ag, ensure_ascii=False, indent=1), "```",
          "", "## P5.0 베이스 선정", "", "```json", json.dumps({k: {kk: v.get(kk) for kk in ('json_valid', 'truncated', '대화형', '문서형', 'license')} | {'seconds': v.get('speed', {}).get('seconds')} for k, v in p50.items()}, ensure_ascii=False, indent=1), "```"]
    (CODE / "docs" / "RESULTS.md").write_text("\n".join(R), encoding="utf-8")

    # ---------------- 온보딩 가이드 확정(P8) — 성남시 시뮬레이션에서 막힌 곳 · 앵커 수 곡선 반영 ----------------
    gp = CODE / "onboarding" / "GUIDE.md"
    g = gp.read_text(encoding="utf-8")
    if sn and "## P7-8 시뮬레이션에서 확인한 것" not in g:
        curve = sn.get("③ 앵커 수 곡선", {})
        best = {}
        for k, v in curve.items():
            n, mode = k.split("|")
            best.setdefault(mode, []).append((int(n), v["ECE_mean"], v["Brier_mean"]))
        lines = ["", "## P7-8 시뮬레이션에서 확인한 것 (성남시, 이 가이드 초안만 보고 수행)", "",
                 f"- 결과: 판별력 AUC {f3(sn.get('① AUC'))} · 진단 {((sn.get('⑤ 진단 일치') or {}).get('diagnosis_overall'))} vs 실제 {((sn.get('⑤ 진단 일치') or {}).get('actual_by_auc'))}",
                 f"- 보정 품질(ECE/Brier): {json.dumps(sn.get('② 보정 품질', {}), ensure_ascii=False)}", "", "### 앵커 수 곡선 (ECE 평균, 5개 시드)", "",
                 "| 앵커 수 | " + " | ".join(best) + " |", "|---:|" + "---:|" * len(best)]
        for n in (0, 25, 50, 100, 200):
            lines.append(f"| {n} | " + " | ".join(next((f'{e:.3f}' for nn, e, b in best[m] if nn == n), '—') for m in best) + " |")
        lines += ["", "- 해석: 앵커 0건(다른 기관 기준 전역 보정)보다 그 기관 앵커로 보정하는 쪽이 낫다면 '100건 내외' 권고를 유지한다. "
                  "만족 사례가 드문 기관(성남시 만족률 12%)은 만족·비만족을 고르게 모은 **층화 앵커**가 무작위보다 안정적인지 위 표로 판단한다.",
                  "", "### 막힌 곳과 사람이 판단해야 했던 곳"]
        for x in sn.get("⑧ 절차 기록", []):
            if x.get("blocked") or x.get("human_judgment"):
                lines.append(f"- [{x['step']}] {x['msg']}")
        lines += ["- [③ 근거 동기화] 기본 법령 저장소(공개 현행 스냅샷, 인증키 불필요)에는 조례·별표 원문이 없다 — 지방행정(조례 인용)은 근거성 일부가 「판정 불가」가 된다. 조례·별표까지 필요하면 법제처 OC로 `kocef law-sync`를 쓴다(선택).",
                  "- [④ 평가셋 생성] 정확도 쌍은 로컬 LLM이 있어야 만든다(30B급 권장, GPU 80GB). 없으면 관련성·근거성·일관성 쌍만 나온다.",
                  "- [⑤ 현지 검증] 현지 검증쌍 판별 정확도와 앵커 AUC는 서로 다른 것을 잰다(결함 탐지 vs 만족 예측). 둘 다 본다."]
        g = g.replace("# 새 기관 온보딩 가이드 (초안 v0.9 — P7-8 성남시 시뮬레이션 전)", "# 새 기관 온보딩 가이드 (v1.0 — P7-8 성남시 시뮬레이션 반영)")
        g = g.replace("> 이 문서는 P6 이후 초안이다. P7-8(가상 신규 기관 시뮬레이션)은 **이 초안만 보고** 그대로 따라 한다. 막힌 곳은 기록해 P8에서 확정본에 반영한다.\n",
                      "> v0.9 초안을 P7-8(가상 신규 기관 시뮬레이션)에서 그대로 따라 해 본 뒤, 막힌 곳과 앵커 수 곡선 결과를 맨 아래에 반영해 확정했다.\n")
        gp.write_text(g + "\n".join(lines) + "\n", encoding="utf-8")
    print("cards & validation & results & guide written")


if __name__ == "__main__":
    main()
