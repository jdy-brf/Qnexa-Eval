"""최소 회귀 테스트 (CPU, GPU·AI-Hub 원본 불필요). 실행: pytest -q tests/
모든 예시 문장은 직접 만든 가짜 데이터다.
"""
import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import os

import pytest

os.environ.setdefault("KOCEF_EMBEDDER", "tfidf")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---- 판정 출력 파싱 ------------------------------------------------------------------------------
def test_parse_output_variants():
    from kocef.judge.prompt import aggregate, parse_output
    good = ('{"정확도": {"status": "score", "score": 4, "span": ["가능합니다"]}, "관련성": {"status": "score", "score": 5, "span": []},'
            ' "일관성": {"status": "해당없음", "score": null, "span": []}, "근거성": {"status": "판정불가", "score": null, "span": []}, "citations": []}')
    lab = parse_output("<think>생각 {중괄호}</think>```json\n" + good + "\n```")
    assert lab["정확도"]["score"] == 4 and lab["일관성"]["status"] == "해당없음"
    assert aggregate(lab) == 4.5
    assert parse_output('{"정확도": {"status": 3}, "관련성": {"status": "score", "score": 9}}') is None
    lab2 = parse_output(good.replace('"status": "score", "score": 4', '"status": 4'))
    assert lab2["정확도"]["score"] == 4


# ---- 법령 저장소 · 인용 추출 -----------------------------------------------------------------------
@pytest.fixture()
def store(tmp_path):
    from kocef.grounding.store import LawStore, norm_name
    s = LawStore(tmp_path / "law.sqlite")
    cur = s.con.cursor()
    for lid, name in (("001", "가상건축법"), ("002", "가상건축법 시행령"), ("003", "가상근로법")):
        cur.execute("INSERT INTO laws VALUES (?,?,?,?,?,?,?,?,?)", (lid, name, norm_name(name), "법률", "가상부", "", "", "test", "test"))
        cur.execute("INSERT INTO aliases VALUES (?,?,?)", (norm_name(name), lid, "법령명"))
        for jo in range(1, 11):
            cur.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?)", (lid, jo, 0, f"조{jo}", f"제{jo}조(조{jo}) {name} 제{jo}조 본문", int(jo == 7), "current"))
    s.con.commit()
    return s


def test_cite_extract_and_status(store):
    from kocef.grounding.cite import CitationExtractor
    ex = CitationExtractor(store)
    raw = "「가상건축법」 제3조에 따라 가능하며, 같은 법 시행령 제5조 및 제6조를 보십시오. 가상근로법 제99조와 가상근로법 제7조도 참고."
    cs = [ex.status(c) for c in ex.extract(raw)]
    got = {(c.get("law_name"), c["jo"]): c["cite_status"] for c in cs}
    assert got[("가상건축법", 3)] == "valid"
    assert got[("가상건축법 시행령", 5)] == "valid" and got[("가상건축법 시행령", 6)] == "valid"
    assert got[("가상근로법", 99)] == "nonexistent"
    assert got[("가상근로법", 7)] == "repealed"
    for c in cs:
        assert raw[c["start"]:c["end"]] == c["span"]


def test_g6_fabricated_absent(store):
    from kocef.counterfactual import rules as R
    from kocef.grounding.cite import CitationExtractor
    ex = CitationExtractor(store)
    raw = "회신 내용: 「가상건축법」 제3조에 따라 신고 대상입니다."
    u = {"response_raw": raw, "response": raw}
    cs = [ex.status(c) for c in ex.extract(raw)]
    for seed in range(5):
        r = R.g6_fabricated(u, cs, store, random.Random(seed), lambda t: t)
        assert r is not None
        new = [ex.status(c) for c in ex.extract(r[0])]
        assert all(c["cite_status"] != "valid" for c in new)



def test_name_absent_rule(store):
    # 현행 법령 목록에 없는 법령명(D-24): 부분 이름·약칭은 '있음', 지어낸 이름은 '없음' → 근거성 상한 1
    from kocef.grounding.cite import CitationExtractor
    from kocef.judge.infer import enforce_rules
    ex = CitationExtractor(store)
    assert not ex.name_absent("가상건축법") and not ex.name_absent("가건법")     # 실제 이름 · 첫 글자가 같은 약칭
    assert ex.name_absent("가상건축 진흥법")
    raw = "「가상건축 진흥법」 제3조와 가상건축 관리법 제2조에 따라"
    cs = [ex.status(c) for c in ex.extract(raw)]
    assert [c["cite_status"] for c in cs] == ["unresolved", "unresolved"]
    assert all(c.get("name_absent") for c in cs)                              # 띄어 쓴 이름은 앞 낱말까지 붙여 본다
    lab = {d: {"status": "score", "score": 5, "span": []} for d in ("정확도", "관련성", "일관성", "근거성")}
    assert enforce_rules(lab, {"cites": cs}, False)["근거성"]["score"] == 1
    assert not any(c.get("name_absent") for c in (ex.status(c) for c in ex.extract("따라서 근로법 제2조에 따라")))  # 어미로 끝나는 앞 낱말은 붙이지 않는다

# ---- 전송 규칙 ----------------------------------------------------------------------------------
def test_lawapi_transmission_rules(tmp_path):
    from kocef.grounding.lawapi import LawAPI, TransmissionViolation, audit_fetch_log
    LawAPI.check_params({"target": "eflaw", "query": "건축법", "type": "JSON"})
    with pytest.raises(TransmissionViolation):
        LawAPI.check_params({"target": "eflaw", "query": "제가 집을 지으려는데 허가가 필요한가요?", "type": "JSON"})
    with pytest.raises(TransmissionViolation):
        LawAPI.check_params({"target": "eflaw", "query": "건축법", "search": 2})
    with pytest.raises(TransmissionViolation):
        LawAPI.check_params({"target": "eflaw", "query": "건축법", "text": "민원 본문"})
    api = LawAPI(tmp_path / "raw", tmp_path / "log.jsonl", oc="")
    assert api.offline and api.search_law("건축법") is None
    assert audit_fetch_log(tmp_path / "log.jsonl")["pass"]


def test_offline_grounding_unknown():
    from kocef.judge.infer import enforce_rules
    lab = {d: {"status": "score", "score": 5, "span": []} for d in ("정확도", "관련성", "일관성", "근거성")}
    out = enforce_rules(json.loads(json.dumps(lab)), {}, offline=True)
    assert out["근거성"]["status"] == "판정불가" and out["정확도"]["score"] == 5
    out2 = enforce_rules(json.loads(json.dumps(lab)), {"cites": [{"cite_status": "nonexistent"}]}, offline=False)
    assert out2["근거성"]["score"] == 1


# ---- 규칙 망가뜨리기 ----------------------------------------------------------------------------
def test_consistency_number_flip_plausible():
    from kocef.counterfactual import rules as R
    d = {"turns": [{"spk": "고객", "text": "10월 27일에 취소했나요?"}, {"spk": "상담사", "text": "네, 10월 27일에 취소 접수되었습니다."},
                   {"spk": "고객", "text": "그럼 환불은요?"}, {"spk": "상담사", "text": "10월 27일 취소 건은 3일 안에 환불됩니다."}]}
    u = {"turn_index": 3, "response": d["turns"][3]["text"]}
    for seed in range(10):
        r = R.consistency_conv(u, d, random.Random(seed))
        assert r is not None
        import re
        for m in re.finditer(r"(\d+)월\s*(\d+)일", r[0]):
            assert 1 <= int(m.group(2)) <= 31


# ---- 생성기(기관 모드) · 리포트 ---------------------------------------------------------------------
def test_generator_org_mode_cpu(tmp_path):
    from kocef.counterfactual.generator import build_benchmark
    ex = ROOT / "examples" / "org_mode" / "fake_logs_conversation.jsonl"
    if not ex.exists():
        pytest.skip("예제 로그 없음")
    rep = build_benchmark(ex, tmp_path / "bench", llm_model=None, law_store=None)
    assert (tmp_path / "bench" / "items.jsonl").exists() and (tmp_path / "bench" / "judge_check.jsonl").exists()
    assert rep["modality"] == "대화형"
    assert any("LLM 없이" in n for n in rep["notes"])


def test_scoring_has_no_overall(tmp_path):
    pairs = tmp_path / "p.jsonl"
    scores = tmp_path / "s.jsonl"
    pairs.write_text(json.dumps({"pair_id": "a", "domain": "가상", "modality": "대화형", "dimension": "정확도"}, ensure_ascii=False) + "\n", encoding="utf-8")
    lab = lambda s: {d: {"status": "score", "score": s} for d in ("정확도", "관련성", "일관성", "근거성")}
    scores.write_text("\n".join(json.dumps({"id": f"a|{k}", "label": lab(v)}, ensure_ascii=False) for k, v in (("good", 5), ("bad", 2))) + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "benchmark" / "scoring.py"), "--pairs", str(pairs), "--scores", str(scores)],
                         capture_output=True, text=True, check=True).stdout
    assert "1.000" in out and "종합 점수는 내지 않는다" in out


def test_diagnose_modality_mismatch():
    from kocef.coverage.diagnose import detect_modality, verdict
    mod, conf, _ = detect_modality([{"question": "q", "answer": "a"}] * 5)
    assert mod == "문서형" and conf == 1.0
    v = verdict({"modality": "문서형", "distance_effect": 0.1, "has_store": False}, adapter_modality="대화형")
    assert v["overall"] == "사용 불가"
    assert v["dimensions"]["일관성"]["verdict"] == "해당 없음"
    assert v["dimensions"]["근거성"]["verdict"] == "사용 불가"


def test_adapter_naming_roundtrip(tmp_path):
    """vLLM은 이름이 안 맞는 LoRA를 경고 없이 버린다(D-18) — 텍스트 전용 이름 ↔ 체크포인트 이름 변환과 판별을 확인한다."""
    torch = pytest.importorskip("torch")  # GPU 확장(pip install -e ".[gpu]")이 없으면 건너뛴다
    save_file = pytest.importorskip("safetensors.torch").save_file

    from kocef.judge.adapters import adapter_naming, base_is_conditional, convert, ensure_vllm_compatible
    src = tmp_path / "a"
    src.mkdir()
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 4),
               "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(4, 2)}, str(src / "adapter_model.safetensors"))
    (src / "adapter_config.json").write_text("{}")
    assert adapter_naming(src) == "causal"
    dst = convert(src, tmp_path / "b", "conditional")
    assert adapter_naming(dst) == "conditional" and (dst / "adapter_config.json").exists()
    assert adapter_naming(convert(dst, tmp_path / "c", "causal")) == "causal"
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    assert base_is_conditional(str(base))
    out = ensure_vllm_compatible(str(src), str(base), cache_root=str(tmp_path / "cache"))
    assert out != str(src) and adapter_naming(out) == "conditional"
    assert ensure_vllm_compatible(str(dst), str(base)) == str(dst)  # 이미 맞으면 그대로


def test_parse_output_repairs_inner_quotes():
    # 근거 구절에 응답 속 큰따옴표가 그대로 들어온 출력(D-22)
    from kocef.judge.prompt import parse_output
    raw = ('{"정확도": {"status": "score", "score": 4, "span": []}, '
           '"관련성": {"status": "score", "score": 5, "span": ["질의 요지는 "건축물 증축"에 관한 것으로"]}, '
           '"일관성": {"status": "해당없음", "score": null, "span": []}, '
           '"근거성": {"status": "score", "score": 2, "span": ["「건축법」 제11조"]}, "citations": []}')
    lab = parse_output(raw)
    assert lab is not None
    assert lab["관련성"]["score"] == 5 and '"건축물 증축"' in lab["관련성"]["span"][0]
    assert lab["근거성"]["score"] == 2
    assert parse_output('{"정확도": {"status": "score", "score": 9}}') is None
