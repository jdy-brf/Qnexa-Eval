"""법제처 국가법령정보 공동활용 Open API 클라이언트 (law-sync) — 온프레미스 원칙의 유일한 예외.

전송 규칙
- 외부로 보내는 파라미터는 허용 목록(ALLOWED_PARAMS)뿐이다: 법령명·법령ID·법령일련번호·조 번호·시행일자·
  지자체명·페이지·정렬 값. 민원 질의·답변 텍스트를 query에 넣지 않는다. search=2(본문 검색) 금지.
- 모든 요청을 fetch_log.jsonl에 기록한다(OC 값은 남기지 않는다).
- OC(인증값)는 환경변수 LAW_OC로만 읽는다. 코드·설정·로그·공개 패키지에 값을 남기지 않는다.
- OC가 없으면 오프라인 모드: 네트워크를 쓰지 않고 캐시(law_raw/)만 본다. 근거성은 「판정 불가」가 된다.

참고: 미등록 IP·잘못된 OC는 HTTP 200에 "사용자 정보 검증에 실패" 본문으로 돌아온다 → 본문을 반드시 검사한다.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "http://www.law.go.kr/DRF/"
ALLOWED_PARAMS = {"target", "type", "query", "LID", "ID", "MST", "efYd", "JO", "nw", "sort", "display", "page",
                  "search", "org", "knd"}
ALLOWED_TARGETS = {"eflaw", "law", "ordin", "admrul", "lsAbrv"}
AUTH_FAIL = re.compile(r"사용자 정보 검증에 실패|인증|IP주소")


class TransmissionViolation(RuntimeError):
    pass


class LawAPI:
    def __init__(self, cache_dir, log_path, oc: str | None = None, rate_per_sec: float = 2.5, offline: bool | None = None):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path)
        self.oc = oc if oc is not None else os.environ.get("LAW_OC")
        self.offline = (not self.oc) if offline is None else offline
        self.min_gap = 1.0 / rate_per_sec
        self._last = 0.0

    @staticmethod
    def check_params(params: dict):
        """허용 목록 감사 — 하나라도 벗어나면 예외."""
        bad = set(params) - ALLOWED_PARAMS
        if bad:
            raise TransmissionViolation(f"허용되지 않은 파라미터: {sorted(bad)}")
        if params.get("target") not in ALLOWED_TARGETS:
            raise TransmissionViolation(f"허용되지 않은 target: {params.get('target')}")
        if str(params.get("search", "1")) != "1":
            raise TransmissionViolation("본문 검색(search=2)은 금지")
        q = str(params.get("query", ""))
        if len(q) > 60 or re.search(r"[?!.]\s|요\b|니다|습니까", q):
            raise TransmissionViolation("query에는 법령명·지자체명만 넣는다(민원 문장 의심)")

    def _key(self, endpoint, params):
        s = endpoint + "?" + urllib.parse.urlencode(sorted(params.items()))
        return hashlib.sha256(s.encode()).hexdigest()[:32]

    def _log(self, rec):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def call(self, endpoint: str, **params):
        """endpoint ∈ {lawSearch.do, lawService.do}. 캐시 우선, 없으면(온라인일 때) 호출해 저장."""
        params.setdefault("type", "JSON")
        self.check_params(params)
        key = self._key(endpoint, params)
        cp = self.cache / f"{key}.json"
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))["body"]
        if self.offline:
            return None
        gap = time.time() - self._last
        if gap < self.min_gap:
            time.sleep(self.min_gap - gap)
        url = BASE + endpoint + "?" + urllib.parse.urlencode({"OC": self.oc, **params})
        body, status, err = None, None, None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    status = r.status
                    text = r.read().decode("utf-8", errors="replace")
                if AUTH_FAIL.search(text[:300]):
                    err = "auth_failed"
                    break
                body = json.loads(text)
                break
            except Exception as e:  # 지수 백오프
                err = repr(e)
                time.sleep(2 ** attempt)
        self._last = time.time()
        self._log({"time": datetime.datetime.now().isoformat(timespec="seconds"), "endpoint": endpoint,
                   "params": params, "status": status, "error": err, "cache_key": key})
        if body is not None:
            cp.write_text(json.dumps({"endpoint": endpoint, "params": params, "fetched": datetime.date.today().isoformat(),
                                      "body": body}, ensure_ascii=False), encoding="utf-8")
        if err == "auth_failed":
            raise PermissionError("법제처 인증 실패 — LAW_OC 값과 서버 공인 IP 등록을 확인하세요.")
        return body

    # 편의 함수 ------------------------------------------------------------------------------
    def search_law(self, name: str, target="eflaw"):
        return self.call("lawSearch.do", target=target, query=name, display=100)

    def versions(self, law_id: str):
        return self.call("lawSearch.do", target="eflaw", LID=law_id, nw="1,3", sort="efasc", display=100)

    def article(self, mst: str, ef_yd: str, jo: int, jo_branch: int = 0):
        return self.call("lawService.do", target="eflaw", MST=mst, efYd=ef_yd, JO=f"{int(jo):04d}{int(jo_branch):02d}")

    def current(self, law_id: str):
        return self.call("lawService.do", target="eflaw", ID=law_id)


def audit_fetch_log(log_path) -> dict:
    """P3 통과 기준 — fetch_log의 모든 파라미터가 허용 목록 안인가."""
    p = Path(log_path)
    n, bad = 0, []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n += 1
            rec = json.loads(line)
            try:
                LawAPI.check_params(rec["params"])
            except TransmissionViolation as e:
                bad.append({"params": rec["params"], "reason": str(e)})
            if "OC" in rec["params"]:
                bad.append({"params": "<redacted>", "reason": "OC가 로그에 남음"})
    return {"requests": n, "violations": len(bad), "examples": bad[:5], "pass": len(bad) == 0}
