# 법령 근거 모듈 — 법령 저장소 · law-sync · 전송 규칙

답변 속 인용(「건축법」 제14조 등)은 조문 원문이 아니라 **주소**다. 이 모듈은 인용을 뽑아 법령 원문에 연결하고, 판정 모델과 에이전트가 함께 쓰는 로컬 법령 저장소를 만든다.
**조문은 저장소에서 조회만 한다. 모델이 조문을 만들어 내지 않는다.**

| 부품 | 코드 | 하는 일 |
|---|---|---|
| 인용 추출 | `kocef/grounding/cite.py` | 법령명 사전(Aho-Corasick)으로 띄어쓰기 있는 긴 법령명까지 찾고, 「」·｢｣, 조·항·호·별표, 지시 표현(같은 법·동법·같은 법 시행령·법/영/규칙 제○조)을 푼다. 오프셋은 원문 기준 |
| 법령명 해석 | 같은 파일 `resolve()` | 공백·가운뎃점 제거 → 법령명/약칭 일치 → 시행령·시행규칙 분리 일치 |
| 인용 상태 | 같은 파일 `status()` | valid · nonexistent · repealed(삭제 조문) · name_only · unresolved · text_unavailable. unresolved에는 `name_absent`(현행 법령 목록에 없는 법령명, `name_absent()`)를 덧붙인다 — 규칙 단계에서만 쓴다 |
| 저장소 | `kocef/grounding/store.py` | 조문 단위 SQLite — 스냅샷 모드 / API 모드 |
| 조문 검색 | `kocef/grounding/search.py` | 조문 단위 BM25(문자 2-gram). 민원 텍스트로 검색할 때는 **이것만** 쓴다 |
| 근거 묶음 | `kocef/grounding/bundle.py` | 판정 입력 = 응답이 인용한 조문 원문 + 질의로 검색한 상위 3개 조문 + 인용 검사기 결과 |
| law-sync | `kocef/grounding/lawapi.py` | 법제처 국가법령정보 공동활용 Open API 클라이언트(캐시·지수 백오프·fetch_log·허용 목록 감사) |

## 저장소 만들기

```bash
kocef law-store --out law/          # 키 불필요: 공개 현행 법령 스냅샷(HF mosshoon/korean-laws, 법제처 2025-08 수집, CC-BY-4.0)
                                    # → law/law_store/law.sqlite (법령 5,502 · 조문 200,568) + article_index.pkl
export LAW_OC=<법제처 OC>            # 있으면: open.law.go.kr → OPEN API 신청 → OC 발급 + 호출 서버 공인 IP 등록
kocef law-sync --out law/ --names 건축법 "건축법 시행령" 주차장법     # API로 현행본 보강(조례·상담일 기준 버전은 lawapi.py 함수 사용)
```

- 스냅샷 모드 한계: 현행본만 있다(연혁·상담일 기준 버전 없음 → `changed_since` 계산 불가), 별표·자치법규(조례)·행정규칙(고시·훈령·예규) 원문이 없다 → 해당 인용은 `text_unavailable` → 근거성 「판정 불가」.
- **오프라인 모드**: 저장소가 없으면 근거성만 「판정 불가」가 되고 나머지 차원은 정상 동작한다(`Judge(..., grounder=None)`).
- 수집일이 곧 데이터 버전이다. 판정 결과에 기준 시점(`as_of`)을 함께 적는다.

## 전송 규칙 (온프레미스 원칙의 유일한 예외)

- 외부(법제처)로 보내는 파라미터는 **법령명·법령ID·법령일련번호·조 번호·시행일자·지자체명·페이지·정렬 값뿐**이다(`ALLOWED_PARAMS`).
- 민원 질의·답변 텍스트를 query에 넣지 않는다. `search=2`(본문 검색) 금지. 위반하면 `TransmissionViolation`으로 멈춘다.
- 모든 요청은 `fetch_log.jsonl`에 기록되고(OC 값 제외) `audit_fetch_log()`로 허용 목록 감사를 한다.
- OC는 환경변수 `LAW_OC`로만 읽는다. 코드·설정·로그·공개 패키지에 값을 남기지 않는다.
- 미등록 IP·잘못된 OC는 HTTP 200 + "사용자 정보 검증에 실패" 본문으로 돌아온다(빈 결과처럼 보임) → 클라이언트가 인증 실패로 처리한다.
