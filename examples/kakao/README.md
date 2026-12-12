# 카카오 예제 (가상 데이터)

| 파일 | 내용 |
|---|---|
| `scenarios.json` | 한국어 시나리오 4개 (단일 턴 2개, 멀티 턴 2개). 블로그 검색 -> 장소 좌표 -> 길찾기로 이어지는 구조 |
| `gold.jsonl` | 위 시나리오의 정답 대화 4건. 도구 결과는 모두 **가상**입니다 |
| `run_offline.py` | 키와 네트워크 없이 근거 규칙, 한국어 검사, 정규화 비교, 시나리오 생성을 보여주는 데모 |

- 가게 이름(돌담흑돼지, 소금결 베이커리)과 블로그 내용, 거리·시간·요금은 지어낸 값입니다. 블로그 주소는 `example.com`입니다.
- 공항과 지하철역 같은 공공 장소의 좌표는 예시용 근삿값입니다.
- 실제 카카오 API 응답이나 API 키는 들어 있지 않습니다.

```bash
python examples/kakao/run_offline.py
agentdatakit validate examples/kakao/gold.jsonl --pack kakao --korean
```
