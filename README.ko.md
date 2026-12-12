# AgentDataKit (한국어)

LLM 에이전트의 **도구 호출(tool calling) 학습·평가용 데이터셋**을 만들고, 구조와 근거를 자동으로 검사하는 파이썬 키트입니다. v0.3.0부터 한국 서비스 API 도구 팩, 인자 근거 검사, 한국어 검사 기능이 들어 있습니다.

**상태:** v0.3.0 알파. PyPI에 공개되어 `pip install agentdatakit`로 설치할 수 있습니다. 실제 모델 연결 검증은 아직 하지 않았습니다.

## 왜 만들었나

카카오 검색·지도·길찾기 API로 한국어 멀티툴 대화 데이터를 만들면서, 생성된 데이터가 겉으로는 멀쩡해도 다음과 같은 문제가 자주 생겼습니다.

- 선언하지 않은 함수를 부르거나, 인자 타입이 틀림
- 도구 결과가 빠지거나, 대화 턴 구조가 어긋남
- **좌표처럼 앞 도구의 결과를 그대로 써야 하는 값을 모델이 지어냄**
- 띄어쓰기만 다른 같은 질문이 중복으로 섞임

AgentDataKit은 이런 문제를 데이터셋 단계에서 걸러내는 품질 관문입니다. 도구를 실제로 실행하지는 않습니다.

## 설치

```bash
pip install agentdatakit
```

## 빠르게 써 보기 (오프라인, 키 불필요)

예제 파일은 저장소에 있으므로 데모는 저장소를 받아서 실행합니다.

```bash
git clone https://github.com/Song-exp/AgentDataKit.git
cd AgentDataKit
python -m pip install .
python examples/kakao/run_offline.py
```

데모가 보여주는 것:
1. 카카오 예제 4건이 구조, 근거 규칙, 한국어 검사를 모두 통과
2. 좌표 하나를 지어내면 구조 검사는 통과하지만 근거 규칙에서 `ungrounded_argument`로 걸림
3. "제주국제공항"과 "제주 국제공항"은 엄격 비교로는 다르지만, 한국어 정규화 비교로는 같음
4. 시나리오의 사용자 대사를 고정한 채 대화를 생성(가짜 모델로 재생)
5. 데이터셋 단위 한국어 신호 리포트

## 핵심 기능

### 1. 카카오 도구 팩 (`--pack kakao`)

| 도구 | 하는 일 | 입력 |
|---|---|---|
| `kakao_search_blog` | 블로그 후기 검색 | 검색어, 정렬(정확도/최신) |
| `kakao_search_place` | 장소 이름으로 주소·좌표 검색 | 장소 이름 |
| `kakao_map_directions` | 좌표 두 개로 거리·시간·택시비 | **좌표만** (장소 이름 불가) |

길찾기는 좌표만 받기 때문에, 올바른 대화라면 먼저 장소 검색을 하고 그 결과의 좌표를 그대로 옮겨 써야 합니다. 이 팩에는 도구 정의와 근거 규칙만 들어 있고, 카카오 API를 호출하는 코드나 키는 없습니다.

### 2. 인자 근거 규칙 (`rules.py`)

```python
from agentdatakit import validate, get_pack
tools, rules = get_pack("kakao")
issues = validate(record, rules=rules)
```

| 오류 코드 | 의미 |
|---|---|
| `ungrounded_argument` | 인자 값이 앞선 원천 도구의 결과에 없음 (지어낸 값) |
| `missing_prerequisite` | 원천 도구를 부르기 전에 그 결과가 필요한 도구를 부름 |

값은 정확히 비교합니다(숫자는 값으로 비교). 좌표를 반올림하거나 자르면 일부러 실패하게 했습니다. 직접 규칙을 만들 때는 JSON 파일로 `[{"tool": "...", "args": ["..."], "from": ["..."]}]` 형식을 쓰고 `--rules 파일`로 넘깁니다.

### 3. 한국어 검사 (`korean.py`)

| 기능 | 설명 |
|---|---|
| 한글 비율 검사 | `language: ko` 레코드의 사용자 대사가 대부분 한글이 아니면 `low_hangul_ratio` |
| 한국어 정규화 | 띄어쓰기와 문장부호를 무시하고 비교. 중복 판단, 학습·평가셋 겹침, 정답 비교에 사용 |
| 말투 추정 | 문장 끝으로 존댓말/반말을 추정하고, 한 대화에서 섞였는지 집계 |
| 표현 유형 태그 | 지시어(그 식당, 아까), 상대 시간(내일 오후), 장소 표현(○○역 11번 출구), 비용·거리 질문 |

말투 추정과 태그는 어미와 패턴만 보는 간단한 휴리스틱입니다. 리포트에도 "estimate"로 표시하며, 사람이 검토할 신호로 써야 합니다.

### 4. 시나리오 기반 생성

Upstage 과제에서 쓰던 시나리오 형식을 그대로 받습니다.

```json
{"id": "kakao-m1", "type": "multi_turn",
 "user_query": "카카오 블로그에서 '제주도 흑돼지 맛집' 후기를 검색해서, 그 식당 이름을 알려줘.",
 "follow_up_queries": ["좋아. 그 식당의 정확한 좌표가 궁금해. 카카오맵에서 검색해 줘.", "..."],
 "task_description": "1턴 블로그 검색 -> 2턴 식당 좌표 -> ..."}
```

사용자 대사는 시나리오 그대로 고정하고, 어시스턴트 답변과 도구 호출·결과만 모델이 채웁니다. 결과가 검사를 통과하지 못하면 실패 이유를 프롬프트에 넣어 다시 생성합니다.

### 5. Upstage Solar 연결

```bash
export UPSTAGE_API_KEY=...   # 키는 저장소에 커밋하지 마세요
agentdatakit generate --provider upstage --model "$MODEL_ID" --pack kakao \
  --scenarios examples/kakao/scenarios.json --language ko --korean --output kakao.jsonl
```

OpenAI 호환 엔드포인트(`https://api.upstage.ai/v1`)를 씁니다. 모델 ID와 주소는 Upstage 공식 문서에서 최신 값을 확인하세요. 생성 호출에는 요금이 발생할 수 있습니다.

## CLI 요약

```bash
agentdatakit validate data.jsonl --pack kakao --korean      # 구조 + 근거 + 한글 비율
agentdatakit audit data.jsonl --pack kakao --korean         # 데이터셋 리포트 + 한국어 신호
agentdatakit evaluate gold.jsonl pred.jsonl --normalize ko  # 엄격 점수 + 정규화 점수
agentdatakit overlap train.jsonl eval.jsonl --normalize ko  # 학습·평가셋 겹침
```

## 한계

- 구조와 근거 검사는 사실 여부, 답변 품질, 학습 효과를 보장하지 않습니다.
- 근거 규칙은 정확히 같은 값만 인정합니다. 단위 변환이나 계산된 값은 다루지 않습니다.
- 예제의 가게 이름과 도구 결과는 모두 가상입니다. 실제 API 응답을 데이터에 넣을 때는 각 서비스 약관과 개인정보(작성자 이름 등)를 확인하세요.
- 실제 모델로 대량 생성한 통과율 통계는 아직 없습니다.
- 대회 베이스라인 코드와 샘플 데이터는 포함하지 않았습니다. 이 저장소의 코드는 독립적으로 작성했습니다.
