# AgentDataKit (한국어)

LLM 에이전트의 **도구 호출(tool calling) 학습·평가용 데이터셋**을 만들고, 구조와 인자 근거를 자동으로 검사하고, 정답과 비교하는 파이썬 키트입니다. 한국 서비스 API 도구 팩과 한국어 검사 기능이 들어 있습니다.

**상태:** 0.3.1 알파, PyPI 공개. 실제 모델 연결 검증은 아직 하지 않았습니다.

English: [README.md](README.md)

## 왜 만들었나

카카오 검색·지도·길찾기 API로 한국어 멀티툴 대화 데이터를 만들면서, 생성된 데이터가 겉으로는 멀쩡해도 다음과 같은 문제가 자주 생겼습니다.

- 선언하지 않은 함수를 부르거나, 인자 타입이 틀림
- 도구 결과가 빠지거나, 대화 턴 구조가 어긋남
- **좌표처럼 앞 도구의 결과를 그대로 써야 하는 값을 모델이 지어냄**
- 띄어쓰기만 다른 같은 질문이 중복으로 섞임

AgentDataKit은 이런 문제를 데이터셋 단계에서 걸러내는 품질 관문입니다. 도구를 실제로 실행하지는 않습니다.

## 설치

파이썬 3.10 이상이 필요합니다.

```bash
pip install agentdatakit                 # 검증, 점검, 평가, 한국어 검사
pip install "agentdatakit[openai]"       # + OpenAI·Upstage Solar로 생성
pip install "agentdatakit[anthropic]"    # + Anthropic으로 생성
pip install "agentdatakit[huggingface]"  # + Hugging Face Dataset으로 내보내기
```

## 빠르게 써 보기 (오프라인, 키 불필요)

예제 파일은 저장소에 있으므로 데모는 저장소를 받아서 실행합니다.

```bash
git clone https://github.com/Song-exp/AgentDataKit.git
cd AgentDataKit
pip install .
python examples/kakao/run_offline.py
```

데모가 보여주는 것:
1. 카카오 예제 4건이 구조, 근거 규칙, 한국어 검사를 모두 통과
2. 좌표 하나를 지어내면 구조 검사는 통과하지만 근거 규칙에서 `ungrounded_argument`로 걸림
3. "제주국제공항"과 "제주 국제공항"은 엄격 비교로는 다르지만, 한국어 정규화 비교로는 같음
4. 시나리오의 사용자 대사를 고정한 채 대화를 생성 (가짜 모델로 재생)
5. 데이터셋 단위 한국어 신호 리포트

## 데이터 형식

레코드마다 고유한 `id`, `language`, `mode`(`single_turn` 또는 `multi_turn`), 도구 정의 목록, 메시지 목록이 있습니다. 도구 결과는 어떤 JSON 값이든 되지만, 앞에서 아직 답하지 않은 호출 하나에 정확히 대응해야 합니다. 예시는 `examples/kakao/gold.jsonl`에 있습니다.

## 핵심 기능

### 1. 구조 검사

- 도구 인자를 JSON Schema 2020-12로 검사합니다 (필수값, 중첩 타입). 외부 스키마 참조는 막혀 있습니다.
- 선언된 도구 이름, 호출 ID 중복, 짝 없는 결과, 대화 순서, 마지막 답변 유무, 모드별 사용자 턴 수를 확인합니다.
- 레코드 ID 중복을 보고하고, 잘못된 입력이 있으면 CLI가 0이 아닌 종료 코드를 돌려줍니다.

### 2. 인자 근거 규칙

```python
from agentdatakit import validate, get_pack
tools, rules = get_pack("kakao")
issues = validate(record, rules=rules)
```

| 오류 코드 | 의미 |
|---|---|
| `ungrounded_argument` | 인자 값이 앞선 원천 도구의 결과에 없음 (지어낸 값) |
| `missing_prerequisite` | 원천 도구를 부르기 전에 그 결과가 필요한 도구를 부름 |

값은 정확히 비교합니다 (숫자는 값으로 비교). 좌표를 반올림하거나 자르면 일부러 실패하게 했습니다. 직접 규칙을 만들 때는 JSON 파일로 `[{"tool": "...", "args": ["..."], "from": ["..."]}]` 형식을 쓰고 `--rules 파일`로 넘깁니다.

### 3. 카카오 도구 팩 (`--pack kakao`)

| 도구 | 하는 일 | 입력 |
|---|---|---|
| `kakao_search_blog` | 블로그 후기 검색 | 검색어, 정렬 (정확도/최신) |
| `kakao_search_place` | 장소 이름으로 주소·좌표 검색 | 장소 이름 |
| `kakao_map_directions` | 좌표 두 개로 거리·시간·택시비 | **좌표만** (장소 이름 불가) |

길찾기는 좌표만 받기 때문에, 올바른 대화라면 먼저 장소 검색을 하고 그 결과의 좌표를 그대로 옮겨 써야 합니다. 이 팩에는 도구 정의와 근거 규칙만 들어 있고, 카카오 API를 호출하는 코드나 키는 없습니다.

### 4. 한국어 검사

| 기능 | 설명 |
|---|---|
| 한글 비율 검사 | `language: ko` 레코드의 사용자 대사가 대부분 한글이 아니면 `low_hangul_ratio` (`--korean`) |
| 한국어 정규화 | 띄어쓰기와 문장부호를 무시하고 비교. 정답 비교, 중복 판단, 학습·평가셋 겹침에 사용 |
| 말투 추정 | 문장 끝으로 존댓말/반말을 추정하고, 한 대화에서 섞였는지 집계 |
| 표현 유형 태그 | 지시어 (그 식당, 아까), 상대 시간 (내일 오후), 장소 표현 (○○역 11번 출구), 비용·거리 질문 |

말투 추정과 태그는 어미와 패턴만 보는 간단한 휴리스틱입니다. 리포트에도 "estimate"로 표시하며, 사람이 검토할 신호로 써야 합니다.

### 5. 정답 비교 (평가)

정답과 예측의 도구 호출을 사용자 턴, 호출 순서, 함수 이름, 정규화한 인자 단위로 비교해 정밀도·재현율·F1을 계산합니다. 한 번에 병렬로 부른 호출은 순서를 보지 않습니다. `--normalize ko`를 주면 엄격 점수 옆에 한국어 정규화 점수를 함께 보여줍니다.

### 6. 데이터셋 점검과 내보내기

- `audit`: 잘못된 레코드, ID 중복, 대화 중복, 언어·모드 분포, 선언했지만 안 쓰인 도구, `--korean`일 때 한국어 신호
- `overlap`: 두 데이터셋 사이에 같은 사용자 대화가 있는지 (학습·평가셋 누수). 바꿔 쓴 문장은 잡지 못합니다.
- `convert`: OpenAI 또는 Anthropic 메시지 형식으로 변환. 형식 변환이며 파인튜닝 동작을 보장하지는 않습니다.
- `to_huggingface(records)`: 로컬 Hugging Face Dataset으로 변환. 자동 업로드는 없습니다.

### 7. 데이터 생성

```python
import os
from agentdatakit import DatasetBuilder, get_pack, export

tools, rules = get_pack("kakao")
builder = DatasetBuilder("upstage", model=os.environ["MODEL_ID"], language="ko")
rows = builder.generate(tools=tools, brief="가상의 맛집과 택시비 질문",
                        mode="multi_turn", num_samples=5, rules=rules, korean=True)
export(rows, "train.jsonl")
```

- **시나리오 기반 생성**: `generate_from_scenarios`는 시나리오(`type`, `user_query`, `follow_up_queries`, `task_description`)의 사용자 대사를 그대로 고정하고, 어시스턴트 답변과 도구 호출·결과만 모델이 채웁니다.
- 생성 결과가 구조, 근거 규칙, 한국어 검사를 통과하지 못하면 실패 이유를 프롬프트에 넣어 다시 생성합니다. 같은 배치 안의 중복 대화는 버립니다.
- 모델 연결: `"openai"` (OpenAI 호환 엔드포인트 포함, `base_url`), `"upstage"` (Solar, `UPSTAGE_API_KEY`), `"anthropic"`, 또는 `complete(prompt) -> str`을 구현한 객체. 모델 ID는 항상 직접 지정합니다. 생성 호출에는 요금이 발생할 수 있습니다.

```bash
export UPSTAGE_API_KEY=...   # 키는 저장소에 커밋하지 마세요
agentdatakit generate --provider upstage --model "$MODEL_ID" --pack kakao \
  --scenarios examples/kakao/scenarios.json --language ko --korean --output kakao.jsonl
```

Upstage는 OpenAI 호환 엔드포인트(`https://api.upstage.ai/v1`)를 씁니다. 모델 ID와 주소는 Upstage 공식 문서에서 최신 값을 확인하세요.

## CLI 요약

```bash
agentdatakit validate data.jsonl --pack kakao --korean      # 구조 + 근거 + 한글 비율
agentdatakit audit data.jsonl --pack kakao --korean         # 데이터셋 리포트 + 한국어 신호
agentdatakit evaluate gold.jsonl pred.jsonl --normalize ko  # 엄격 점수 + 정규화 점수
agentdatakit overlap train.jsonl eval.jsonl --normalize ko  # 학습·평가셋 겹침
agentdatakit convert data.jsonl out.jsonl --format openai   # 메시지 형식 변환
```

## 한계

- 구조와 근거 검사는 사실 여부, 답변 품질, 안전성, 학습 효과를 보장하지 않습니다.
- 근거 규칙은 정확히 같은 값만 인정합니다. 단위 변환이나 계산된 값은 다루지 않습니다.
- 평가기는 독립 구현이며 BFCL 구현이 아닙니다.
- 모델 연결 코드는 가짜 객체로만 테스트했습니다. 실제 모델로 대량 생성한 통과율 통계는 아직 없습니다.
- 예제의 가게 이름과 도구 결과는 모두 가상입니다. 실제 API 응답을 데이터에 넣을 때는 각 서비스 약관과 개인정보(작성자 이름 등)를 확인하세요.
- 대회 베이스라인 코드와 샘플 데이터는 포함하지 않았습니다. 이 저장소의 코드는 독립적으로 작성했습니다.

## 개발

```bash
pip install -e ".[dev]"
python -m pytest -q
python benchmarks/structural_checks.py
```

기여 방법은 [CONTRIBUTING.md](CONTRIBUTING.md), 앞으로의 계획은 [ROADMAP.md](ROADMAP.md)를 보세요. MIT 라이선스입니다.
