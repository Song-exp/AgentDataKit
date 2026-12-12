"""Kakao tool definitions for Korean tool-calling datasets.

Definitions only: nothing in this module calls a Kakao API or reads a key. The three
tools form a dependency chain taken from the original Upstage tool-calling scenarios:
blog search -> place search (name to coordinates) -> car directions (coordinates only).
Because directions accept coordinates and not place names, a correct dialogue has to
call the place search first and copy its coordinates exactly; RULES checks that.
"""
from ..rules import GroundingRule

COORDINATE = {"type": "string", "pattern": r"^-?\d{1,3}(\.\d+)?$",
              "description": "Decimal degrees as a string, copied from kakao_search_place"}

TOOLS = [
    {
        "name": "kakao_search_blog",
        "description": "카카오 블로그 검색: 맛집·여행 후기 같은 블로그 글을 찾는다.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "검색어 (예: '제주도 흑돼지 맛집')"},
                "sort": {"type": "string", "enum": ["accuracy", "recency"], "description": "정렬: 정확도순 또는 최신순"},
                "page": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kakao_search_place",
        "description": "카카오 로컬 키워드 검색: 장소 이름으로 주소와 좌표(x=경도, y=위도)를 찾는다.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "장소 이름 (예: '제주국제공항')"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kakao_map_directions",
        "description": "카카오모빌리티 자동차 길찾기: 좌표 두 개로 거리, 소요 시간, 예상 택시비를 구한다. 장소 이름은 받지 않는다.",
        "parameters": {
            "type": "object",
            "properties": {
                "origin_x": {**COORDINATE, "description": "출발지 경도 (kakao_search_place 결과의 x)"},
                "origin_y": {**COORDINATE, "description": "출발지 위도 (kakao_search_place 결과의 y)"},
                "destination_x": {**COORDINATE, "description": "목적지 경도 (kakao_search_place 결과의 x)"},
                "destination_y": {**COORDINATE, "description": "목적지 위도 (kakao_search_place 결과의 y)"},
            },
            "required": ["origin_x", "origin_y", "destination_x", "destination_y"],
            "additionalProperties": False,
        },
    },
]

RULES = [
    GroundingRule("kakao_map_directions",
                  ("origin_x", "origin_y", "destination_x", "destination_y"),
                  ("kakao_search_place",)),
]

BRIEF = ("한국 사용자가 블로그 후기로 장소를 고르고, 그 장소까지 가는 시간과 택시비를 묻는 상황. "
         "가상의 가게 이름과 가상의 검색 결과만 사용한다.")
