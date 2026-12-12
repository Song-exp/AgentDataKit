"""Korean-language helpers.

Every check here is a lightweight heuristic over visible text. None of them is a
linguistic guarantee: treat the results as signals to review, not as verdicts.
"""
from collections import Counter
import re
import unicodedata

from .validation import Issue

_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_SENTENCE_SPLIT = re.compile(r"[.!?。…\n]+")
_TRAILING = re.compile(r"[\s~^ㅋㅎㅠㅜ!?.,…\"'()\[\]]+$")

# Sentence endings. Polite endings are checked first so "합니다" is not read as plain "다".
POLITE_ENDINGS = ("니다", "니까", "세요", "셔요", "에요", "예요", "어요", "아요", "해요", "까요", "죠", "요")
PLAIN_ENDINGS = ("줘", "해", "야", "어", "아", "지", "냐", "니", "자", "래", "게", "다", "라", "봐", "와", "까")

# Expression types that Korean tool-calling dialogues often need to resolve into arguments.
TAG_PATTERNS = {
    "deixis": re.compile(r"(그|이|저)\s?(식당|가게|빵집|카페|곳|장소|거|집)|아까|방금|거기|여기|저기"),
    "relative_time": re.compile(r"오늘|내일|모레|어제|그저께|이번\s?주|다음\s?주|주말|오전|오후|아침|저녁|밤|새벽|\d+\s?시"),
    "landmark": re.compile(r"\S+역|\d+번\s?출구|공항|터미널|정류장"),
    "cost_or_distance": re.compile(r"요금|택시비|비용|얼마|거리|소요\s?시간|몇\s?분|km|킬로"),
}


def hangul_ratio(text):
    """Share of Hangul among letter characters (0.0 when the text has no letters)."""
    if not isinstance(text, str):
        return 0.0
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return 0.0
    return sum(bool(_HANGUL.match(ch)) for ch in letters) / len(letters)


def normalize_ko(text):
    """NFKC, case-fold, then drop whitespace and punctuation.

    Makes "제주 국제공항" and "제주국제공항!" compare equal. It does not handle
    synonyms, typos or particles, so it remains an exact comparison on a cleaner form.
    """
    if not isinstance(text, str):
        return text
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text
                   if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def speech_level(sentence):
    """Return "polite", "plain" or "unknown" from the sentence ending (heuristic)."""
    if not isinstance(sentence, str):
        return "unknown"
    core = _TRAILING.sub("", sentence.strip())
    if not core or not _HANGUL.search(core[-1]):
        return "unknown"
    if core.endswith(POLITE_ENDINGS):
        return "polite"
    if core.endswith(PLAIN_ENDINGS):
        return "plain"
    return "unknown"


def _user_texts(record):
    messages = record.get("messages") if isinstance(record, dict) else None
    if not isinstance(messages, list):
        return []
    return [m["content"] for m in messages
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]


def speech_levels(record):
    """Count speech levels over every user sentence in a record."""
    counts = Counter()
    for text in _user_texts(record):
        for sentence in _SENTENCE_SPLIT.split(text):
            if sentence.strip():
                counts[speech_level(sentence)] += 1
    return counts


def detect_tags(record):
    """Expression types found in user messages, e.g. deixis or relative time."""
    text = "\n".join(_user_texts(record))
    return sorted(tag for tag, pattern in TAG_PATTERNS.items() if pattern.search(text))


def is_korean(record):
    return isinstance(record, dict) and isinstance(record.get("language"), str) \
        and record["language"].lower().split("-")[0] == "ko"


def validate_korean(record, min_hangul_ratio=0.5):
    """Issues for Korean records whose user messages are mostly not Hangul.

    Records whose language is not Korean return no issues.
    """
    if not is_korean(record):
        return []
    issues = []
    messages = record.get("messages") if isinstance(record.get("messages"), list) else []
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
            ratio = hangul_ratio(msg["content"])
            if ratio < min_hangul_ratio:
                issues.append(Issue(f"messages[{i}]", "low_hangul_ratio",
                                    f"Hangul ratio {ratio:.2f} is below {min_hangul_ratio}"))
    return issues


def korean_report(records, min_hangul_ratio=0.5):
    """Dataset-level Korean signals. Speech-level mixing is an estimate from endings."""
    rows = [r for r in records if is_korean(r)]
    low, mixed, tags = 0, 0, Counter()
    levels = Counter()
    for row in rows:
        if validate_korean(row, min_hangul_ratio):
            low += 1
        counts = speech_levels(row)
        levels.update(counts)
        if counts["polite"] and counts["plain"]:
            mixed += 1
        tags.update(detect_tags(row))
    return {"korean_records": len(rows), "low_hangul_records": low,
            "speech_level_mixed_records_estimate": mixed,
            "user_sentence_speech_levels_estimate": dict(levels),
            "expression_tag_counts": dict(sorted(tags.items()))}
