"""Ready-made Korean tool packs: tool definitions plus grounding rules, no API calls."""
from . import kakao

PACKS = {"kakao": kakao}


def get_pack(name):
    """Return (tools, rules) for a named pack."""
    if name not in PACKS:
        raise ValueError(f"Unknown pack {name!r}; choose one of {', '.join(sorted(PACKS))}")
    module = PACKS[name]
    return module.TOOLS, module.RULES


__all__ = ["PACKS", "get_pack"]
