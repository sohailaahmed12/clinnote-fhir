"""Code lookup (SNOMED / RxNorm) from data/terminology.json. Owner: Sohaila.

No other schema module reads the JSON file directly: they all go through here.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "terminology.json"


@lru_cache(maxsize=1)
def _load() -> dict:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def system(kind: str) -> str:
    """Code system URL for conditions / medications / allergies."""
    return _load()[kind]["system"]


def codes(kind: str) -> list[str]:
    return sorted(_load()[kind]["codes"])


def lookup(kind: str, code: str) -> str | None:
    """Official display name for a code, or None if the code is not in our table."""
    return _load()[kind]["codes"].get(code)


def is_valid(kind: str, system_url: str, code: str) -> bool:
    return system_url == system(kind) and lookup(kind, code) is not None


def suggest(kind: str, text: str, limit: int = 3) -> list[dict]:
    """Closest codes for a piece of text, best first. Used for error hints and tooling."""
    section, t = _load()[kind], _norm(text)
    t_words, scored = set(t.split()), []
    for code, display in section["codes"].items():
        best = 0.0
        for cand in [display, *section.get("aliases", {}).get(code, [])]:
            c = _norm(cand)
            if c and t and (c in t or t in c):
                best = 1.0
                break
            c_words = set(c.split())
            if c_words and t_words:
                best = max(best, len(c_words & t_words) / len(c_words | t_words))
        if best >= 0.5:
            scored.append((best, code, display))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"system": section["system"], "code": c, "display": d} for _, c, d in scored[:limit]]


def prompt_vocabulary() -> str:
    """The allowed codes as text for the prompt (the schema enforces the same list)."""
    lines = ["Allowed codes (use ONLY these):"]
    for kind in ("conditions", "medications", "allergies"):
        lines.append(f"{kind} (system {system(kind)}):")
        lines += [f"  {c} = {d}" for c, d in sorted(_load()[kind]["codes"].items())]
    return "\n".join(lines)