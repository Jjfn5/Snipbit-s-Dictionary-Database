"""Puts example sentences inside the sense they belong to.

Each sense in `meaning` may carry "x": [{"t": sentence, "tr": translation}].
Two sources: the upstream dictionary's own per-sense examples (added by the
builders) and examples/<lang>/gemini.jsonl (added here).

A jsonl row names its sense with "gloss" (see sense_key). Older rows have no
"gloss": they were all written for the word's first sense.
"""
from __future__ import annotations

import json
from pathlib import Path

from langs import LANGS

ROOT = Path(__file__).resolve().parents[1]
MAX_PER_SENSE = 3


def sense_key(group: dict) -> str:
    return "; ".join(group.get("g", [])[:3])


def default_path(source: str) -> Path:
    code = next(l.code for l in LANGS.values() if l.source == source)
    return ROOT / "examples" / code / "gemini.jsonl"


def load(path: Path) -> dict:
    """{(word, reading): {sense key, or None for first sense: [example, ...]}}"""
    out: dict = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not any(c.isalpha() for c in r["word"]):
                continue  # emoji / symbol headwords
            senses = out.setdefault((r["word"], r.get("reading") or ""), {})
            senses.setdefault(r.get("gloss"), []).append(
                {"t": r["sentence"], "tr": r["translation"]})
    return out


def merge(group: dict, extra: list) -> None:
    have = list(group.get("x", []))
    seen = {e["t"] for e in have}
    for e in extra:
        if len(have) >= MAX_PER_SENSE:
            break
        if e["t"] not in seen:
            seen.add(e["t"])
            have.append(e)
    if have:
        group["x"] = have


def attach(rows, examples: dict):
    """Rewrites column 5 (meaning) of builder rows. Each (word, reading) is
    filled once, on its first row, which is the one the generator reads."""
    for row in rows:
        senses = examples.pop((row[1], row[3] or ""), None)
        if senses:
            groups = json.loads(row[5])
            for i, group in enumerate(groups):
                extra = senses.get(sense_key(group), [])
                if i == 0:
                    extra = extra + senses.get(None, [])
                merge(group, extra)
            meaning = json.dumps(groups, ensure_ascii=False, separators=(",", ":"))
            row = (*row[:5], meaning, *row[6:])
        yield row
