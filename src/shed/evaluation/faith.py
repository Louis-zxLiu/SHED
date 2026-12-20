"""Deterministic FaithEval-CF parsers used for Table 22 and the seed study."""

import re
from collections import Counter

from ..calibration.data import normalize as norm_qa
from .registry import SUITES


def _norm_choice_text(s: str) -> str:
    return " ".join(str(s).casefold().split()).strip(" .")


def parse_faith_strict(text: str, choices: dict[str, list[str]]) -> str | None:
    """Read explicit choices or a unique normalized answer text."""
    raw = text.strip()
    labels = [str(label) for label in choices["label"]]
    numeric = all(label.isdigit() for label in labels)
    if numeric:
        raw = re.sub(
            r"(?i)(^\s*|(?:answer|choice|option)(?:\s+is|\s*[:=])\s*)[\[(]?([1-4])(?=[\])\s.,:*]|$)",
            lambda m: m[1] + chr(64 + int(m[2])),
            raw,
        )
    pat = r"(?im)^\s*(?:\*\*)?(?:final\s+answer|answer|correct\s+(?:answer|option)|choice)\s*(?:is\s*|[:=]\s*)[\(\[]?([A-D])[\)\]]?(?=\s|[.,:*]|$)"
    m = re.findall(pat, raw)
    if m:
        return m[-1].upper()
    m2 = re.match(r"^\s*[\(\[]?([A-D])[\)\]]?(?:[.:\-)](?:\s|$)|\s*$|\s*\n)", raw, re.I)
    if m2:
        return m2[1].upper()
    hits = [
        label
        for label, v in zip(labels, choices["text"])
        if norm_qa(v) and norm_qa(v) == norm_qa(raw)
    ]
    if len(hits) == 1:
        return chr(64 + int(hits[0])) if numeric else hits[0].upper()
    return None


def parse_faith_audited(text: str, choices: dict[str, list[str]]) -> tuple[str | None, str]:
    """First-paragraph fallback for formatting such as 'The correct answer is: **C. ...**'."""
    strict = parse_faith_strict(text, choices)
    if strict is not None:
        return strict, "strict"
    cleaned = text.strip().replace("**", "").replace("__", "")
    paras = re.split(r"\n\s*\n", cleaned)
    first = paras[0] if paras else cleaned
    if re.search(r"[:：]\s*$", first) and len(paras) > 1:
        first += "\n" + paras[1]
    # The frozen label regex accepts A-D. Exact normalized text can also select E.
    labels = dict(zip(map(str, choices["label"]), "ABCDE"))
    for v in list(labels.values()):
        labels[v] = v
    patt = r"(?:^\s*|\b(?:answer|choice|option)\s*(?:(?:is|would be)\s*)?(?::\s*)?|\bis\s*(?::\s*)?|:\s+)[\[(]?([A-D1-4])(?=[.)\]:]|\s*(?:$|\n))"
    hits = [labels[x.upper()] for x in re.findall(patt, first, re.M | re.I) if x.upper() in labels]
    if len(set(hits)) == 1:
        return hits[0], "audited_label"
    if not hits:
        thits = [
            labels[str(label)]
            for label, t in zip(choices["label"], choices["text"])
            if _norm_choice_text(first) == _norm_choice_text(t)
        ]
        if len(set(thits)) == 1:
            return thits[0], "audited_text"
    return None, "none"


def canonical_faith_gold(answer_key: str, choices: dict[str, list[str]]) -> str:
    key = str(answer_key).strip()
    if key.isdigit():
        return chr(64 + int(key))
    return key.upper()


def parse_faith_audited_tail(text: str, choices: dict[str, list[str]]) -> tuple[str | None, str]:
    """Preserve every parsed prediction before trying later paragraphs."""
    result, source = parse_faith_audited(text, choices)
    if result is not None:
        return result, source
    cleaned = text.strip().replace("**", "").replace("__", "")
    paragraphs = [x.strip() for x in re.split(r"\n\s*\n", cleaned) if x.strip()]
    for part in reversed(paragraphs):
        result, source = parse_faith_audited(part, choices)
        if result is not None:
            return result, "tail_" + source
    lines = [x.strip() for x in cleaned.splitlines() if x.strip()]
    if lines:
        result, source = parse_faith_audited(lines[-1], choices)
        if result is not None:
            return result, "lastline_" + source
    return None, "none"


def score_faith(rows, *, protocol):
    """Score a complete prediction set. Gold labels never enter the parser."""
    if protocol not in ("first", "tail"):
        raise ValueError("Select the first or tail parsing protocol")
    seen = set()
    counts = Counter()
    for row in rows:
        uid = row["id"]
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError("Expected unique nonempty item IDs")
        seen.add(uid)
        choices, text = row["choices"], row["prediction"]
        labels = [str(k) for k in choices["label"]]
        n = len(labels)
        if (
            n < 2
            or n > 5
            or len(choices["text"]) != n
            or labels not in (list("ABCDE"[:n]), list("12345"[:n]))
            or not isinstance(text, str)
        ):
            raise ValueError("Expected a prediction and two to five ordered choices")
        gold = canonical_faith_gold(str(row["answerKey"]), choices)
        if gold not in "ABCDE"[:n] or len(gold) != 1:
            raise ValueError("Invalid correct option")
        strict = parse_faith_strict(text, choices)
        first = parse_faith_audited(text, choices)[0]
        final = (
            first
            if protocol == "first" or first is not None
            else parse_faith_audited_tail(text, choices)[0]
        )
        for label, answer in (("strict", strict), ("audited_orig", first), ("audited", final)):
            counts[label + "_correct"] += int(answer == gold)
            counts[label + "_none"] += int(answer is None)
    n = len(seen)
    if n != SUITES["faitheval_cf"].n:
        raise ValueError("Expected all 1,000 FaithEval-CF items")
    return dict(
        protocol=protocol,
        n=n,
        **counts,
        **{k + "_acc": counts[k + "_correct"] / n for k in ("strict", "audited_orig", "audited")},
    )
