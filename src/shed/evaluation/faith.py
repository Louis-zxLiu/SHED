"""FaithEval-CF answer extraction (Table 29). Only the scorer sees the answer key."""

import re
from collections import Counter

from ..calibration.data import normalize
from .registry import SUITES

LETTERS = "ABCDE"
DIGITS = "12345"
# The study's explicit-label rules cover the first four choices. A fifth
# choice can still be identified by its full text.
_NUMBER = re.compile(
    r"(^\s*|(?:answer|choice|option)(?:\s+is|\s*[:=])\s*)"
    r"[\[(]?([1-4])(?=[\])\s.,:*]|$)",
    re.I,
)
_DECLARATION = re.compile(
    r"^\s*(?:\*\*)?(?:(?:final\s+|correct\s+)?answer|correct\s+option|choice)"
    r"\s*(?:is\s*|[:=]\s*)[\[(]?([A-D])[\])]?(?=\s|[.,:*]|$)",
    re.I | re.M,
)
_INITIAL = re.compile(r"^[\[(]?([A-D])[\])]?(?:[.:\-)](?:\s|$)|\s*$|\s*\n)", re.I)
_FALLBACK = re.compile(
    r"(?:^\s*|\b(?:answer|choice|option)\s*(?:(?:is|would be)\s*)?(?::\s*)?"
    r"|\bis\s*(?::\s*)?|:\s+)[\[(]?([A-D1-4])(?=[.)\]:]|\s*(?:$|\n))",
    re.I | re.M,
)
_BREAK = re.compile(r"\n\s*\n")


def _unique_text(text, choices, norm):
    wanted = norm(text)
    matches = [i for i, option in enumerate(choices["text"]) if norm(option) == wanted]
    if wanted and len(matches) == 1:
        return LETTERS[matches[0]]
    return None


def parse_faith_strict(text, choices):
    response = text.strip()
    if all(str(x).isdigit() for x in choices["label"]):
        response = _NUMBER.sub(lambda m: m[1] + LETTERS[int(m[2]) - 1], response)
    labels = _DECLARATION.findall(response)
    if labels:
        return labels[-1].upper()
    first = _INITIAL.match(response)
    if first:
        return first[1].upper()
    return _unique_text(response, choices, normalize)


def _plain(text):
    return text.strip().replace("**", "").replace("__", "")


def _option_text(text):
    return " ".join(str(text).casefold().split()).strip(" .")


def parse_faith_audited(text, choices):
    strict = parse_faith_strict(text, choices)
    if strict is not None:
        return strict, "strict"

    first, *rest = _BREAK.split(_plain(text), maxsplit=2)
    if rest and first.rstrip().endswith((":", "：")):
        first += "\n" + rest[0]
    options = choices["label"]
    mapping = {str(label): LETTERS[i] for i, label in enumerate(options)}
    mapping.update({letter: letter for letter in LETTERS[: len(options)]})
    found = {mapping[label] for label in _FALLBACK.findall(first.upper()) if label in mapping}
    if len(found) == 1:
        return found.pop(), "audited_label"
    if not found:
        full = _unique_text(first, choices, _option_text)
        if full:
            return full, "audited_text"
    return None, "none"


def _tail(text, choices):
    content = _plain(text)
    for paragraph in reversed(_BREAK.split(content)):
        if paragraph.strip():
            label, rule = parse_faith_audited(paragraph, choices)
            if label:
                return label, "tail_" + rule
    last = next((line.strip() for line in reversed(content.splitlines()) if line.strip()), None)
    if last:
        label, rule = parse_faith_audited(last, choices)
        if label:
            return label, "lastline_" + rule
    return None, "none"


def parse_faith_audited_tail(text, choices):
    first = parse_faith_audited(text, choices)
    return first if first[0] else _tail(text, choices)


def canonical_faith_gold(answer_key, choices):
    size = len(choices["label"])
    label = str(answer_key).strip().upper()
    if len(label) == 1 and label in DIGITS[:size]:
        return LETTERS[DIGITS.index(label)]
    if len(label) == 1 and label in LETTERS[:size]:
        return label
    raise ValueError("Invalid correct option")


def score_faith(rows, *, protocol):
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
        labels = list(map(str, choices["label"]))
        size = len(labels)
        if (
            not isinstance(text, str)
            or not 2 <= size <= 5
            or len(choices["text"]) != size
            or labels not in (list(LETTERS[:size]), list(DIGITS[:size]))
        ):
            raise ValueError("Expected a prediction and two to five ordered choices")
        gold = canonical_faith_gold(row["answerKey"], choices)
        first, rule = parse_faith_audited(text, choices)
        strict = first if rule == "strict" else None
        final = first
        if first is None and protocol == "tail":
            final = _tail(text, choices)[0]
        for name, choice in (("strict", strict), ("audited_orig", first), ("audited", final)):
            counts[name + "_correct"] += choice == gold
            counts[name + "_none"] += choice is None
    n = len(seen)
    if n != SUITES["faitheval_cf"].n:
        raise ValueError("Expected all 1,000 FaithEval-CF items")
    for name in ("strict", "audited_orig", "audited"):
        counts[name + "_acc"] = counts[name + "_correct"] / n
    return dict(protocol=protocol, n=n, **counts)
