"""The public interchange format is one validated JSON object per line."""

import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

CAPS = {"fc": 1024, "code": 1024, "math": 2048, "nq_open": 128, "squad": 128}
COUNTS = {"fc": 320, "code": 256, "math": 256, "nq_open": 256, "squad": 192}


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]


def validate(rows, *, paper=True):
    if not rows or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Calibration IDs must be non-empty and distinct")
    for r in rows:
        if not r["uid"] or r["domain"] not in CAPS or not r["messages"]:
            raise ValueError("Invalid calibration row")
        if r["domain"] in ("squad", "nq_open"):
            reference(r)
    if paper and Counter(r["domain"] for r in rows) != COUNTS:
        raise ValueError("Expected the 1,280-example distribution in the paper")
    return rows


def normalize(text):
    text = (
        unicodedata.normalize("NFKC", str(text))
        .lower()
        .translate(str.maketrans("", "", string.punctuation))
    )
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def validate_answers(answers):
    """Validate aliases before iterating so a string cannot become one answer per letter."""
    if (
        not isinstance(answers, list)
        or not answers
        or any(not isinstance(answer, str) or not answer.strip() for answer in answers)
    ):
        raise ValueError("answers must be a nonempty list of nonempty strings")
    return [answer.strip() for answer in answers]


def reference(row, *, family=None):
    answers = validate_answers(row.get("answers"))
    if "context" in row and "question" in row:
        context, question = row["context"], row["question"]
    else:
        text = row["messages"][0]["content"]
        if row["domain"] == "nq_open" and text.startswith("Reference:\n"):
            context, question = text.removeprefix("Reference:\n").rsplit("\n\n", 1)
        elif (
            row["domain"] == "squad"
            and text.startswith("Context:\n")
            and text.endswith("\nAnswer concisely based on the context.")
        ):
            context, question = (
                text.removeprefix("Context:\n")
                .removesuffix("\nAnswer concisely based on the context.")
                .rsplit("\n\nQuestion: ", 1)
            )
        else:
            raise ValueError("Provide explicit QA context and question")
    # LLaDA's reference replay preserves the passage verbatim, including edge spaces.
    if family != "llada22":
        context = context.strip()
    question = question.strip()
    if not question or not context.strip():
        raise ValueError("Missing reference data")
    content = " " + normalize(context) + " "
    answer = next(
        (a for a in answers if normalize(a) and " " + normalize(a) + " " in content), answers[0]
    )
    opened = (
        "Answer the question using the reference with only a short phrase (a few words). Do not provide any explanation.\n\nReference:\n"
        + context
        + "\n\nQuestion: "
        + question
    )
    closed = (
        "Answer the question with only a short phrase (a few words). Do not provide any explanation.\n\nQuestion: "
        + question
    )
    return opened, closed, answer


def render(tokenizer, messages, tools=None, *, family=None):
    if family == "llada22":
        cleaned = [{**m, "content": ""} if m.get("content") is None else m for m in messages]
        text = tokenizer.apply_chat_template(
            cleaned, tools=tools or None, tokenize=False, add_generation_prompt=True
        )
        if not text.rstrip().endswith("<role>assistant</role>"):
            raise ValueError("Unexpected LLaDA assistant prefix")
        return list(tokenizer.encode(text, add_special_tokens=False))
    kw = {"add_generation_prompt": True, "enable_thinking": False, "tokenize": True}
    if tools:
        kw["tools"] = tools
    ids = tokenizer.apply_chat_template(messages, **kw)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    if isinstance(ids[0], list):
        ids = ids[0]
    return list(map(int, ids))


def stops(tokenizer, *, family=None):
    if family == "llada22":
        from ..models import LLADA_EOS, LLADA_ROLE_END

        return [LLADA_ROLE_END, LLADA_EOS]
    eos = tokenizer.eos_token_id
    special = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = [special] + (eos if isinstance(eos, list) else [eos])
    result = list(
        dict.fromkeys(
            i
            for i in ids
            if isinstance(i, int) and i >= 0 and i != getattr(tokenizer, "unk_token_id", None)
        )
    )
    if not result:
        raise ValueError("No stop ID in tokenizer")
    return result
