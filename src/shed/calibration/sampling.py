"""Deterministic proportional draws from the decontaminated candidate pool."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .data import validate

QUOTAS = {
    "fc": {"single": 112, "next_call": 96, "synthesis": 48, "parallel": 32, "no_call": 32},
    "math": {"gsm8k": 90, "hendrycks": 166},
    "code": {"mbpp": 48, "magicoder": 208},
    "nq_open": {"nq_open": 256},
    "squad": {"squad": 192},
}
EDGES = {
    "fc": [512, 768, 1024, 1280],
    "squad": [128, 256, 512],
    "nq_open": [512, 768, 896],
    "code": [64, 128, 256, 512],
    "math": [64, 128, 256],
}


def priority(*args):
    return hashlib.sha256(
        json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def allocate(sizes, k):
    total = sum(sizes.values())
    if not 0 < k <= total:
        raise ValueError("Insufficient candidates for stratum")
    counts = {b: k * n // total for b, n in sizes.items()}
    for b in sorted(sizes, key=lambda b: (-(k * sizes[b] % total), b))[: k - sum(counts.values())]:
        counts[b] += 1
    return counts


def choose(rows, seed, quotas=QUOTAS):
    pools = defaultdict(lambda: defaultdict(list))
    for r in rows:
        d, label = r["domain"], r["stratum"]
        if label == "hendrycks":
            item = json.loads(r["payload"])
            bucket = item["topic"] + "|" + item["level"]
        else:
            n = max(r["qwen36_tokens"], r["qwen4_tokens"])
            bucket = "length_bin_" + str(sum(n > k for k in EDGES[d]))
        pools[d, label][bucket].append((r["uid"], r["key"], r["group_id"]))
    used, docs, selected = set(), set(), []
    for domain, groups in quotas.items():
        for label, k in groups.items():
            bins = pools[domain, label]
            sizes = {b: len(items) for b, items in bins.items()}
            counts = allocate(sizes, k)
            for b in sorted(bins, key=lambda b: (sizes[b], b)):
                left = counts[b]
                if not left:
                    continue
                for uid, key, group in sorted(
                    bins[b], key=lambda x: priority("draw-v2", seed, domain, label, b, x[0])
                ):
                    if key in used or group in docs:
                        continue
                    used.add(key)
                    docs.add(group)
                    selected.append(uid)
                    left -= 1
                    if not left:
                        break
                if left:
                    raise ValueError("Too few independent groups in bin")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate candidate IDs")
    return sorted(selected, key=lambda uid: priority("order-v2", seed, uid))


def sample(folder, seed, out):
    import pyarrow.parquet as pq

    def stream():
        for d in QUOTAS:
            columns = [
                "uid",
                "domain",
                "stratum",
                "key",
                "group_id",
                "qwen36_tokens",
                "qwen4_tokens",
                "payload",
            ]
            for b in pq.ParquetFile(Path(folder) / (d + ".parquet")).iter_batches(
                batch_size=1024, columns=columns
            ):
                yield from b.to_pylist()

    order = choose(stream(), seed)
    chosen = set(order)
    items = {r["uid"]: json.loads(r["payload"]) for r in stream() if r["uid"] in chosen}
    draw = validate([items[k] for k in order])
    if [r["uid"] for r in draw] != order:
        raise ValueError("Payload ID mismatch")
    with Path(out).open("x", encoding="utf8", newline="\n") as f:
        for r in draw:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
