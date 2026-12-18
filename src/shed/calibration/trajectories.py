"""Generate private calibration trajectories through an OpenAI-compatible completion API."""

import json
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .data import CAPS, read_rows, render, stops


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirect refused for calibration requests")


def completion(endpoint, payload):
    url = urlparse(endpoint)
    if url.username or url.password or url.query or url.fragment or not url.hostname:
        raise ValueError("Use a credential-free base URL")
    if url.scheme != "https" and not (
        url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
    ):
        raise ValueError("Remote endpoints require HTTPS")
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("SHED_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    req = Request(
        endpoint.rstrip("/") + "/completions", data=json.dumps(payload).encode(), headers=headers
    )
    with build_opener(NoRedirect()).open(req, timeout=240) as response:
        choice = json.load(response)["choices"][0]
    text = choice["text"]
    if choice["finish_reason"] not in ("stop", "length") or "<think>" in text or "</think>" in text:
        raise ValueError("Unexpected termination or thinking mode")
    return text, choice["finish_reason"]


def _native_qwen3(rows, tokenizer, model, seed, stop):
    """Preserve native Qwen3 output token IDs, including length-capped completions."""
    from vllm import LLM, SamplingParams

    if not rows:
        return
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=32,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        seed=seed,
        disable_log_stats=True,
    )
    for cap in sorted(set(CAPS.values())):
        subset = [r for r in rows if CAPS[r["domain"]] == cap]
        for start in range(0, len(subset), 64):
            batch = subset[start : start + 64]
            prompts = [render(tokenizer, r["messages"], r.get("tools")) for r in batch]
            sp = SamplingParams(temperature=0.0, max_tokens=cap, stop_token_ids=[stop[0]])
            answers = llm.generate([dict(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
            for row, prompt, answer in zip(batch, prompts, answers, strict=True):
                result = answer.outputs[0]
                yield row, prompt, list(result.token_ids), result.finish_reason


def _endpoint(rows, tokenizer, endpoint, served_model, seed, stop):
    for row in rows:
        prompt = render(tokenizer, row["messages"], row.get("tools"))
        text, finish = completion(
            endpoint,
            dict(
                model=served_model,
                prompt=prompt,
                temperature=0,
                seed=seed,
                stop_token_ids=stop,
                max_tokens=CAPS[row["domain"]],
            ),
        )
        yield row, prompt, list(tokenizer.encode(text, add_special_tokens=False)), finish


def generate(rows, tokenizer, family, seed, endpoint, served_model, output, *, native_model=None):
    output = Path(output)
    targets = {r["uid"]: r for r in rows}
    if len(targets) != len(rows):
        raise ValueError("Duplicate calibration ID")
    if native_model is not None:
        if family != "qwen3" or endpoint or served_model:
            raise ValueError("Native generation requires a Qwen3 parent only")
        served_model = "qwen3-native"
    elif not endpoint or not served_model:
        raise ValueError("Specify an endpoint and served model")
    done = set()
    if output.exists():
        for entry in read_rows(output):
            uid = entry["uid"]
            r = targets[uid]
            if (
                uid in done
                or entry["family"] != family
                or entry["seed"] != seed
                or entry["model"] != served_model
                or entry["domain"] != r["domain"]
                or entry["prompt_ids"] != render(tokenizer, r["messages"], r.get("tools"))
            ):
                raise ValueError("Cannot mix trajectories from different parents or draws")
            done.add(uid)
        if output.stat().st_size and not output.read_bytes().endswith(b"\n"):
            raise ValueError("Incomplete trajectory file")
    stop = stops(tokenizer)
    todo = [r for r in rows if r["uid"] not in done]
    predictions = (
        _native_qwen3(todo, tokenizer, native_model, seed, stop)
        if native_model is not None
        else _endpoint(todo, tokenizer, endpoint, served_model, seed, stop)
    )
    with output.open("a", encoding="utf8", newline="\n") as stream:
        for row, prompt, answer, finish in predictions:
            uid = row["uid"]
            if finish not in ("stop", "length"):
                raise ValueError("Invalid completion status")
            if finish == "stop" and (not answer or answer[-1] != stop[0]):
                answer.append(stop[0])
            entry = dict(
                uid=uid,
                domain=row["domain"],
                family=family,
                seed=seed,
                model=served_model,
                prompt_ids=prompt,
                y_ids=answer,
                finish=finish,
            )
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()
