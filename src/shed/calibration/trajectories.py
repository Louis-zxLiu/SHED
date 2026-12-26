"""Generate parent trajectories through vLLM or SGLang."""

import json
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..models import MODELS
from .data import CAPS, read_rows, render, stops


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirect refused for calibration requests")


def _post(endpoint, route, payload, *, timeout):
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
    req = Request(endpoint.rstrip("/") + route, data=json.dumps(payload).encode(), headers=headers)
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        return json.load(response)


def completion(endpoint, payload):
    choice = _post(endpoint, "/completions", payload, timeout=240)["choices"][0]
    text = choice["text"]
    if choice["finish_reason"] not in ("stop", "length") or "<think>" in text or "</think>" in text:
        raise ValueError("Unexpected termination or thinking mode")
    return text, choice["finish_reason"]


def _native_qwen3(rows, tokenizer, model, seed, stop):
    """Preserve native Qwen3 output token IDs, including length-capped completions."""
    try:
        from vllm import LLM, SamplingParams
    except ModuleNotFoundError as err:
        if err.name != "vllm":
            raise
        raise ImportError(
            "Qwen3 --native generation requires vLLM in the generation environment"
        ) from err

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


def _prompt(tokenizer, row, family):
    prompt = render(tokenizer, row["messages"], row.get("tools"), family=family)
    if family == "llada22" and (
        not prompt or len(prompt) + CAPS[row["domain"]] > MODELS[family].max_length
    ):
        raise ValueError("LLaDA prompt and generation budget exceed the context limit")
    return prompt


def _llada22(rows, tokenizer, endpoint, stop):
    """Keep SGLang's native token IDs, including a returned EOS or role boundary."""
    for row in rows:
        prompt = _prompt(tokenizer, row, "llada22")
        cap = CAPS[row["domain"]]
        response = _post(
            endpoint,
            "/generate",
            dict(input_ids=prompt, sampling_params=dict(temperature=0.0, max_new_tokens=cap)),
            timeout=1200,
        )
        finish = response["meta_info"]["finish_reason"]
        if isinstance(finish, dict):
            finish = finish["type"]
        answer = response.get("output_ids")
        if answer is None:
            answer = list(tokenizer.encode(response.get("text", ""), add_special_tokens=False))
        if not isinstance(answer, list):
            raise ValueError("Expected a single sequence of LLaDA output IDs")
        if not answer or (finish == "stop" and len(answer) < cap and answer[-1] not in stop):
            answer.append(stop[0])
        yield row, prompt, answer[:cap], finish


def _check_answer(answer, finish, family, stop, cap):
    if (
        finish not in ("stop", "length")
        or not isinstance(answer, list)
        or not answer
        or any(type(i) is not int or i < 0 for i in answer)
    ):
        raise ValueError("Invalid calibration completion")
    if family == "llada22" and (
        len(answer) > cap or (finish == "stop" and len(answer) < cap and answer[-1] not in stop)
    ):
        raise ValueError("Inconsistent LLaDA completion length or stop token")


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
    elif family == "llada22" and urlparse(endpoint).path.rstrip("/").endswith(("/v1", "/generate")):
        raise ValueError("Use the SGLang root URL without /v1 or /generate")
    stop = stops(tokenizer, family=family)
    done = set()
    if output.exists():
        for entry in read_rows(output):
            uid = entry["uid"]
            r = targets.get(uid)
            if (
                r is None
                or uid in done
                or entry["family"] != family
                or entry["seed"] != seed
                or entry["model"] != served_model
                or entry["domain"] != r["domain"]
                or entry["prompt_ids"] != _prompt(tokenizer, r, family)
            ):
                raise ValueError("Cannot mix trajectories from different parents or draws")
            _check_answer(entry.get("y_ids"), entry.get("finish"), family, stop, CAPS[r["domain"]])
            done.add(uid)
        if output.stat().st_size and not output.read_bytes().endswith(b"\n"):
            raise ValueError("Incomplete trajectory file")
    todo = [r for r in rows if r["uid"] not in done]
    if native_model is not None:
        predictions = _native_qwen3(todo, tokenizer, native_model, seed, stop)
    elif family == "llada22":
        predictions = _llada22(todo, tokenizer, endpoint, stop)
    else:
        predictions = _endpoint(todo, tokenizer, endpoint, served_model, seed, stop)
    with output.open("a", encoding="utf8", newline="\n") as stream:
        for row, prompt, answer, finish in predictions:
            uid = row["uid"]
            if family != "llada22" and finish == "stop" and (not answer or answer[-1] != stop[0]):
                answer.append(stop[0])
            _check_answer(answer, finish, family, stop, CAPS[row["domain"]])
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
