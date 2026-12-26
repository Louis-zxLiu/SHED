"""Frozen-parent collection for SHED and its five single-component ablations."""

import torch
from torch.nn import functional as F

from ..core import Statistics
from ..core.displacement import displacement_squared
from ..core.grounding import context_pmi
from ..models import MODELS, NEMOTRON_FAMILIES, llada
from ..models.routing import RoutedBlock
from .data import reference, render, stops


def check_alignment(rows, trajectories, tokenizer, family, seed):
    table = {x["uid"]: x for x in trajectories}
    if len(table) != len(trajectories) or set(table) != {x["uid"] for x in rows}:
        raise ValueError("Require exactly one trajectory per calibration UID")
    if len({t["model"] for t in trajectories}) != 1:
        raise ValueError("Mixed parent models")
    for row in rows:
        item = table[row["uid"]]
        if item["domain"] != row["domain"] or item["seed"] != seed or item["family"] != family:
            raise ValueError("Trajectory provenance mismatch")
        if item["prompt_ids"] != render(
            tokenizer, row["messages"], row.get("tools"), family=family
        ):
            raise ValueError("Parent prompt does not match this tokenizer and calibration")
        if item["finish"] not in ("length", "stop") or not item["y_ids"]:
            raise ValueError("Incomplete trajectory")
    return table


class Collector:
    def __init__(self, model, family, *, architecture=None):
        self.family = family
        self.spec = architecture or MODELS[family]
        self.text = model.model.language_model if family in ("qwen36", "qwen4") else model.model
        self.head = model.lm_head
        self.blocks = self.text.layers
        self.attr = "mixer" if family in NEMOTRON_FAMILIES else "mlp"
        self.device = next(
            getattr(self.blocks[self.spec.layers[0]], self.attr).gate.parameters()
        ).device
        self.moments = torch.zeros(
            (4, 12, len(self.spec.layers), self.spec.experts),
            device=self.device,
            dtype=torch.float64,
        )
        self.mass = torch.zeros(12, device=self.device, dtype=torch.float64)
        self.routes = torch.zeros(
            (2, len(self.spec.layers), self.spec.experts), device=self.device, dtype=torch.int64
        )
        self.wrappers = {}
        self.handles = []
        self.injections = {}
        self.jobs = []
        self.offset = family in ("qwen36", "qwen4")

    def next_norm(self, index):
        last = index + 1 == len(self.blocks)
        if self.family == "qwen4":
            return (
                self.text.hyper_connection_mixer
                if last
                else self.blocks[index + 1].attn_hyper_connection
            ).hc_norm
        if self.family in NEMOTRON_FAMILIES:
            return self.text.norm_f if last else self.blocks[index + 1].norm
        return self.text.norm if last else self.blocks[index + 1].input_layernorm

    def __enter__(self):
        try:
            for layer, index in enumerate(self.spec.layers):
                block = self.blocks[index]
                original = getattr(block, self.attr)
                if self.family == "llada22":
                    if len(
                        original.experts
                    ) != self.spec.experts or original.gate.expert_bias.shape != (
                        self.spec.experts,
                    ):
                        raise ValueError("Unexpected LLaDA routed expert bank or bias")
                    wrapped = llada.DiffusionBlock(original)
                else:
                    wrapped = RoutedBlock(original, self.family)
                    if layer in (0, len(self.spec.layers) - 1):
                        wrapped.check()
                    else:
                        first = self.wrappers[self.spec.layers[0]]
                        wrapped.grouped, wrapped.return_logits = first.grouped, first.return_logits
                self.wrappers[index] = wrapped
                setattr(block, self.attr, wrapped)
                if self.family == "qwen4":

                    def capture_injection(module, inputs, outputs, i=index):
                        if self.jobs:
                            self.injections[i] = outputs[2].reshape(-1, self.text.config.hc_count)

                    self.handles.append(
                        block.mlp_hyper_connection.register_forward_hook(capture_injection)
                    )
                self.handles.append(block.register_forward_hook(self.hook(layer, index)))
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self.handles:
            handle.remove()
        for index, wrapper in self.wrappers.items():
            setattr(self.blocks[index], self.attr, wrapper.original)
        self.wrappers.clear()
        self.handles.clear()
        self.injections.clear()

    def __exit__(self, *args):
        self.close()

    def hook(self, layer, index):
        def accumulate(module, inputs, output):
            if not self.jobs:
                return
            cap = self.wrappers[index]
            ids, parts = cap.pending
            cap.pending = None
            n = self.length
            if len(ids) != self.forward_length or ids.shape[1] != self.spec.top_k:
                raise ValueError("Unexpected expert routing dimensions")
            # Routing includes the padded final block. Only real positions have mass.
            ids, parts = ids[:n], parts[:n]
            segment = self.jobs[0][0]
            if segment in (0, 2, 4, 8):
                counts = self.routes[0 if segment == 8 else 1, layer]
                slots = ids.flatten()
                counts.scatter_add_(0, slots, torch.ones_like(slots))
            residual = (output[0] if isinstance(output, tuple) else output).reshape(
                self.forward_length, -1
            )[:n]
            injection = self.injections.pop(index) if self.family == "qwen4" else None
            norm = self.next_norm(index)
            chunk = 256 if injection is not None else 512
            for start in range(0, n, chunk):
                end = min(n, start + chunk)
                span = slice(start, end)
                d2, c = displacement_squared(
                    residual[span],
                    parts[span],
                    norm,
                    offset=self.offset,
                    injection=injection[span] if injection is not None else None,
                )
                c2 = c.square().sum(-1)
                metrics = (d2.sqrt(), d2, c2.sqrt(), c2)
                split = max(start, min(self.prompt_length, end))
                for base, wt in self.jobs:
                    for seg, a, b in [(base, start, split), (base + 1, split, end)]:
                        if b <= a:
                            continue
                        indices = ids[a:b].flatten()
                        for j, val in enumerate(metrics):
                            values = val[a - start : b - start]
                            if wt is not None:
                                values = values * wt[a:b, None]
                            self.moments[j, seg, layer].scatter_add_(
                                0, indices, values.double().flatten()
                            )

        return accumulate

    @torch.inference_mode()
    def record(self, prompt, answer, segment, weights=None):
        if self.family == "llada22" and len(prompt) + len(answer) > self.spec.max_length:
            raise ValueError("LLaDA trajectory exceeds model context")
        seq = (prompt + answer)[: self.spec.max_length]
        if self.family == "llada22":
            inputs = llada.block_inputs(seq, self.device)
        else:
            inputs = dict(input_ids=torch.tensor([seq], device=self.device), use_cache=False)
        self.forward_length = inputs["input_ids"].size(1)
        self.length = len(seq)
        self.prompt_length = min(len(prompt), len(seq))
        self.jobs = [(segment, None)]
        if weights is not None:
            if segment != 6 or len(weights) != len(prompt) + len(answer):
                raise ValueError("Invalid reference weights")
            self.jobs = [(6, torch.as_tensor(weights[: len(seq)], device=self.device)), (10, None)]
        for base, wt in self.jobs:
            self.mass[base] += (
                self.prompt_length if wt is None else wt[: self.prompt_length].double().sum()
            )
            self.mass[base + 1] += (
                len(seq) - self.prompt_length
                if wt is None
                else wt[self.prompt_length :].double().sum()
            )
        for block in self.wrappers.values():
            block.capture = True
        try:
            self.text(**inputs)
        finally:
            self.jobs = []
            for block in self.wrappers.values():
                block.capture = False
                block.pending = None

    @torch.inference_mode()
    def logps(self, prompt, answer):
        if self.family == "llada22":
            return llada.masked_logps(self.text, self.head, prompt, answer, self.device)
        ids = torch.tensor([prompt + answer], device=self.device)
        states = self.text(input_ids=ids, use_cache=False).last_hidden_state[
            0, len(prompt) - 1 : -1
        ]
        target = ids[0, len(prompt) :]
        result = []
        for start in range(0, len(answer), 256):
            sl = slice(start, start + 256)
            logits = F.linear(states[sl].to(self.head.weight.dtype), self.head.weight).float()
            result.extend(logits.log_softmax(-1).gather(1, target[sl, None]).flatten().tolist())
        return result

    def export(self):
        d1, d2, c1, c2 = self.moments.cpu().numpy()
        return Statistics(
            d1, d2, self.mass.cpu().numpy(), c1, c2, self.routes.cpu().numpy(), family=self.family
        )


@torch.inference_mode()
def collect(model, tokenizer, rows, trajectories, family, seed, *, architecture=None):
    table = check_alignment(rows, trajectories, tokenizer, family, seed)
    eos = stops(tokenizer, family=family)[0]
    torch.manual_seed(seed)
    with Collector(model.eval(), family, architecture=architecture) as collector:
        for row in rows:
            tr = table[row["uid"]]
            segment = {"fc": 0, "code": 2, "math": 4, "nq_open": 8, "squad": 8}[row["domain"]]
            collector.record(tr["prompt_ids"], tr["y_ids"], segment)
        for row in rows:
            if row["domain"] not in ("nq_open", "squad"):
                continue
            opened, closed, reference_answer = reference(row, family=family)
            answer = list(tokenizer.encode(reference_answer, add_special_tokens=False)) + [eos]
            a, b = (
                render(tokenizer, [{"role": "user", "content": text}], family=family)
                for text in (opened, closed)
            )
            weighting = llada.reference_weights if family == "llada22" else context_pmi
            weights = weighting(collector.logps(a, answer), collector.logps(b, answer), len(a))
            collector.record(a, answer, 6, weights)
        return collector.export()
