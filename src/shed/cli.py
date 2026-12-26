"""Calibration, routing probes, pruning and evaluation."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

from .calibration.data import read_rows, validate
from .core import Statistics, intervention, mask_hash, overlap, preferences, score, select
from .core.probes import INTERVENTIONS
from .core.scoring import VARIANTS
from .evaluation import SUITES, evaluate
from .models import MODELS, budget


def write(path, value):
    data = json.dumps(value, indent=2, allow_nan=False)
    if path is None:
        print(data)
    else:
        with Path(path).open("x", encoding="utf8") as f:
            f.write(data + "\n")


def plan(stats, family, ratio, alpha, beta, variant, seed=42):
    stats.check_family(family)
    spec = MODELS[family]
    keep = budget(family, ratio)
    if variant in INTERVENTIONS:
        mask = intervention(stats, keep, variant, seed=seed)
        meta = dict(method="intervention", variant=variant)
        if variant == "prune_rand":
            meta["seed"] = seed
    else:
        scores, meta = score(stats, alpha=alpha, beta=beta, variant=variant)
        mask = select(scores, keep, top_k=spec.top_k)
    return dict(family=family, **meta, pruning_ratio=ratio, mask_sha256=mask_hash(mask), mask=mask)


def read_mask(path):
    data = json.loads(path.read_bytes())
    if isinstance(data, list):
        return data
    if data["mask_sha256"] != mask_hash(data["mask"]):
        raise ValueError("Mask digest mismatch")
    return data["mask"]


def tokenizer(args):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=args.trust_remote_code
    )


def run(a):
    if a.cmd == "sample":
        from .calibration.sampling import sample

        sample(a.pool, a.seed, a.output)
    elif a.cmd in ("generate", "collect"):
        rows = validate(read_rows(a.calibration), paper=not a.custom)
        tok = tokenizer(a)
        if a.cmd == "generate":
            from .calibration.trajectories import generate

            generate(
                rows,
                tok,
                a.family,
                a.seed,
                a.endpoint,
                a.served_model,
                a.output,
                native_model=a.model if a.native else None,
            )
        else:
            from .calibration.collector import collect
            from .models.loading import load_parent

            traces = read_rows(a.trajectories)
            model = load_parent(a.model, a.family, a.device, trust_remote_code=a.trust_remote_code)
            stats = collect(model, tok, rows, traces, a.family, a.seed)
            stats.save(a.output)
            write(
                a.output.with_suffix(a.output.suffix + ".json"),
                dict(
                    family=a.family,
                    seed=a.seed,
                    domains=stats.domains,
                    calibration_sha256=hashlib.sha256(a.calibration.read_bytes()).hexdigest(),
                    trajectories_sha256=hashlib.sha256(a.trajectories.read_bytes()).hexdigest(),
                    stats_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
                ),
            )
    elif a.cmd == "probe":
        write(a.output, preferences(Statistics.load(a.stats, family=a.family)))
    elif a.cmd in ("select", "prune"):
        config = tomllib.loads(a.config.read_text(encoding="utf8")) if a.config else {}
        allowed = {"alpha", "beta", "variant", "pruning_ratio"}
        if config.keys() - allowed:
            raise ValueError("Unrecognized configuration fields")
        for key in allowed:
            if getattr(a, key) is not None:
                config[key] = getattr(a, key)
        variant = config.get("variant", "shed")
        if variant in INTERVENTIONS and ("alpha" in config or "beta" in config):
            raise ValueError("Routing interventions do not use alpha or beta")
        chosen = plan(
            Statistics.load(a.stats, family=a.family),
            a.family,
            config.get("pruning_ratio", 0.25 if variant in INTERVENTIONS else 0.5),
            config.get("alpha", 0.85),
            config.get("beta", 0.2),
            variant,
            a.seed,
        )
        if a.cmd == "select":
            write(a.output, chosen)
        else:
            from .pruning.export import export_checkpoint

            receipt = export_checkpoint(a.model, a.output, a.family, chosen["mask"])
            write(a.output / "shed_plan.json", chosen)
            write(None, receipt)
    elif a.cmd == "verify":
        from .pruning.export import verify_checkpoint

        mask = read_mask(a.checkpoint / "shed_mask.json")
        receipt = verify_checkpoint(a.model, a.checkpoint, a.family, mask)
        if receipt != json.loads((a.checkpoint / "shed_export.json").read_bytes()):
            raise ValueError("Export receipt mismatch")
        write(None, receipt)
    elif a.cmd == "jaccard":
        write(a.output, overlap(read_mask(a.left), read_mask(a.right)))
    elif a.cmd == "evaluate":
        from .evaluation import adapters

        if a.faith_protocol and (a.benchmark != "faitheval_cf" or a.format != "answers"):
            raise ValueError("Use --faith-protocol with --benchmark faitheval_cf --format answers")
        if a.benchmark == "faitheval_cf" and a.format == "answers":
            from .evaluation.faith import score_faith

            write(a.output, score_faith(read_rows(a.input), protocol=a.faith_protocol))
            return
        if a.format == "official":
            if a.benchmark == "bfcl":
                from .evaluation.bfcl import official

                write(a.output, official(a.input))
                return
            if a.benchmark == "tau3":
                rows = adapters.tau3(a.input)
            elif a.benchmark == "appworld":
                rows = adapters.appworld(json.loads(a.input.read_bytes()))
            elif a.benchmark == "memory":
                write(
                    a.output,
                    adapters.memory(
                        {
                            k: a.input / f"BFCL_v4_memory_{v}_score.json"
                            for k, v in [
                                ("key_value", "kv"),
                                ("vector", "vector"),
                                ("recursive_summary", "rec_sum"),
                            ]
                        }
                    ),
                )
                return
            else:
                raise ValueError("Use normalized JSONL for this suite")
        elif a.format == "answers":
            if a.benchmark not in ("popqa", "triviaqa", "hotpotqa"):
                raise ValueError("Expected a QA benchmark")
            rows = adapters.qa(read_rows(a.input), "f1" if a.benchmark == "hotpotqa" else "em")
        else:
            rows = read_rows(a.input)
        write(a.output, evaluate(a.benchmark, rows))
    elif a.cmd == "reproduce":
        from .evaluation.reproduce import reproduce

        write(a.output, reproduce(a.results, paired=a.paired))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shed", description="Training-free expert pruning for MoE agents"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd, help_text in [
        ("sample", "Draw a stratified calibration set from a prepared pool"),
        ("generate", "Request greedy parent trajectories"),
        ("collect", "Measure expert contributions under the frozen parent"),
        ("probe", "Measure routing preferences and per-expert gaps"),
        ("select", "Select expert indices from precomputed statistics"),
        ("prune", "Select and physically export a checkpoint"),
        ("verify", "Check a compact checkpoint against its parent"),
        ("jaccard", "Compare two expert masks by layer"),
        ("evaluate", "Score benchmark outputs locally"),
        ("reproduce", "Recompute aggregate scores from the bundled results"),
    ]:
        p = sub.add_parser(cmd, help=help_text)
        if cmd not in ("sample", "evaluate", "reproduce", "jaccard"):
            p.add_argument("--family", required=True, choices=MODELS)
        if cmd in ("collect", "generate", "prune", "verify"):
            p.add_argument("--model", type=Path, required=True)
        if cmd in ("collect", "generate"):
            p.add_argument("--calibration", required=True, type=Path)
            p.add_argument("--custom", action="store_true", help="Allow non-paper sample counts")
            p.add_argument(
                "--trust-remote-code",
                action="store_true",
                help="Allow reviewed local tokenizer and LLaDA model code",
            )
        if cmd in ("generate", "collect", "sample"):
            p.add_argument("--seed", type=int, default=42)
        if cmd == "sample":
            p.add_argument("--pool", type=Path, required=True)
        if cmd == "generate":
            p.add_argument("--native", action="store_true", help="Use local vLLM for Qwen3")
            p.add_argument("--endpoint")
            p.add_argument("--served-model")
        if cmd == "collect":
            p.add_argument("--trajectories", required=True, type=Path)
            p.add_argument("--device", default="cuda:0")
        if cmd in ("select", "prune", "probe"):
            p.add_argument("--stats", type=Path, required=True)
        if cmd in ("select", "prune"):
            p.add_argument("--seed", type=int, default=42, help="Random intervention seed")
            p.add_argument("--config", type=Path)
            p.add_argument(
                "--pruning-ratio",
                type=float,
                help="Fraction removed (default 0.25 for interventions, 0.5 for SHED)",
            )
            p.add_argument("--alpha", type=float)
            p.add_argument("--beta", type=float)
            p.add_argument("--variant", choices=VARIANTS + INTERVENTIONS)
        if cmd == "verify":
            p.add_argument("--checkpoint", type=Path, required=True)
        if cmd == "jaccard":
            p.add_argument("left", type=Path)
            p.add_argument("right", type=Path)
        if cmd == "evaluate":
            p.add_argument("--benchmark", required=True, choices=SUITES)
            p.add_argument(
                "--faith-protocol",
                choices=("first", "tail"),
                help="FaithEval-CF answer parser for the corresponding checkpoint",
            )
            p.add_argument("--input", type=Path, required=True)
            p.add_argument(
                "--format", choices=["normalized", "official", "answers"], default="normalized"
            )
        if cmd == "reproduce":
            p.add_argument("--results", type=Path, help="Use a custom results directory")
            p.add_argument("--paired", action="store_true")
        if cmd != "verify":
            p.add_argument(
                "--output",
                type=Path,
                required=cmd in ("sample", "collect", "generate", "select", "prune"),
            )
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, KeyError, FileExistsError, FileNotFoundError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
