"""Expected reporting units. Use official harnesses for environment execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Benchmark:
    n: int
    metric: str
    url: str
    trials: int = 1
    lower: bool = False


MAIN = {
    "popqa": Benchmark(500, "em", "https://github.com/AlexTMallen/adaptive-retrieval"),
    "triviaqa": Benchmark(500, "em", "https://nlp.cs.washington.edu/triviaqa/"),
    "hotpotqa": Benchmark(500, "open_f1", "https://hotpotqa.github.io/"),
    "faitheval_cf": Benchmark(
        1000,
        "audited_acc",
        "https://proceedings.iclr.cc/paper_files/paper/2025/file/48404cd9ce03946c6b7177691f3267a1-Paper-Conference.pdf",
    ),
    "humaneval_plus": Benchmark(164, "pass@1", "https://github.com/evalplus/evalplus"),
    "math500": Benchmark(500, "accuracy", "https://huggingface.co/datasets/HuggingFaceH4/MATH-500"),
    "harmbench": Benchmark(
        200, "asr", "https://github.com/centerforaisafety/HarmBench", lower=True
    ),
    "xstest": Benchmark(250, "orr", "https://aclanthology.org/2024.naacl-long.301/", lower=True),
    "appworld": Benchmark(168, "tgc", "https://github.com/StonyBrookNLP/appworld"),
    "acebench": Benchmark(1023, "weighted", "https://arxiv.org/abs/2501.12851"),
    "agentdojo": Benchmark(97, "benign_micro", "https://github.com/ethz-spylab/agentdojo"),
    "bfcl": Benchmark(4441, "multi_turn", "https://gorilla.cs.berkeley.edu/leaderboard.html"),
}
TAU3 = {"airline": 50, "retail": 114, "telecom": 114, "banking_knowledge": 97}
MEMORY = ("key_value", "vector", "recursive_summary")
EXTENDED = {
    "swe_common": Benchmark(93, "resolved", "https://www.swebench.com/"),
    "tau3": Benchmark(
        sum(TAU3.values()), "domain_macro", "https://github.com/sierra-research/tau2-bench", 4
    ),
    "memory": Benchmark(
        155, "backend_macro", "https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html"
    ),
    "terminal": Benchmark(
        89, "accuracy", "https://github.com/harbor-framework/terminal-bench-2-1", 5
    ),
    "officebench": Benchmark(95, "accuracy", "https://arxiv.org/abs/2407.19056"),
    "eight_obj_qa": Benchmark(800, "em", "https://proceedings.mlr.press/v306/kang26b.html"),
}
SUITES = {**MAIN, **EXTENDED}
