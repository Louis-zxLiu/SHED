import pytest

from shed.calibration import trajectories
from shed.calibration.data import read_rows, reference
from shed.calibration.sampling import allocate, choose


def test_sampling():
    assert allocate({"a": 3, "b": 5}, 4) == {"a": 2, "b": 2}
    pool = [
        dict(
            uid=str(i),
            stratum="single",
            domain="fc",
            key=i,
            group_id=i // 2,
            qwen36_tokens=50,
            qwen4_tokens=64,
        )
        for i in range(30)
    ]
    q = dict(fc=dict(single=9))
    a = choose(pool, 42, q)
    assert choose(reversed(pool), 42, q) == a and choose(pool, 256, q) != a
    assert len({int(i) // 2 for i in a}) == 9


def test_reference_selection():
    a, b, c = reference(
        dict(domain="squad", context="A small island", question="Where?", answers=["sea", "island"])
    )
    assert c == "island" and "small island" in a and "small island" not in b


@pytest.mark.parametrize("answers", ["Paris", None, [], [""], [" "], ["Paris", 42], {"Paris": 1}])
def test_qa_rejects_invalid_aliases(answers):
    from shed.evaluation import qa_scores

    with pytest.raises(ValueError, match="nonempty list"):
        reference(dict(context="Paris", question="Which city?", answers=answers))
    with pytest.raises(ValueError, match="nonempty list"):
        qa_scores("P", answers)


def test_reference_in_chat_messages():
    row = dict(
        domain="nq_open",
        messages=[{"content": "Reference:\nParis\n\nWhich city?"}],
        answers=["Paris"],
    )
    assert reference(row)[2] == "Paris"


def test_resume(monkeypatch, tmp_path):
    class Tiny:
        eos_token_id = 7

        def convert_tokens_to_ids(self, t):
            return 7

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return [10, 11]

        def encode(self, *args, **kwargs):
            return [1, 2]

    calls = []

    def respond(endpoint, payload):
        calls.append(payload)
        return "done", "stop"

    monkeypatch.setattr(trajectories, "completion", respond)
    p = tmp_path / "generated.jsonl"
    rows = [dict(domain="math", messages=[], uid="abc")]
    for _ in range(2):
        trajectories.generate(rows, Tiny(), "qwen4", 3407, "unused", "demo", p)
    assert len(calls) == 1 and calls[0]["seed"] == 3407 and calls[0]["max_tokens"] == 2048
    assert read_rows(p)[0]["y_ids"] == [1, 2, 7]
    with pytest.raises(ValueError):
        trajectories.generate(rows, Tiny(), "qwen4", 42, "unused", "demo", p)
