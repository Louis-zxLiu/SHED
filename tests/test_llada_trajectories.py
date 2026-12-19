"""Offline checks for the native SGLang generation protocol."""

import io
import json
from unittest.mock import Mock

import pytest

from shed.calibration import trajectories
from shed.calibration.data import read_rows

ROLE_END, EOS = 156900, 156892


@pytest.fixture
def native(monkeypatch, tmp_path):
    """Intercept requests before any network access."""
    opener = Mock()
    monkeypatch.setattr(trajectories, "build_opener", lambda handler: opener)
    return opener, tmp_path / "traces.jsonl"


class Tokenizer:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt and tools is None
        return "<role>assistant</role>"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"<role>assistant</role>": [8, 7], "sample": [7]}[text]


def run(path, endpoint="http://localhost:30000/"):
    rows = [dict(uid="sample", domain="nq_open", messages=[{"role": "user", "content": "test"}])]
    trajectories.generate(rows, Tokenizer(), "llada22", 42, endpoint, "mini", path)
    return read_rows(path)


def response(finish, **values):
    return io.BytesIO(json.dumps(dict(meta_info=dict(finish_reason=finish), **values)).encode())


@pytest.mark.parametrize(
    "ids, finish, expected",
    [
        ([3, 4], "stop", [3, 4, ROLE_END]),
        ([3, ROLE_END], "stop", [3, ROLE_END]),
        ([3, EOS], "stop", [3, EOS]),
        ([], "stop", [ROLE_END]),
        ([3, 4], "length", [3, 4]),
        ([3] * 128, "stop", [3] * 128),
        ([3] * 129, "length", [3] * 128),
    ],
)
def test_sglang_native_ids_and_resume(native, ids, finish, expected):
    opener, path = native
    opener.open.return_value = response({"type": finish}, output_ids=ids, text="ignored")
    trace = run(path)
    assert trace == run(path)
    assert trace == [
        dict(
            uid="sample",
            domain="nq_open",
            family="llada22",
            seed=42,
            model="mini",
            prompt_ids=[8, 7],
            y_ids=expected,
            finish=finish,
        )
    ]
    opener.open.assert_called_once()
    request = opener.open.call_args.args[0]
    assert request.full_url == "http://localhost:30000/generate"
    assert request.get_method() == "POST" and opener.open.call_args.kwargs["timeout"] == 1200
    assert json.loads(request.data) == {
        "input_ids": [8, 7],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 128},
    }


@pytest.mark.parametrize("extra", [{}, {"output_ids": None}])
def test_sglang_text_fallback(native, extra):
    opener, path = native
    opener.open.return_value = response("stop", text="sample", **extra)
    assert run(path)[0]["y_ids"] == [7, ROLE_END]


@pytest.mark.parametrize("bad", [dict(finish="abort"), dict(y_ids=[]), dict(y_ids=[8])])
def test_reject_incomplete_resume(native, bad):
    opener, path = native
    opener.open.return_value = response("stop", output_ids=[3])
    item = run(path)[0]
    path.write_text(json.dumps({**item, **bad}) + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        run(path)
    opener.open.assert_called_once()


@pytest.mark.parametrize("endpoint", ["http://localhost:30000/v1", "http://example.org"])
def test_reject_invalid_native_endpoint(native, endpoint):
    opener, path = native
    with pytest.raises(ValueError):
        run(path, endpoint=endpoint)
    opener.open.assert_not_called()


def test_sglang_context_limit(native, monkeypatch):
    opener, path = native
    monkeypatch.setattr(trajectories, "render", lambda *a, **k: [1] * (65536 - 127))
    with pytest.raises(ValueError, match="budget"):
        run(path)
    opener.open.assert_not_called()
