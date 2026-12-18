"""Optional tests on small random Transformers architectures, with no weight downloads."""

import pytest
import torch
from torch import nn

from shed.calibration.collector import Collector
from shed.models import Architecture


@pytest.mark.parametrize("family", ["qwen3", "qwen36"])
def test_native_forward_and_cleanup(family):
    pytest.importorskip("transformers")
    kw = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        head_dim=8,
        shared_expert_intermediate_size=16,
        max_position_embeddings=1024,
    )
    if family == "qwen3":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**kw))
        text = model.model
    else:
        t = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
        cfg = t.Qwen3_5MoeTextConfig(
            **kw, layer_types=["full_attention"] * 3, partial_rotary_factor=1.0
        )
        model = nn.Module()
        model.model = nn.Module()
        text = model.model.language_model = t.Qwen3_5MoeTextModel(cfg)
        model.lm_head = nn.Linear(32, 64, bias=False)
    model.eval()
    inp = torch.tensor([[11, 12, 13]])
    spec = Architecture("tiny", (0, 1, 2), 4, 2)
    with torch.inference_mode():
        expected = text(input_ids=inp, use_cache=False).last_hidden_state
        with Collector(model, family, architecture=spec) as c:
            result = text(input_ids=inp, use_cache=False).last_hidden_state
            torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
            c.record([11, 12], [13], 0)
            c.record([11, 12], [13], 6, [1.0, 1.0, 1.0])
            assert (c.export().energy[0].sum(axis=1) > 0).all()
            assert len(c.logps([11], [12, 13])) == 2
        torch.testing.assert_close(text(input_ids=inp, use_cache=False).last_hidden_state, expected)
