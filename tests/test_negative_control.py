"""Negative-control machinery: proof that verify.py CAN fail.

A parity harness that never fails is indistinguishable from a broken one.
These tests cover the pure pieces — the weight perturbation and the published
"Harness validity check" note; the end-to-end control (clean PASS, perturbed
FAIL against real weights) is exercised by `python verify.py --negative-control`.
"""

import torch

import verify
from config import ModelConfig
from models.qwen25 import Qwen25

TINY = ModelConfig(
    name="tiny",
    hf_repo="",
    vocab_size=97,
    hidden_size=16,
    intermediate_size=32,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=4,
    max_seq_len=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    eos_token_id=0,
    attention_bias=True,
)

CONTROL = {
    "model": "Qwen2.5-0.5B",
    "perturbation": "layers.12.mlp.down_proj.weight *= 1.01",
    "max_abs": 3.7,
    "mean_abs": 0.02,
    "agree": 212,
    "agree_total": 250,
    "date": "2026-07-11",
    "torch": "2.5.1",
    "transformers": "4.46.2",
}


def _row(status="PASS") -> verify.Row:
    return verify.Row(
        name="Qwen2.5-0.5B",
        official_repo="Qwen/Qwen2.5-0.5B",
        source_repo="Qwen/Qwen2.5-0.5B",
        official=True,
        status=status,
        max_abs=0.0,
        mean_abs=0.0,
        agree=250,
        agree_total=250,
    )


def test_perturbation_changes_logits():
    torch.manual_seed(0)
    model = Qwen25(TINY).eval()
    torch.manual_seed(1)
    ids = torch.randint(0, TINY.vocab_size, (1, 7))

    with torch.inference_mode():
        before = model(ids).clone()
    desc = verify.perturb_mid_layer(model)
    with torch.inference_mode():
        after = model(ids)

    assert f"layers.{TINY.num_layers // 2}.mlp.down_proj.weight" in desc
    assert not torch.equal(before, after)


def test_perturbation_is_out_of_place():
    """low-mem mode assigns read-only mmap tensors as parameters — the control
    must replace the parameter, never write through the original storage."""
    torch.manual_seed(0)
    model = Qwen25(TINY).eval()
    target = model.layers[TINY.num_layers // 2].mlp.down_proj.weight
    snapshot = target.clone()

    verify.perturb_mid_layer(model)

    assert torch.equal(target, snapshot)  # the original tensor was not touched
    assert model.layers[TINY.num_layers // 2].mlp.down_proj.weight is not target


def test_published_table_includes_validity_note():
    text = verify.published_table([_row()], "4.46.2", control=CONTROL)
    assert "Harness validity check" in text
    assert "layers.12.mlp.down_proj.weight *= 1.01" in text
    assert "3.70e+00" in text          # perturbed max abs diff, {:.2e} house format
    assert "212/250" in text           # perturbed greedy agreement
    assert "2026-07-11" in text


def test_published_table_without_control_has_no_note():
    text = verify.published_table([_row()], "4.46.2", control=None)
    assert "Harness validity check" not in text
