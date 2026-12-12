"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from contextlib import nullcontext
from pathlib import Path
import sys

import torch

# Prefer the packaged model's source when running the submission checks.
source = Path(__file__).resolve().parents[1] / "code"
if source.is_dir():
    sys.path.insert(0, str(source))

from model import Attention, Config, GPT
from train import train_step


def test_attention_averages_only_visible_values():
    attn = Attention(Config(vocab_size=8, width=2, heads=1))
    with torch.no_grad():
        attn.qkv.weight.zero_()
        attn.qkv.weight[4:].copy_(torch.eye(2))  # V = input; Q and K are zero.
        attn.out.weight.copy_(torch.eye(2))
        x = torch.tensor([[[2., 0.], [4., 0.], [12., 0.]]])
        output = attn(x, torch.ones(3, 1), torch.zeros(3, 1))
    torch.testing.assert_close(output, torch.tensor([[[2., 0.], [3., 0.], [6., 0.]]]))


def test_loss_ignores_masked_target_and_preserves_alignment():
    model = GPT(Config(vocab_size=8, width=16, heads=2, layers=1, context=3))
    ids = torch.tensor([[2, 4, 6]])
    targets = torch.tensor([[4, -100, 7]])
    with torch.no_grad():
        logits, loss = model(ids, targets)
    log_probs = logits.float().log_softmax(dim=-1)
    expected = -(log_probs[0, 0, 4] + log_probs[0, 2, 7]) / 2
    torch.testing.assert_close(loss, expected)


def test_train_step_clips_update_but_reports_original_norm():
    class ScalarModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, x, y):
            return None, self.weight * x

    model = ScalarModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    model.weight.grad = torch.tensor(100.)  # Must be cleared before backward.
    loss, norm = train_step(model, optimizer, torch.tensor(5.), None, nullcontext())
    assert (loss, norm) == (10., 5.)
    torch.testing.assert_close(model.weight.grad, torch.tensor(1.))
    torch.testing.assert_close(model.weight.detach(), torch.tensor(1.5))
