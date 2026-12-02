"""FLOPs do passo de treino completo (forward + backward) medidos pelo profiler."""
import pytest
import torch
from torch import nn

from tools.train_tool import _profiled_train_step, _train_step

BATCH, D_IN, D_HID, D_OUT = 5, 8, 16, 4
# Forward: duas camadas lineares. Backward: grad dos pesos das duas e grad da entrada da segunda
# (a entrada da primeira não pede gradiente). Cada matmul m×k×n custa 2·m·k·n FLOPs.
FORWARD_FLOPS = 2 * BATCH * D_IN * D_HID + 2 * BATCH * D_HID * D_OUT
BACKWARD_FLOPS = (
    2 * BATCH * D_IN * D_HID  # grad W1
    + 2 * BATCH * D_HID * D_OUT  # grad W2
    + 2 * BATCH * D_OUT * D_HID  # grad da entrada da camada 2
)


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_IN, D_HID), nn.Linear(D_HID, D_OUT))

    def forward(self, data, config, gpu_list, acc_result, mode):
        loss = self.net(data["x"]).pow(2).mean()
        return {"loss": loss, "acc_result": acc_result}


def _step_args():
    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad()
    data = {"x": torch.randn(BATCH, D_IN)}
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    options = {
        "amp_dtype": torch.float16, "use_amp": False, "warmup_scheduler": None, "max_grad_norm": 1.0,
    }
    return model, data, optimizer, scaler, options


def test_profiled_step_counts_forward_and_backward_flops():
    model, data, optimizer, scaler, options = _step_args()

    outcome = _profiled_train_step(
        model, data, None, [], None, optimizer, scaler, torch.device("cpu"), **options,
    )

    assert outcome.flops is not None
    assert outcome.flops > FORWARD_FLOPS * 2  # o forward sozinho seria o valor antigo
    # O profiler soma ainda algumas operações auxiliares (< 2%); os matmuls dominam.
    assert outcome.flops == pytest.approx(FORWARD_FLOPS + BACKWARD_FLOPS, rel=0.02)


def test_profiled_step_still_updates_the_weights():
    model, data, optimizer, scaler, options = _step_args()
    before = model.net[0].weight.detach().clone()

    _profiled_train_step(model, data, None, [], None, optimizer, scaler, torch.device("cpu"), **options)

    assert not torch.equal(before, model.net[0].weight)


def test_plain_step_trains_without_measuring_flops():
    model, data, optimizer, scaler, options = _step_args()
    before = model.net[0].weight.detach().clone()

    outcome = _train_step(model, data, None, [], None, optimizer, scaler, torch.device("cpu"), **options)

    assert outcome.flops is None
    assert not torch.equal(before, model.net[0].weight)
    assert outcome.loss.requires_grad
