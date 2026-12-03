"""FLOPs em TPU/XLA medidos numa cópia do modelo na CPU do host (``CpuProxyProfiler``)."""
import pytest
import torch
from torch import nn

from tools import profiling
from tools.profiling import (
    GFLOPS_SOURCE_PROXY_EXTRAPOLATED,
    BatchFlopsProfiler,
    CpuProxyProfiler,
    read_inference_profile,
)
from tools.train_tool import _profiled_train_step, _proxy_train_forward

BATCH, D_IN, D_HID, D_OUT = 5, 8, 16, 4
FORWARD_FLOPS = 2 * BATCH * D_IN * D_HID + 2 * BATCH * D_HID * D_OUT
BACKWARD_FLOPS = 2 * BATCH * D_IN * D_HID + 2 * BATCH * D_HID * D_OUT + 2 * BATCH * D_OUT * D_HID


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_IN, D_HID), nn.Linear(D_HID, D_OUT))

    def forward(self, data, config, gpu_list, acc_result, mode):
        return {"loss": self.net(data["x"]).pow(2).mean(), "acc_result": acc_result}


class _Device:
    type = "xla"


def _batch():
    torch.manual_seed(0)
    return {"x": torch.randn(BATCH, D_IN), "label": "texto"}


def _forward_only(shadow, batch):
    with torch.no_grad():
        shadow(batch, None, [], None, "test")


@pytest.fixture
def xla_process(monkeypatch):
    def set_process(world_size=1, primary=True):
        monkeypatch.setattr(profiling, "_xla_process", lambda: (world_size, primary))

    return set_process


def test_proxy_counts_the_forward_flops_of_the_cpu_copy(xla_process):
    xla_process()

    flops = CpuProxyProfiler(_TinyModel(), _forward_only).measure(0, _batch())

    assert flops == pytest.approx(FORWARD_FLOPS, rel=0.05)


def test_proxy_training_step_matches_the_full_step_measured_on_cpu(xla_process):
    xla_process()
    model, batch = _TinyModel(), _batch()
    proxy = CpuProxyProfiler(model, _proxy_train_forward(None, [], torch.bfloat16, False))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad()
    reference = _profiled_train_step(
        model, dict(batch), None, [], None, optimizer, torch.amp.GradScaler("cpu", enabled=False),
        torch.device("cpu"), amp_dtype=torch.bfloat16, use_amp=False, warmup_scheduler=None, max_grad_norm=1.0,
    ).flops

    measured = CpuProxyProfiler(_TinyModel(), proxy._forward).measure(0, batch)

    assert measured == pytest.approx(FORWARD_FLOPS + BACKWARD_FLOPS, rel=0.02)
    assert measured == pytest.approx(reference, rel=0.02)


def test_proxy_leaves_the_original_model_untouched(xla_process):
    xla_process()
    model, batch = _TinyModel(), _batch()
    before = model.net[0].weight.detach().clone()

    CpuProxyProfiler(model, _proxy_train_forward(None, [], torch.bfloat16, False)).measure(0, batch)

    assert all(parameter.grad is None for parameter in model.parameters())
    assert torch.equal(before, model.net[0].weight)


def test_proxy_only_measures_the_sampled_batches_and_only_on_the_primary_process(xla_process):
    xla_process()
    proxy = CpuProxyProfiler(_TinyModel(), _forward_only, sample_batches=2)
    assert proxy.measure(2, _batch()) is None

    xla_process(world_size=8, primary=False)
    secondary = CpuProxyProfiler(_TinyModel(), _forward_only)
    assert secondary.measure(0, _batch()) is None
    assert secondary._shadow is None  # nem a cópia na RAM do host foi criada


def test_proxy_failure_disables_the_profile_without_raising(xla_process):
    xla_process()
    calls = []

    def broken(shadow, batch):
        calls.append(1)
        raise RuntimeError("forward não roda na CPU")

    proxy = CpuProxyProfiler(_TinyModel(), broken)

    assert proxy.measure(0, _batch()) is None
    assert proxy.measure(1, _batch()) is None
    assert len(calls) == 1  # não insiste depois de falhar


def test_inference_profiler_on_xla_extrapolates_and_scales_by_replicas(xla_process):
    xla_process(world_size=8)
    profiler = BatchFlopsProfiler(
        _Device(), model=_TinyModel(), shadow_forward=lambda shadow, batch: shadow(batch, None, [], None, "test"),
    )

    for step in range(5):
        with profiler.batch(step, _batch()):
            pass
    summary = profiler.summary(total_batches=10)

    assert summary["profiled_batches"] == 3
    assert summary["avg_gflops_per_batch"] * 1e9 == pytest.approx(FORWARD_FLOPS, rel=0.05)
    assert summary["world_size"] == 8
    assert summary["total_gflops"] == pytest.approx(summary["avg_gflops_per_batch"] * 10 * 8)
    assert summary["gflops_source"] == GFLOPS_SOURCE_PROXY_EXTRAPOLATED


def test_inference_profile_of_xla_is_written_and_read_back_with_its_source(xla_process, tmp_path):
    xla_process(world_size=2)
    profiler = BatchFlopsProfiler(
        _Device(), model=_TinyModel(), shadow_forward=lambda shadow, batch: shadow(batch, None, [], None, "test"),
    )
    with profiler.batch(0, _batch()):
        pass
    result_path = tmp_path / "result.json"

    profiler.write(profiling.profiling_path_for(result_path), total_batches=4)
    profile = read_inference_profile(result_path)

    assert profile["gflops_source"] == "profiled_proxy_extrapolated"
    assert profile["total_gflops"] == pytest.approx(profile["avg_gflops_per_batch"] * 4 * 2)


def test_inference_profiler_on_a_secondary_xla_process_writes_nothing(xla_process, tmp_path):
    xla_process(world_size=8, primary=False)
    profiler = BatchFlopsProfiler(
        _Device(), model=_TinyModel(), shadow_forward=lambda shadow, batch: shadow(batch, None, [], None, "test"),
    )
    with profiler.batch(0, _batch()):
        pass

    assert profiler.write(tmp_path / "p.json", total_batches=4) is None
    assert not (tmp_path / "p.json").exists()


def test_xla_without_a_model_still_reports_nothing(xla_process):
    xla_process()
    profiler = BatchFlopsProfiler(_Device())
    with profiler.batch(0, _batch()):
        pass

    assert profiler.summary(1) is None


def test_cpu_profiler_is_unchanged_by_the_proxy_support():
    profiler = BatchFlopsProfiler(torch.device("cpu"))
    for step in range(3):
        with profiler.batch(step):
            _TinyModel()(_batch(), None, [], None, "test")
    summary = profiler.summary(3)

    assert summary["gflops_source"] == "profiled_extrapolated" and summary["world_size"] == 1
