"""FLOPs de inferência (poolout e test) por amostragem de batches."""
import json
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from experiment.bertpli_workflow import (
    BertPliWorkflowConfig,
    build_bertpli_task_functions,
)
from tools.poolout_tool import pool_out
from tools.profiling import (
    BatchFlopsProfiler,
    profiling_path_for,
    read_inference_profile,
)
from tools.test_tool import test as run_test

BATCH, D_IN, D_OUT = 5, 8, 4
FORWARD_FLOPS = 2 * BATCH * D_IN * D_OUT  # um matmul batch×in×out


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(D_IN, D_OUT)

    def forward(self, data, config, gpu_list, acc_result, mode):
        self.linear(data["x"])
        return {"output": [["id", [0.1]]]}


def _batches(count):
    return [{"x": torch.randn(BATCH, D_IN)} for _ in range(count)]


def _config():
    config = MagicMock()
    config.getint.side_effect = lambda section, key: {("output", "output_time"): 1, ("output", "save_step"): 0}[
        (section, key)
    ]
    return config


def test_profiler_extrapolates_sampled_batches_to_all_batches():
    profiler = BatchFlopsProfiler(torch.device("cpu"), sample_batches=3)
    model = _Model()

    for step, data in enumerate(_batches(10)):
        with profiler.batch(step):
            model(data, None, [], None, "test")
    summary = profiler.summary(total_batches=10)

    assert summary["profiled_batches"] == 3
    assert summary["avg_gflops_per_batch"] * 1e9 == pytest.approx(FORWARD_FLOPS, rel=0.05)
    assert summary["total_gflops"] == pytest.approx(summary["avg_gflops_per_batch"] * 10)
    assert summary["gflops_source"] == "profiled_extrapolated"


def test_profiler_reports_nothing_on_xla_or_without_batches():
    xla = BatchFlopsProfiler(SimpleDevice("xla"))
    with xla.batch(0):
        pass

    assert xla.summary(1) is None
    assert BatchFlopsProfiler(torch.device("cpu")).summary(0) is None


class SimpleDevice:
    def __init__(self, type):
        self.type = type


def _run(tool, tmp_path, profile_path):
    parameters = {"model": _Model(), "test_dataset": _batches(4)}
    name = "test" if tool is run_test else "poolout"
    with patch(f"tools.{name}_tool.get_device", return_value=torch.device("cpu")), \
         patch(f"tools.{name}_tool.prepare_data_loader", side_effect=lambda loader, _: loader), \
         patch(f"tools.{name}_tool.output_value"):
        if tool is run_test:
            return run_test(parameters, _config(), [], profile_path=profile_path)
        return pool_out(parameters, _config(), [], str(tmp_path / "poolout.jsonl"), profile_path=profile_path)


@pytest.mark.parametrize("tool", [run_test, pool_out])
def test_inference_tools_write_the_profile_next_to_the_result(tool, tmp_path):
    result_path = tmp_path / "result.json"

    _run(tool, tmp_path, profiling_path_for(result_path))

    data = json.loads((tmp_path / "result.json.profiling.json").read_text(encoding="utf-8"))
    assert data["actual_batches"] == 4 and data["profiled_batches"] == 3
    assert data["total_gflops"] * 1e9 == pytest.approx(FORWARD_FLOPS * 4, rel=0.05)
    assert read_inference_profile(result_path)["gflops_source"] == "profiled_extrapolated"


@pytest.mark.parametrize("tool", [run_test, pool_out])
def test_inference_tools_skip_profiling_without_a_profile_path(tool, tmp_path):
    _run(tool, tmp_path, None)

    assert not list(tmp_path.glob("*.profiling.json"))


def test_read_inference_profile_is_empty_when_the_file_is_missing_or_broken(tmp_path):
    assert read_inference_profile(tmp_path / "nada.json") == {}

    profiling_path_for(tmp_path / "ruim.json").write_text("{nao e json", encoding="utf-8")
    assert read_inference_profile(tmp_path / "ruim.json") == {}


def test_bertpli_poolout_and_test_tasks_report_inference_gflops(tmp_path):
    poolout_result, test_result = tmp_path / "poolout.json", tmp_path / "test.json"
    profile = {"avg_gflops_per_batch": 2.0, "total_gflops": 20.0, "gflops_source": "profiled_extrapolated"}
    for result in (poolout_result, test_result):
        profiling_path_for(result).write_text(json.dumps(profile), encoding="utf-8")
    config = BertPliWorkflowConfig(poolout_result=str(poolout_result), test_result=str(test_result))
    functions = build_bertpli_task_functions(config, command_runner=lambda _command: None)

    for task_id in ("poolout", "test_attention_rnn"):
        resources = functions[task_id]()["metrics"]["resources"]
        assert resources == {
            "total_gflops": 20.0, "avg_gflops_per_batch": 2.0, "gflops_source": "profiled_extrapolated",
        }


def test_bertpli_inference_task_without_profile_has_no_gflops(tmp_path):
    config = BertPliWorkflowConfig(poolout_result=str(tmp_path / "p.json"), test_result=str(tmp_path / "t.json"))
    functions = build_bertpli_task_functions(config, command_runner=lambda _command: None)

    assert functions["poolout"]()["metrics"]["resources"] == {}
