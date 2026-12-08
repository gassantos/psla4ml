"""Throughput por núcleo g^p_i (D3): processador que executou a tarefa, taxa e origem."""
import csv

import pytest

from experiment import persistence
from experiment.workflow import (
    ExperimentDefinition,
    ExperimentRun,
    ResourceRequirements,
    TaskActivity,
    TaskDefinition,
    TaskExecutionAttempt,
    TaskRun,
    TaskStatus,
)


def _definition(**resources):
    return TaskDefinition("t", "T", resources=ResourceRequirements(**resources))


@pytest.mark.parametrize(
    ("host", "resources", "expected"),
    [
        ("TPU", {"tpu_cores": 1}, "TPU"),
        ("TPU", {}, "CPU"),  # ingestão/avaliação no host TPU rodam na CPU
        ("TPU", {"gpu_count": 1}, "CPU"),  # GPU declarada, mas o host é TPU
        ("GPU", {"gpu_count": 2}, "GPU"),
        ("GPU", {"tpu_cores": 8}, "CPU"),
        ("CPU", {"gpu_count": 1}, "CPU"),
    ],
)
def test_executing_processor_follows_declared_resources_and_host(host, resources, expected):
    assert persistence.executing_processor(_definition(**resources), host) == expected


def test_executing_processor_without_definition_falls_back_to_the_host():
    assert persistence.executing_processor(None, "TPU") == "TPU"


def test_cpu_throughput_is_the_sustained_benchmark_in_fp64():
    fields = persistence.throughput_summary_fields({"cpu_gflops_per_core": 14.0}, "CPU", 24, "bf16")

    assert fields == {
        "throughput_processor": "CPU", "throughput_gflops_per_core": 14.0,
        "throughput_source": "measured_benchmark", "throughput_precision": "fp64",
    }


def test_cpu_throughput_stays_empty_without_a_benchmark():
    fields = persistence.throughput_summary_fields({"cpu_gflops_per_core": None}, "CPU", 24, None)

    assert fields["throughput_gflops_per_core"] is None and fields["throughput_source"] is None


def test_accelerator_throughput_is_work_over_time_per_unit_with_the_run_precision():
    resources = {"total_gflops": 4000.0, "task_time_sec": 100.0, "gflops_source": "profiled_full_step"}

    fields = persistence.throughput_summary_fields(resources, "GPU", 2, "bf16")

    assert fields["throughput_gflops_per_core"] == pytest.approx(20.0)  # 4000 / 100 s / 2 GPUs
    assert fields["throughput_source"] == "measured_from_run"
    assert fields["throughput_precision"] == "bf16" and fields["throughput_processor"] == "GPU"


@pytest.mark.parametrize("source", ["profiled_proxy_full_step", "profiled_proxy_extrapolated"])
def test_tpu_proxy_profiles_count_as_measured(source):
    resources = {"total_gflops": 500.0, "task_time_sec": 50.0, "gflops_source": source}

    assert persistence.throughput_summary_fields(resources, "TPU", 1, "bf16")["throughput_gflops_per_core"] == 10.0


@pytest.mark.parametrize("source", ["estimated", "cpu_time_equivalent", "profiled_sampled", None])
def test_accelerator_throughput_is_not_derived_from_non_measured_work(source):
    resources = {"total_gflops": 500.0, "task_time_sec": 50.0, "gflops_source": source}

    fields = persistence.throughput_summary_fields(resources, "TPU", 1, "bf16")

    assert fields["throughput_gflops_per_core"] is None
    assert fields["throughput_source"] is None and fields["throughput_precision"] is None


@pytest.mark.parametrize("units", [None, 0])
def test_accelerator_throughput_needs_a_known_unit_count(units):
    resources = {"total_gflops": 500.0, "task_time_sec": 50.0, "gflops_source": "profiled_full_step"}

    assert persistence.throughput_summary_fields(resources, "TPU", units, "bf16")["throughput_gflops_per_core"] is None


def test_summary_uses_the_processor_that_ran_each_task(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")
    train_resources = {
        "task_time_sec": 100.0, "total_gflops": 500.0, "gflops_source": "profiled_proxy_full_step",
        "cpu_gflops_per_core": 14.0,
    }
    ingest_resources = {"task_time_sec": 1.0, "total_gflops": 1.0, "gflops_source": "cpu_time_equivalent",
                        "cpu_gflops_per_core": 14.0}

    def run(task_id, task_type, resources):
        return TaskRun(task_id, task_id, task_type, TaskStatus.SUCCEEDED, [
            TaskExecutionAttempt(f"{task_id}-1", 1, TaskStatus.SUCCEEDED, metrics={"resources": resources}),
        ])

    workflow = ExperimentRun("r", "w", "success", [run("ingest", "ingest", ingest_resources),
                                                  run("train", "train", train_resources)])
    definition = ExperimentDefinition(name="w", experiment_type="nlp", tasks=(
        TaskDefinition("ingest", "Ingest", resources=ResourceRequirements()),
        TaskDefinition("train", "Train", resources=ResourceRequirements(tpu_cores=1)),
    ))

    path = persistence.append_workflow_csv_rows(
        workflow, device_type="TPU", definition=definition,
        context={"tpu_count": 1, "tpu_model": "v5e-1", "grid_params": {"precision": "bf16"}},
    )

    with open(path, newline="", encoding="utf-8") as file:
        ingest, train = list(csv.DictReader(file))
    assert (ingest["throughput_processor"], ingest["throughput_source"]) == ("CPU", "measured_benchmark")
    assert float(ingest["throughput_gflops_per_core"]) == 14.0 and ingest["throughput_precision"] == "fp64"
    assert (train["throughput_processor"], train["throughput_source"]) == ("TPU", "measured_from_run")
    assert float(train["throughput_gflops_per_core"]) == pytest.approx(5.0)  # 500 / 100 s / 1 núcleo
    assert train["throughput_precision"] == "bf16"


@pytest.mark.parametrize(
    ("host", "activity", "gpu_model", "expected"),
    [
        ("GPU", TaskActivity.ADAPTATION, "NVIDIA GeForce RTX 2050", "GPU"),  # treino sem gpu_count declarado
        ("GPU", TaskActivity.PRETRAINING, "NVIDIA T4", "GPU"),
        ("GPU", TaskActivity.ADAPTATION, None, "CPU"),  # sem gpu_model não há GPU identificada
        ("GPU", TaskActivity.ADAPTATION, "  ", "CPU"),
        ("GPU", TaskActivity.INGESTION, "NVIDIA T4", "CPU"),
        ("GPU", TaskActivity.EVALUATION_MONITORING, "NVIDIA T4", "CPU"),
        ("CPU", TaskActivity.ADAPTATION, "NVIDIA T4", "CPU"),  # host sem acelerador
        ("TPU", TaskActivity.ADAPTATION, "NVIDIA T4", "CPU"),
    ],
)
def test_training_activity_on_a_gpu_host_runs_on_the_gpu_without_declared_gpu_count(
    host, activity, gpu_model, expected,
):
    definition = TaskDefinition("t", "T", activity=activity, resources=ResourceRequirements(gpu_count=0))

    assert persistence.executing_processor(definition, host, gpu_model) == expected


def _gpu_host_summary(monkeypatch, tmp_path, grid_params):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "GPU")
    train = {"task_time_sec": 20.0, "total_gflops": 2000.0, "gflops_source": "profiled_full_step",
             "cpu_gflops_per_core": 8.0}
    ingest = {"task_time_sec": 1.0, "total_gflops": 1.0, "gflops_source": "cpu_time_equivalent",
              "cpu_gflops_per_core": 8.0}

    def run(task_id, resources):
        return TaskRun(task_id, task_id, "train", TaskStatus.SUCCEEDED, [
            TaskExecutionAttempt(f"{task_id}-1", 1, TaskStatus.SUCCEEDED, metrics={"resources": resources}),
        ])

    workflow = ExperimentRun("r", "w", "success", [run("ingest", ingest), run("adapt", train)])
    definition = ExperimentDefinition(name="w", experiment_type="nlp", tasks=(
        TaskDefinition("ingest", "Ingest", activity=TaskActivity.INGESTION, resources=ResourceRequirements()),
        # O grid não declarou o ambiente: gpu_count fica 0 mesmo com a GPU em uso.
        TaskDefinition("adapt", "Adapt", activity=TaskActivity.ADAPTATION, resources=ResourceRequirements()),
    ))
    path = persistence.append_workflow_csv_rows(
        workflow, device_type="GPU", definition=definition,
        context={"gpu_count": 1, "gpu_model": "NVIDIA GeForce RTX 2050", "grid_params": grid_params},
    )
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_summary_records_the_training_on_the_gpu_with_its_measured_throughput(monkeypatch, tmp_path):
    ingest, adapt = _gpu_host_summary(monkeypatch, tmp_path, {"precision": "fp16"})

    assert (ingest["throughput_processor"], ingest["throughput_source"]) == ("CPU", "measured_benchmark")
    assert (adapt["throughput_processor"], adapt["throughput_source"]) == ("GPU", "measured_from_run")
    assert float(adapt["throughput_gflops_per_core"]) == pytest.approx(100.0)  # 2000 / 20 s / 1 GPU
    assert adapt["throughput_precision"] == "fp16"


def test_grid_environment_is_inferred_from_the_host_accelerator_when_not_declared(monkeypatch, tmp_path):
    rows = _gpu_host_summary(monkeypatch, tmp_path, {"precision": "fp16"})

    assert {row["grid_environment"] for row in rows} == {"GPU"}


def test_declared_grid_environment_is_kept(monkeypatch, tmp_path):
    rows = _gpu_host_summary(monkeypatch, tmp_path, {"precision": "fp16", "environment": "colab-t4"})

    assert {row["grid_environment"] for row in rows} == {"colab-t4"}
