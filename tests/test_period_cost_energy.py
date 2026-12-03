"""Período t, c_i e e_i por período (D4)."""
import csv

import pytest

from experiment import persistence
from experiment.workflow import (
    ExperimentDefinition,
    ExperimentRun,
    ResourceRequirements,
    TaskDefinition,
    TaskExecutionAttempt,
    TaskRun,
    TaskStatus,
)


@pytest.fixture(autouse=True)
def default_period(monkeypatch):
    monkeypatch.delenv(persistence.PERIOD_SECONDS_ENV, raising=False)


def test_period_defaults_to_60_seconds():
    assert persistence.period_seconds() == 60


def test_period_can_be_declared_by_environment(monkeypatch):
    monkeypatch.setenv(persistence.PERIOD_SECONDS_ENV, "300")

    assert persistence.period_seconds() == 300
    assert persistence.derived_summary_fields({}, "CPU")["period_seconds"] == 300


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_invalid_period_falls_back_to_the_default(monkeypatch, value, caplog):
    monkeypatch.setenv(persistence.PERIOD_SECONDS_ENV, value)

    with caplog.at_level("WARNING", logger=persistence.logger.name):
        assert persistence.period_seconds() == 60
    assert persistence.PERIOD_SECONDS_ENV in caplog.text


def test_cost_per_period_is_price_times_period_and_independent_of_task_time():
    fields = persistence.period_summary_fields({"task_time_sec": 7.0}, None, 3.6, None, "CPU", 60)

    assert fields["cost_per_period_usd"] == pytest.approx(0.06)  # 3,6 USD/h × 60 s / 3600
    assert fields["cost_effective_usd"] == pytest.approx(3.6 * 7 / 3600)


def test_energy_per_period_uses_the_measured_average_power():
    fields = persistence.period_summary_fields({"task_time_sec": 10.0}, 72.0, None, 400.0, "CPU", 60)

    assert fields["energy_per_period_kwh"] == pytest.approx(72.0 * 60 / 3.6e6)  # TPU não conta fora de TPU


def test_energy_per_period_adds_the_tpu_tdp_only_for_tpu_tasks():
    resources = {"task_time_sec": 10.0}

    on_tpu = persistence.period_summary_fields(resources, 72.0, None, 200.0, "TPU", 60)
    cpu_only = persistence.period_summary_fields(resources, 72.0, None, 200.0, "CPU", 60)
    tpu_without_measurement = persistence.period_summary_fields(resources, None, None, 200.0, "TPU", 3600)

    assert on_tpu["energy_per_period_kwh"] == pytest.approx((72.0 + 200.0) * 60 / 3.6e6)
    assert cpu_only["energy_per_period_kwh"] == pytest.approx(72.0 * 60 / 3.6e6)
    assert tpu_without_measurement["energy_per_period_kwh"] == pytest.approx(0.2)  # 200 W por 1 h


def test_period_fields_stay_empty_without_price_time_or_power():
    fields = persistence.period_summary_fields({}, None, None, None, "CPU", 60)

    assert fields == {"cost_per_period_usd": None, "cost_effective_usd": None, "energy_per_period_kwh": None}


def test_summary_records_period_cost_and_energy(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")
    monkeypatch.setenv(persistence.PERIOD_SECONDS_ENV, "120")

    def run(task_id, resources):
        return TaskRun(task_id, task_id, "train", TaskStatus.SUCCEEDED, [
            TaskExecutionAttempt(f"{task_id}-1", 1, TaskStatus.SUCCEEDED, metrics={"resources": resources}),
        ])

    resources = {"task_time_sec": 36.0, "energy_kwh": 0.001}  # 100 W médios
    workflow = ExperimentRun("r", "w", "success", [run("ingest", resources), run("train", resources)])
    definition = ExperimentDefinition(name="w", experiment_type="nlp", tasks=(
        TaskDefinition("ingest", "Ingest", resources=ResourceRequirements()),
        TaskDefinition("train", "Train", resources=ResourceRequirements(tpu_cores=1)),
    ))

    path = persistence.append_workflow_csv_rows(
        workflow, device_type="TPU", definition=definition,
        context={"price_usd_per_hour": 0.36, "tpu_power_w": 200.0},
    )

    with open(path, newline="", encoding="utf-8") as file:
        ingest, train = list(csv.DictReader(file))
    for row in (ingest, train):
        assert float(row["period_seconds"]) == 120
        assert float(row["cost_per_period_usd"]) == pytest.approx(0.36 * 120 / 3600)
        assert float(row["cost_effective_usd"]) == pytest.approx(0.36 * 36 / 3600)
    assert float(ingest["energy_per_period_kwh"]) == pytest.approx(100.0 * 120 / 3.6e6)
    assert float(train["energy_per_period_kwh"]) == pytest.approx(300.0 * 120 / 3.6e6)  # medido + TDP da TPU
