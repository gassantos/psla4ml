"""Potência/HBM da TPU e a energia estimada (``tpu_energy_kwh_est``) no summary."""
import csv
import json

import pytest

from experiment import persistence, tpu_power
from experiment.workflow import ExperimentRun, TaskExecutionAttempt, TaskRun, TaskStatus

TABLE = {
    "version": "t1",
    "generations": {
        "v2": {"cores_per_chip": 2, "tdp_w_per_chip": 100, "hbm_gb_per_chip": 16, "status": "unverified_estimate"},
        "v5e": {"cores_per_chip": 1, "tdp_w_per_chip": 200, "hbm_gb_per_chip": 16, "status": "verified_public"},
    },
}


@pytest.fixture(autouse=True)
def no_declared_power(monkeypatch):
    monkeypatch.delenv(tpu_power.TPU_POWER_ENV, raising=False)


def test_power_and_hbm_scale_with_chips_not_cores():
    # v2-8 = 8 núcleos = 4 chips; v5e-8 = 8 chips.
    assert tpu_power.tpu_power_profile({"tpu_count": 8, "tpu_model": "v2-8"}, TABLE) == {
        "tpu_power_w": 400.0, "tpu_hbm_gb": 64.0, "tpu_power_source": "reference_table@t1:unverified_estimate",
    }
    assert tpu_power.tpu_power_profile({"tpu_count": 8, "tpu_model": "v5e-8"}, TABLE) == {
        "tpu_power_w": 1600.0, "tpu_hbm_gb": 128.0, "tpu_power_source": "reference_table@t1:verified_public",
    }


def test_no_tpu_leaves_everything_empty_even_with_a_declared_power(monkeypatch):
    monkeypatch.setenv(tpu_power.TPU_POWER_ENV, "300")

    assert tpu_power.tpu_power_profile({"tpu_count": 0, "tpu_model": None}, TABLE) == {
        "tpu_power_w": None, "tpu_hbm_gb": None, "tpu_power_source": None,
    }


def test_unidentified_tpu_is_not_invented():
    assert tpu_power.tpu_power_profile({"tpu_count": None, "tpu_model": None}, TABLE) == {
        "tpu_power_w": None, "tpu_hbm_gb": None, "tpu_power_source": "unavailable:tpu_unidentified",
    }


def test_unknown_generation_is_not_invented():
    result = tpu_power.tpu_power_profile({"tpu_count": 8, "tpu_model": "v9z-8"}, TABLE)

    assert result["tpu_power_w"] is None and result["tpu_power_source"] == "unavailable:unknown_tpu_generation"


def test_declared_power_wins_and_keeps_the_table_hbm(monkeypatch):
    monkeypatch.setenv(tpu_power.TPU_POWER_ENV, "350")

    assert tpu_power.tpu_power_profile({"tpu_count": 8, "tpu_model": "v5e-8"}, TABLE) == {
        "tpu_power_w": 350.0, "tpu_hbm_gb": 128.0, "tpu_power_source": "declared:env",
    }
    monkeypatch.setenv(tpu_power.TPU_POWER_ENV, "muito")  # inválida: ignora
    assert tpu_power.tpu_power_profile({"tpu_count": 8, "tpu_model": "v5e-8"}, TABLE)["tpu_power_source"].startswith("reference_table")


def test_shipped_table_is_well_formed():
    table = tpu_power.load_tpu_table()

    assert table["generations"]
    for spec in table["generations"].values():
        assert spec["status"] in table["statuses"] and spec["source"]
        assert spec["cores_per_chip"] >= 1 and spec["tdp_w_per_chip"] > 0 and spec["hbm_gb_per_chip"] > 0
    json.dumps(table)


def test_tpu_energy_is_power_times_time_and_flags_the_source():
    fields = persistence.derived_summary_fields(
        {"task_time_sec": 3600.0, "energy_kwh": 0.05}, "TPU", tpu_power_w=400.0,
    )

    assert fields["tpu_energy_kwh_est"] == pytest.approx(0.4)  # 400 W por 1 h
    assert fields["energy_source"] == "estimated_tdp"
    assert fields["avg_power_w"] == pytest.approx(0.05 * 1000)  # só o medido; não soma a TPU


def test_tpu_energy_is_empty_when_the_task_did_not_run_on_tpu_or_has_no_power():
    resources = {"task_time_sec": 60.0, "energy_kwh": 0.001}

    on_gpu = persistence.derived_summary_fields(resources, "GPU", tpu_power_w=400.0)
    no_power = persistence.derived_summary_fields(resources, "TPU", tpu_power_w=None)

    for fields in (on_gpu, no_power):
        assert fields["tpu_energy_kwh_est"] is None and fields["energy_source"] == "measured"


def test_summary_records_tpu_columns_for_a_tpu_run(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")
    workflow = ExperimentRun("r", "w", "success", [TaskRun(
        "t", "T", "train", TaskStatus.SUCCEEDED,
        [TaskExecutionAttempt("a1", 1, TaskStatus.SUCCEEDED, metrics={"resources": {"task_time_sec": 1800.0}})],
    )])

    path = persistence.append_workflow_csv_rows(
        workflow, device_type="TPU",
        context={
            "tpu_count": 8, "tpu_model": "v5e-8",
            "tpu_power_w": 1600.0, "tpu_hbm_gb": 128.0, "tpu_power_source": "reference_table@t1:unverified_estimate",
        },
    )

    with open(path, newline="", encoding="utf-8") as file:
        (row,) = csv.DictReader(file)
    assert row["accelerator_type"] == "TPU" and row["energy_source"] == "estimated_tdp"
    assert float(row["tpu_energy_kwh_est"]) == pytest.approx(0.8)  # 1600 W por 0,5 h
    assert float(row["tpu_power_w"]) == 1600.0 and float(row["tpu_hbm_gb"]) == 128.0
    assert row["tpu_power_source"] == "reference_table@t1:unverified_estimate"


def test_execution_context_carries_the_tpu_columns(monkeypatch):
    from experiment import helpers

    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v5litepod-8")
    helpers.cloud_identity.cache_clear()
    helpers._tpu_hardware.cache_clear()  # o hardware de TPU é lido do ambiente uma vez por processo
    try:
        context = helpers.execution_context()
    finally:
        helpers.cloud_identity.cache_clear()
        helpers._tpu_hardware.cache_clear()

    assert context["tpu_model"] == "v5e-8"
    assert context["tpu_power_w"] > 0 and context["tpu_hbm_gb"] > 0 and context["tpu_power_source"]


def test_cpu_task_on_a_tpu_host_keeps_measured_energy_and_no_tpu_estimate():
    resources = {"task_time_sec": 3600.0, "energy_kwh": 0.05}

    on_cpu = persistence.derived_summary_fields(resources, "TPU", tpu_power_w=400.0, processor="CPU")
    on_tpu = persistence.derived_summary_fields(resources, "TPU", tpu_power_w=400.0, processor="TPU")

    assert on_cpu["tpu_energy_kwh_est"] is None and on_cpu["energy_source"] == "measured"
    assert on_tpu["tpu_energy_kwh_est"] == pytest.approx(0.4) and on_tpu["energy_source"] == "estimated_tdp"


def test_summary_applies_tpu_energy_only_to_tasks_that_use_the_tpu(monkeypatch, tmp_path):
    from experiment.workflow import (
        ExperimentDefinition,
        ResourceRequirements,
        TaskDefinition,
    )

    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")

    def run(task_id):
        return TaskRun(task_id, task_id, task_id, TaskStatus.SUCCEEDED, [TaskExecutionAttempt(
            f"{task_id}-1", 1, TaskStatus.SUCCEEDED, metrics={"resources": {"task_time_sec": 3600.0, "energy_kwh": 0.01}},
        )])

    workflow = ExperimentRun("r", "w", "success", [run("ingest"), run("train"), run("eval")])
    definition = ExperimentDefinition(name="w", experiment_type="nlp", tasks=(
        TaskDefinition("ingest", "Ingest", resources=ResourceRequirements()),
        TaskDefinition("train", "Train", resources=ResourceRequirements(tpu_cores=1)),
        TaskDefinition("eval", "Eval", resources=ResourceRequirements()),
    ))

    path = persistence.append_workflow_csv_rows(
        workflow, device_type="TPU", definition=definition,
        context={"tpu_count": 1, "tpu_model": "v5e-1", "tpu_power_w": 400.0},
    )

    with open(path, newline="", encoding="utf-8") as file:
        ingest, train, evaluation = list(csv.DictReader(file))
    for row in (ingest, evaluation):
        assert row["tpu_energy_kwh_est"] == "" and row["energy_source"] == "measured"
        assert row["accelerator_type"] == "TPU"  # o host continua sendo TPU
    assert float(train["tpu_energy_kwh_est"]) == pytest.approx(0.4) and train["energy_source"] == "estimated_tdp"
