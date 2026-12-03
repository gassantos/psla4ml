"""Catálogo de recursos em CSV (D1) gerado a partir do experiment_summary."""
import csv
from datetime import datetime

import pytest

from cli import runners
from experiment import helpers, persistence
from experiment import resource_catalog as catalog
from experiment.workflow import (
    ExperimentDefinition,
    ExperimentRun,
    ResourceRequirements,
    TaskDefinition,
    TaskExecutionAttempt,
    TaskRun,
    TaskStatus,
)

COLAB_TPU = {
    "environment_type": "COLAB", "provider": "gcp", "instance_type": "", "region": "", "zone": "",
    "cpu_count": "24", "gpu_count": "0", "gpu_model": "", "tpu_count": "1", "tpu_model": "v5e-1",
    "cpu_model": "AMD EPYC 7B13", "ram_total_gb": "47.05", "disk_total_gb": "225.33", "disk_free_gb": "216.0",
    "tpu_hbm_gb": "16", "tpu_power_w": "200", "price_usd_per_hour": "0.29", "pricing_model": "compute_units",
    "price_source": "reference_table@t1:third_party_measurement", "cpu_gflops_per_core": "14.0",
}
LOCAL_GPU = {
    "environment_type": "LOCAL", "provider": "local", "instance_type": "", "region": "", "zone": "",
    "cpu_count": "16", "gpu_count": "1", "gpu_model": "NVIDIA GeForce RTX 2050", "tpu_count": "0", "tpu_model": "",
    "cpu_model": "i7", "ram_total_gb": "31.7", "disk_total_gb": "252", "disk_free_gb": "216", "vram_total_gb": "4.0",
    "price_usd_per_hour": "0.99", "pricing_model": "sku_equivalent", "price_source": "gcp_billing_api@x",
    "cpu_gflops_per_core": "12.5",
}


def _rows(base, count=1, **overrides):
    return [{**base, "experiment_run_id": f"run-{i}", **overrides} for i in range(count)]


@pytest.mark.parametrize(
    ("base", "overrides", "expected"),
    [
        (COLAB_TPU, {}, "colab-tpu-v5e-1"),
        (LOCAL_GPU, {}, "local-gpu-nvidia-geforce-rtx-2050-x1"),
        (COLAB_TPU, {"tpu_count": "0", "tpu_model": ""}, "colab-cpu-24c"),
        ({**COLAB_TPU, "environment_type": "GCP_STD", "instance_type": "n2-standard-4"},
         {"tpu_count": "0", "tpu_model": "", "cpu_count": "4"}, "gcp-std-n2-standard-4-cpu-4c"),
    ],
)
def test_resource_id_is_a_readable_stable_slug(base, overrides, expected):
    (row,) = catalog.build_catalog_rows(_rows(base, **overrides))

    assert row["resource_id"] == expected


def test_identical_machines_collapse_into_one_resource_with_the_run_count():
    rows = catalog.build_catalog_rows(_rows(COLAB_TPU, count=3))

    assert len(rows) == 1 and rows[0]["observed_runs"] == 3


def test_different_hardware_makes_different_resources_and_colliding_ids_get_a_suffix():
    rows = catalog.build_catalog_rows(_rows(LOCAL_GPU) + _rows(LOCAL_GPU, cpu_count="8"))

    assert [r["resource_id"] for r in rows] == [
        "local-gpu-nvidia-geforce-rtx-2050-x1", "local-gpu-nvidia-geforce-rtx-2050-x1-2",
    ]


def test_power_is_total_measured_energy_over_total_time():
    rows = _rows(LOCAL_GPU, count=2)
    rows[0].update(energy_kwh="0.001", task_time_sec="60")  # 60 W
    rows[1].update(energy_kwh="0.003", task_time_sec="60")  # 180 W
    rows += [{**LOCAL_GPU, "energy_kwh": "", "task_time_sec": "99"}]  # sem energia: não entra no tempo

    (row,) = catalog.build_catalog_rows(rows)

    assert float(row["power_avg_w"]) == pytest.approx(0.004 * 3.6e6 / 120)  # 120 W
    assert row["power_source"] == "measured_from_runs"


def test_power_stays_empty_without_measurements():
    (row,) = catalog.build_catalog_rows(_rows(LOCAL_GPU))

    assert row["power_avg_w"] is None and row["power_source"] is None


def test_throughput_is_the_mean_of_measuring_attempts_with_the_most_common_source_and_precision():
    rows = _rows(COLAB_TPU, count=3)
    rows[0].update(throughput_processor="TPU", throughput_gflops_per_core="10", throughput_source="measured_from_run",
                   throughput_precision="bf16")
    rows[1].update(throughput_processor="TPU", throughput_gflops_per_core="20", throughput_source="measured_from_run",
                   throughput_precision="bf16")
    rows[2].update(throughput_processor="CPU", throughput_gflops_per_core="14", throughput_source="measured_benchmark",
                   throughput_precision="fp64")

    (row,) = catalog.build_catalog_rows(rows)

    assert float(row["g_tpu_gflops_per_core"]) == 15.0
    assert (row["g_tpu_source"], row["g_tpu_precision"]) == ("measured_from_run", "bf16")
    assert float(row["g_cpu_gflops_per_core"]) == 14.0 and row["g_cpu_source"] == "measured_benchmark"


def test_cpu_throughput_falls_back_to_the_benchmark_column_of_older_summaries():
    (row,) = catalog.build_catalog_rows(_rows(LOCAL_GPU))  # sem colunas throughput_*

    assert float(row["g_cpu_gflops_per_core"]) == 12.5
    assert (row["g_cpu_source"], row["g_cpu_precision"]) == ("measured_benchmark", "fp64")
    assert row["g_gpu_gflops_per_core"] is None  # nunca derivado de outra fonte


def test_disk_free_is_the_latest_and_the_rest_the_first_observation():
    rows = _rows(LOCAL_GPU, count=2)
    rows[0].update(disk_free_gb="300", ram_total_gb="31.7")
    rows[1].update(disk_free_gb="250", ram_total_gb="31.0")

    (row,) = catalog.build_catalog_rows(rows)

    assert row["disk_free_gb"] == "250" and row["ram_total_gb"] == "31.7"


def test_missing_fields_flag_cloud_identity_and_the_acceptance_rule():
    (row,) = catalog.build_catalog_rows(_rows(COLAB_TPU))

    missing = row["missing_fields"].split(";")
    assert {"instance_type", "region", "zone", "power_avg_w"} <= set(missing)
    assert "g_tpu_gflops_per_core" in missing  # n_tpu > 0 exige g_tpu > 0
    assert "g_cpu_gflops_per_core" not in missing and "price_usd_per_hour" not in missing


def test_local_resource_does_not_need_zone_and_a_complete_gpu_resource_is_clean():
    rows = _rows(LOCAL_GPU, energy_kwh="0.001", task_time_sec="60", ram_total_gb="31.7",
                 throughput_processor="GPU", throughput_gflops_per_core="30", throughput_source="measured_from_run",
                 throughput_precision="fp16")

    (row,) = catalog.build_catalog_rows(rows)

    assert row["missing_fields"] == ""


def test_gpu_and_tpu_need_their_accelerator_memory():
    (tpu,) = catalog.build_catalog_rows(_rows({**COLAB_TPU, "tpu_hbm_gb": ""}))
    (gpu,) = catalog.build_catalog_rows(_rows({**LOCAL_GPU, "vram_total_gb": ""}))

    assert "tpu_hbm_gb" in tpu["missing_fields"].split(";")
    assert "vram_total_gb" in gpu["missing_fields"].split(";")


def test_catalog_path_mirrors_the_summary_name(tmp_path):
    assert catalog.catalog_path_for(tmp_path / "experiment_summary_TPU-20261203.csv").name == "resource_catalog_TPU-20261203.csv"
    assert catalog.catalog_path_for(
        tmp_path / "experiment_summary_GPU-20261202_schema-07f17b62.csv").name == "resource_catalog_GPU-20261202_schema-07f17b62.csv"
    with pytest.raises(ValueError):
        catalog.catalog_path_for(tmp_path / "outro.csv")


def _write_summary(path, rows):
    columns = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_write_resource_catalog_creates_the_csv_with_the_fixed_columns(tmp_path):
    summary = tmp_path / "experiment_summary_TPU-20261203.csv"
    _write_summary(summary, _rows(COLAB_TPU, count=2))

    target = catalog.write_resource_catalog(summary)

    assert target == tmp_path / "resource_catalog_TPU-20261203.csv"
    assert not list(tmp_path.glob("*.tmp"))
    with open(target, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        (row,) = list(reader)
    assert tuple(reader.fieldnames) == catalog.CATALOG_COLUMNS
    assert row["resource_id"] == "colab-tpu-v5e-1" and row["observed_runs"] == "2"


def test_write_resource_catalog_rewrites_in_place_when_the_summary_grows(tmp_path):
    summary = tmp_path / "experiment_summary_TPU-20261203.csv"
    _write_summary(summary, _rows(COLAB_TPU))
    catalog.write_resource_catalog(summary)
    _write_summary(summary, _rows(COLAB_TPU, count=3))

    target = catalog.write_resource_catalog(summary)

    with open(target, newline="", encoding="utf-8") as file:
        assert [row["observed_runs"] for row in csv.DictReader(file)] == ["3"]


def test_write_resource_catalog_returns_none_for_missing_or_empty_summaries(tmp_path):
    empty = tmp_path / "experiment_summary_GPU-20261203.csv"
    empty.write_text("task_id,cpu_count\n", encoding="utf-8")

    assert catalog.write_resource_catalog(tmp_path / "experiment_summary_nao-existe.csv") is None
    assert catalog.write_resource_catalog(empty) is None
    assert not list(tmp_path.glob("resource_catalog_*"))


def test_command_line_generates_catalogs_and_reports_failure(tmp_path, capsys):
    summary = tmp_path / "experiment_summary_TPU-20261203.csv"
    _write_summary(summary, _rows(COLAB_TPU))

    assert catalog.main([str(summary)]) == 0
    assert "resource_catalog_TPU-20261203.csv" in capsys.readouterr().out
    assert catalog.main([str(tmp_path / "experiment_summary_x.csv")]) == 1


def test_catalog_from_a_summary_written_by_the_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")
    resources = {"task_time_sec": 100.0, "energy_kwh": 0.002, "total_gflops": 500.0,
                 "gflops_source": "profiled_proxy_full_step", "cpu_gflops_per_core": 14.0}
    workflow = ExperimentRun("r", "w", "success", [TaskRun(
        "train", "Train", "train", TaskStatus.SUCCEEDED, [
            TaskExecutionAttempt("a1", 1, TaskStatus.SUCCEEDED, metrics={"resources": resources})],
    )])
    definition = ExperimentDefinition(name="w", experiment_type="nlp", tasks=(
        TaskDefinition("train", "Train", resources=ResourceRequirements(tpu_cores=1)),
    ))
    summary = persistence.append_workflow_csv_rows(
        workflow, device_type="TPU", definition=definition,
        context={**{k: v for k, v in COLAB_TPU.items() if k in persistence.CONTEXT_COLUMNS},
                 "tpu_count": 1, "gpu_count": 0, "cpu_count": 24, "grid_params": {"precision": "bf16"}},
    )

    target = catalog.write_resource_catalog(summary)

    with open(target, newline="", encoding="utf-8") as file:
        (row,) = list(csv.DictReader(file))
    assert row["resource_id"] == "colab-tpu-v5e-1"
    assert float(row["g_tpu_gflops_per_core"]) == pytest.approx(5.0)  # 500 / 100 s / 1 núcleo
    assert (row["g_tpu_source"], row["g_tpu_precision"]) == ("measured_from_run", "bf16")
    assert float(row["power_avg_w"]) == pytest.approx(72.0)


def test_runner_writes_todays_catalogs_and_manifests_and_never_raises(monkeypatch, tmp_path):
    today = datetime.now().astimezone().strftime("%Y%m%d")
    _write_summary(tmp_path / f"experiment_summary_{today}_TPU.csv", _rows(COLAB_TPU))
    _write_summary(tmp_path / "experiment_summary_20200101_TPU.csv", _rows(COLAB_TPU))  # outro dia: não toca
    monkeypatch.setattr(helpers, "METRICS_DIR", tmp_path)

    runners._write_snapshot_artifacts()

    assert (tmp_path / f"resource_catalog_{today}_TPU.csv").exists()
    assert (tmp_path / f"manifest_{today}_TPU.json").exists()
    assert not (tmp_path / "resource_catalog_20200101_TPU.csv").exists()
    assert not (tmp_path / "manifest_20200101_TPU.json").exists()

    monkeypatch.setattr(catalog, "write_resource_catalog", lambda *_: 1 / 0)
    runners._write_snapshot_artifacts()  # a falha vira aviso
