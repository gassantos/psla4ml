"""Tamanho dos artefatos e volume de dados do workflow (D6)."""
import csv

import pytest

from experiment import persistence
from experiment.artifact_size import (
    artifact_paths,
    comm_data_gb,
    path_size_mb,
    total_size_mb,
)
from experiment.workflow import ExperimentRun, TaskExecutionAttempt, TaskRun, TaskStatus

MB = 1024 * 1024


def _file(path, megabytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * int(megabytes * MB))
    return path


def test_artifact_paths_accept_strings_and_uri_records_and_skip_names_and_the_dataset(tmp_path):
    model = str(tmp_path / "model.bin")
    paths = artifact_paths({
        "model": {"uri": model, "kind": "model"},
        "checkpoint": {"uri": model},  # mesmo registro sob outro nome: conta uma vez
        "predictions": str(tmp_path / "pred.json"),
        "result_config_name": "BertPLI",  # nome lógico, não caminho
        "dataset": str(tmp_path / "data.json"),  # já está em dataset_size_mb
        "empty": {"uri": None},
    })

    assert paths == [model, str(tmp_path / "pred.json")]
    assert artifact_paths(None) == []


def test_file_and_plain_directory_sizes(tmp_path):
    _file(tmp_path / "a.bin", 2)
    _file(tmp_path / "dir" / "x.bin", 1)
    _file(tmp_path / "dir" / "sub" / "y.bin", 3)

    assert path_size_mb(str(tmp_path / "a.bin")) == pytest.approx(2.0)
    assert path_size_mb(str(tmp_path / "dir")) == pytest.approx(4.0)


def test_per_epoch_checkpoints_count_only_the_latest(tmp_path):
    for epoch in (0, 1, 10):
        _file(tmp_path / "ckpt" / f"{epoch}.pkl", 5)
    _file(tmp_path / "ckpt" / "config.json", 1)

    assert path_size_mb(str(tmp_path / "ckpt")) == pytest.approx(6.0)  # 10.pkl + config.json, não 3 épocas


@pytest.mark.parametrize("kind", ["missing", "empty_dir"])
def test_unmeasurable_paths_are_none_not_zero(tmp_path, kind):
    target = tmp_path / "x"
    if kind == "empty_dir":
        target.mkdir()

    assert path_size_mb(str(target)) is None


def test_total_size_ignores_unmeasurable_paths_and_reuses_the_cache(tmp_path):
    _file(tmp_path / "a.bin", 1)
    cache = {}

    total = total_size_mb([str(tmp_path / "a.bin"), str(tmp_path / "gone.bin")], cache)

    assert total == pytest.approx(1.0) and set(cache) == {str(tmp_path / "a.bin"), str(tmp_path / "gone.bin")}
    assert total_size_mb([str(tmp_path / "gone.bin")], cache) is None


def test_comm_data_is_dataset_plus_artifacts_in_gb_and_a_lower_bound_with_one_part():
    assert comm_data_gb(512.0, [512.0, None]) == pytest.approx(1.0)
    assert comm_data_gb(None, [2048.0]) == pytest.approx(2.0)
    assert comm_data_gb("1024", []) == pytest.approx(1.0)
    assert comm_data_gb(None, [None]) is None
    assert comm_data_gb("n/a", []) is None


def test_summary_records_artifact_size_per_attempt_and_comm_data_per_workflow(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    model = _file(tmp_path / "out" / "model.bin", 3)
    metrics_file = _file(tmp_path / "out" / "metrics.json", 1)

    def attempt(attempt_id, artifacts, metrics=None):
        return TaskExecutionAttempt(attempt_id, 1, TaskStatus.SUCCEEDED, artifacts=artifacts, metrics=metrics or {})

    workflow = ExperimentRun("r", "w", "success", [
        TaskRun("ingest_dataset", "Ingest", "ingest", TaskStatus.SUCCEEDED, [attempt(
            "a1", {"dataset": str(tmp_path / "data.json")},
            {"dataset": {"dataset_size_mb": 2.0}},
        )]),
        TaskRun("train", "Train", "train", TaskStatus.SUCCEEDED, [attempt(
            "a2", {"model": {"uri": str(model)}, "checkpoint": {"uri": str(model)}},
        )]),
        TaskRun("evaluate", "Eval", "evaluate", TaskStatus.SUCCEEDED, [attempt(
            "a3", {"metrics": str(metrics_file), "result_config_name": "x"},
        )]),
        TaskRun("remote", "Remote", "publish", TaskStatus.SUCCEEDED, [attempt("a4", {"hub": "hf://org/model"})]),
    ])

    path = persistence.append_workflow_csv_rows(workflow, device_type="CPU")

    with open(path, newline="", encoding="utf-8") as file:
        rows = {row["task_id"]: row for row in csv.DictReader(file)}
    assert rows["ingest_dataset"]["artifact_size_mb"] == ""  # o dataset não é artefato aqui
    assert float(rows["train"]["artifact_size_mb"]) == pytest.approx(3.0)  # modelo e checkpoint, uma vez
    assert float(rows["evaluate"]["artifact_size_mb"]) == pytest.approx(1.0)
    assert rows["remote"]["artifact_size_mb"] == ""  # URI remota: não medida
    expected_gb = (2.0 + 3.0 + 1.0) / 1024  # dataset + modelo + métricas
    for row in rows.values():  # o volume é do workflow: igual em todas as linhas
        assert float(row["comm_data_gb"]) == pytest.approx(expected_gb)


def test_summary_leaves_comm_columns_empty_when_nothing_is_measurable(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    workflow = ExperimentRun("r", "w", "success", [TaskRun(
        "t", "T", "train", TaskStatus.SUCCEEDED, [TaskExecutionAttempt("a1", 1, TaskStatus.SUCCEEDED)],
    )])

    path = persistence.append_workflow_csv_rows(workflow, device_type="CPU")

    with open(path, newline="", encoding="utf-8") as file:
        (row,) = csv.DictReader(file)
    assert row["artifact_size_mb"] == "" and row["comm_data_gb"] == ""
