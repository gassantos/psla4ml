"""Nome canônico com a data primeiro, manifesto por snapshot e migração dos nomes antigos (D9)."""
import csv
import json
from datetime import datetime

import pytest

from experiment import manifest, persistence
from experiment.workflow import ExperimentRun, TaskExecutionAttempt, TaskRun, TaskStatus


def _csv(path, rows):
    columns = sorted({key for row in rows for key in row}) or ["x"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _summary_row(run, attempt, **extra):
    return {"experiment_run_id": run, "attempt_id": attempt, "period_seconds": "60", "schema_version": "2.0", **extra}


def _emission_row(run, attempt):
    return {"experiment_id": run, "run_id": attempt}


# --- nomes --------------------------------------------------------------------------------------

def test_new_files_are_named_with_the_date_first(monkeypatch, tmp_path):
    monkeypatch.setattr(persistence, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_HOST_DEVICE_TYPE_CACHE", "TPU")
    today = datetime.now().astimezone().strftime("%Y%m%d")
    workflow = ExperimentRun("r", "w", "success", [TaskRun(
        "t", "T", "train", TaskStatus.SUCCEEDED, [TaskExecutionAttempt("a1", 1, TaskStatus.SUCCEEDED)],
    )])

    summary = persistence.append_workflow_csv_rows(workflow, device_type="TPU")
    emissions = persistence.append_emissions_row({"experiment_id": "r", "run_id": "a1"}, output_dir=tmp_path, device_type="TPU")

    assert summary.name == f"experiment_summary_{today}_TPU.csv"
    assert emissions.name == f"emissions_{today}_TPU.csv"
    assert persistence.snapshot_id("GPU", "20261203") == "20261203_GPU"


def test_alphabetical_order_of_canonical_names_is_chronological():
    names = ["experiment_summary_20261203_GPU.csv", "experiment_summary_20261125_TPU.csv",
             "experiment_summary_20261029_GPU.csv"]

    assert sorted(names) == [names[2], names[1], names[0]]  # um GPU de dezembro não perde para um TPU de novembro


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        ("experiment_summary_TPU-20261203.csv", "experiment_summary_20261203_TPU.csv"),
        ("emissions_GPU-20261029.csv", "emissions_20261029_GPU.csv"),
        ("resource_catalog_TPU-20261203.csv", "resource_catalog_20261203_TPU.csv"),
        ("experiment_summary_GPU-20261202_schema-07f17b62.csv", "experiment_summary_20261202_GPU_schema-07f17b62.csv"),
        ("experiment_summary_20261203_TPU.csv", None),  # já canônico
        ("gcp_resource_catalog_GPU-20261121.csv", None),  # outra família de arquivos
        ("qualquer.csv", None),
    ],
)
def test_canonical_name_of_legacy_files(legacy, expected):
    assert manifest.canonical_name(legacy) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("experiment_summary_20261203_TPU.csv", "20261203_TPU"),
        ("emissions_20261203_TPU_schema-0a1b2c3d.csv", "20261203_TPU"),
        ("resource_catalog_20261203_GPU.csv", "20261203_GPU"),
        ("experiment_summary_TPU-20261203.csv", None),
        ("manifest_20261203_TPU.json", None),
    ],
)
def test_dataset_id_of_canonical_names(name, expected):
    assert manifest.dataset_id_of(name) == expected


def test_migration_lists_by_default_and_renames_only_with_apply_and_never_overwrites(tmp_path):
    (tmp_path / "experiment_summary_TPU-20261203.csv").write_text("a\n", encoding="utf-8")
    (tmp_path / "emissions_TPU-20261203.csv").write_text("b\n", encoding="utf-8")
    (tmp_path / "emissions_20261203_TPU.csv").write_text("novo\n", encoding="utf-8")  # destino já existe

    plan = manifest.migrate_legacy_names(tmp_path)
    assert [(old.name, new.name) for old, new in plan] == [
        ("experiment_summary_TPU-20261203.csv", "experiment_summary_20261203_TPU.csv"),
    ]
    assert (tmp_path / "experiment_summary_TPU-20261203.csv").exists()  # nada mudou

    manifest.migrate_legacy_names(tmp_path, apply=True)
    assert (tmp_path / "experiment_summary_20261203_TPU.csv").read_text(encoding="utf-8") == "a\n"
    assert (tmp_path / "emissions_TPU-20261203.csv").exists()  # não sobrescreveu
    assert (tmp_path / "emissions_20261203_TPU.csv").read_text(encoding="utf-8") == "novo\n"


# --- pareamento ---------------------------------------------------------------------------------

def test_pairing_requires_emissions_for_every_attempt_and_no_orphans():
    summary = [_summary_row("r1", "a1"), _summary_row("r1", "a2"), _summary_row("r2", "a3")]

    ok = manifest.pairing(summary, [_emission_row("r1", "a1"), _emission_row("r1", "a2"), _emission_row("r2", "a3")])
    missing = manifest.pairing(summary, [_emission_row("r1", "a1")])
    orphan = manifest.pairing(summary, [_emission_row(r, a) for r, a in (("r1", "a1"), ("r1", "a2"), ("r2", "a3"), ("r9", "a9"))])

    assert ok["paired"] and ok["runs_in_summary"] == 2 and ok["attempts_in_summary"] == 3
    assert not missing["paired"] and missing["attempts_without_emissions"] == 2
    assert not orphan["paired"] and orphan["emission_runs_outside_summary"] == 1


def test_pairing_of_an_empty_summary_is_not_paired():
    assert manifest.pairing([], [])["paired"] is False


# --- manifesto ----------------------------------------------------------------------------------

def _snapshot(tmp_path, dataset_id="20261203_TPU", with_emissions=True):
    _csv(tmp_path / f"experiment_summary_{dataset_id}.csv", [_summary_row("r1", "a1"), _summary_row("r1", "a2")])
    if with_emissions:
        _csv(tmp_path / f"emissions_{dataset_id}.csv", [_emission_row("r1", "a1"), _emission_row("r1", "a2")])
    _csv(tmp_path / f"resource_catalog_{dataset_id}.csv", [{"resource_id": "colab-tpu-v5e-1"}])


def test_manifest_declares_the_files_period_schema_and_pairing(monkeypatch, tmp_path):
    monkeypatch.delenv(manifest.TARIFFS_VERSION_ENV, raising=False)
    _snapshot(tmp_path)

    path = manifest.write_manifest(tmp_path, "20261203_TPU")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "manifest_20261203_TPU.json" and data["dataset_id"] == "20261203_TPU"
    assert data["files"] == {
        "summary": ["experiment_summary_20261203_TPU.csv"], "emissions": ["emissions_20261203_TPU.csv"],
        "catalog": ["resource_catalog_20261203_TPU.csv"],
    }
    assert data["period_seconds"] == 60 and data["schema_version"] == "2.0"
    assert data["tariffs_version"] is None  # nunca inventada
    assert data["pairing"]["paired"] is True
    assert set(data["reference_tables"]) == {"pricing", "tpu"} and all(data["reference_tables"].values())
    assert data["created_at"] and data["updated_at"]


def test_manifest_reports_unpaired_snapshots(tmp_path):
    _snapshot(tmp_path, with_emissions=False)

    data = json.loads(manifest.write_manifest(tmp_path, "20261203_TPU").read_text(encoding="utf-8"))

    assert data["files"]["emissions"] == [] and data["pairing"]["paired"] is False
    assert data["pairing"]["attempts_without_emissions"] == 2


def test_tariffs_version_is_declared_by_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(manifest.TARIFFS_VERSION_ENV, "gcp-egress-2026-12")
    _snapshot(tmp_path)

    data = json.loads(manifest.write_manifest(tmp_path, "20261203_TPU").read_text(encoding="utf-8"))

    assert data["tariffs_version"] == "gcp-egress-2026-12"


def test_rewriting_keeps_created_at_and_is_atomic(tmp_path):
    _snapshot(tmp_path)
    first = json.loads(manifest.write_manifest(tmp_path, "20261203_TPU").read_text(encoding="utf-8"))
    _csv(tmp_path / "experiment_summary_20261203_TPU.csv", [_summary_row("r1", "a1")])

    path = manifest.write_manifest(tmp_path, "20261203_TPU")
    second = json.loads(path.read_text(encoding="utf-8"))

    assert second["created_at"] == first["created_at"]
    assert second["pairing"]["attempts_in_summary"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_schema_variants_of_the_same_day_belong_to_one_snapshot(tmp_path):
    _snapshot(tmp_path)
    _csv(tmp_path / "experiment_summary_20261203_TPU_schema-0a1b2c3d.csv", [_summary_row("r2", "a3")])

    data = json.loads(manifest.write_manifest(tmp_path, "20261203_TPU").read_text(encoding="utf-8"))

    assert data["files"]["summary"] == [
        "experiment_summary_20261203_TPU.csv", "experiment_summary_20261203_TPU_schema-0a1b2c3d.csv",
    ]
    assert data["pairing"]["runs_in_summary"] == 2


def test_different_snapshots_do_not_mix_and_an_unknown_one_has_no_manifest(tmp_path):
    _snapshot(tmp_path, "20261203_TPU")
    _snapshot(tmp_path, "20261203_GPU")

    assert manifest.dataset_ids(tmp_path) == ["20261203_GPU", "20261203_TPU"]
    assert manifest.dataset_ids(tmp_path, "20261125") == []
    assert manifest.write_manifest(tmp_path, "20261125_TPU") is None
    data = json.loads(manifest.write_manifest(tmp_path, "20261203_GPU").read_text(encoding="utf-8"))
    assert data["files"]["summary"] == ["experiment_summary_20261203_GPU.csv"]


def test_write_manifests_filters_by_day(tmp_path):
    _snapshot(tmp_path, "20261203_TPU")
    _snapshot(tmp_path, "20261125_GPU")

    assert [p.name for p in manifest.write_manifests(tmp_path, "20261203")] == ["manifest_20261203_TPU.json"]
    assert {p.name for p in manifest.write_manifests(tmp_path)} == {
        "manifest_20261125_GPU.json", "manifest_20261203_TPU.json",
    }


def test_command_line(tmp_path, capsys):
    _snapshot(tmp_path)
    (tmp_path / "emissions_TPU-20200101.csv").write_text("x\n", encoding="utf-8")

    assert manifest.main([str(tmp_path), "--day", "20261203"]) == 0
    assert "manifest_20261203_TPU.json" in capsys.readouterr().out
    assert manifest.main([str(tmp_path), "--day", "19990101"]) == 1
    assert manifest.main([str(tmp_path), "--migrate"]) == 0
    assert "renomearia: emissions_TPU-20200101.csv -> emissions_20200101_TPU.csv" in capsys.readouterr().out
    assert (tmp_path / "emissions_TPU-20200101.csv").exists()
    manifest.main([str(tmp_path), "--migrate", "--apply"])
    assert (tmp_path / "emissions_20200101_TPU.csv").exists()


def test_repeated_header_row_is_ignored_and_pairing_stays_valid(tmp_path):
    from experiment.manifest import read_data_rows

    path = tmp_path / "experiment_summary_20261205_GPU.csv"
    path.write_text(
        "experiment_run_id,attempt_id,period_seconds\n"
        "run-1,a-1,60\n"
        "experiment_run_id,attempt_id,period_seconds\n"
        "run-2,a-2,60\n",
        encoding="utf-8",
    )

    rows = read_data_rows(path)

    assert [row["experiment_run_id"] for row in rows] == ["run-1", "run-2"]
    assert {row["period_seconds"] for row in rows} == {"60"}
