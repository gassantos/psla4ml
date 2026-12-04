"""Requisitos do usuário por cenário (D7)."""
import csv
import json
import math

import pytest

from experiment import manifest
from experiment import user_requirements as ur


def _row(run, task, *, status="success", final="True", time="10", cost="0.5", energy="0.002", gflops="100",
         peak_ram="2048", comm="0.5", processor="CPU", tpu_energy="", period="60"):
    return {
        "experiment_run_id": run, "task_id": task, "workflow_status": status, "is_final_attempt": final,
        "task_time_sec": time, "cost_effective_usd": cost, "energy_kwh": energy, "total_gflops": gflops,
        "peak_ram_mb": peak_ram, "comm_data_gb": comm, "throughput_processor": processor,
        "tpu_energy_kwh_est": tpu_energy, "period_seconds": period,
        "cpu_count": "4", "environment_type": "LOCAL", "provider": "local",
    }


def _runs(count, **overrides):
    rows = []
    for index in range(count):
        for task in ("ingest", "train"):
            rows.append(_row(f"r{index}", task, time=str(10 * (index + 1)), **overrides))
    return rows


# --- cenários declarados --------------------------------------------------------------------------

def test_shipped_scenarios_are_the_four_declared_approaches_and_valid():
    scenarios = {s["scenario_id"]: s for s in ur.load_scenarios()}

    assert list(scenarios) == ["economica", "sustentavel", "tempo", "balanceada"]
    assert (scenarios["economica"]["alpha1"], scenarios["economica"]["alpha2"], scenarios["economica"]["alpha3"]) == (0.8, 0.1, 0.1)
    assert max(ur.ALPHAS, key=lambda a: scenarios["sustentavel"][a]) == "alpha3"  # energia
    assert max(ur.ALPHAS, key=lambda a: scenarios["tempo"][a]) == "alpha2"  # makespan
    balanced = [scenarios["balanceada"][a] for a in ur.ALPHAS]
    assert sum(balanced) == pytest.approx(1.0) and all(0.33 <= a <= 0.34 for a in balanced)
    assert all(not s["requirements"] for s in scenarios.values())  # nada declarado por mim


def _write_scenarios(tmp_path, scenarios):
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")
    return path


def _scenario(**overrides):
    return {"scenario_id": "x", "alpha1": 0.5, "alpha2": 0.25, "alpha3": 0.25, "requirements": {}, **overrides}


@pytest.mark.parametrize(
    ("scenarios", "message"),
    [
        ([_scenario(alpha1=0.5, alpha2=0.5, alpha3=0.5)], "deve ser 1"),
        ([_scenario(alpha1=1.2, alpha2=-0.1, alpha3=-0.1)], "entre 0 e 1"),
        ([_scenario(alpha1="0.5")], "entre 0 e 1"),
        ([_scenario(), _scenario()], "repetido"),
        ([_scenario(scenario_id="")], "ausente"),
        ([_scenario(requirements={"inventado": 1})], "desconhecidos"),
        ([_scenario(requirements={"c_m_usd": 0})], "positivo"),
        ([_scenario(requirements={"c_m_usd": -3})], "positivo"),
        ([_scenario(requirements={"t_m_periods": 2.5})], "inteiro"),
        ([_scenario(requirements={"n_m": True})], "positivo"),
        ([], "nenhum cenário"),
    ],
)
def test_invalid_scenarios_are_rejected_with_a_clear_message(tmp_path, scenarios, message):
    with pytest.raises(ValueError, match=message):
        ur.load_scenarios(_write_scenarios(tmp_path, scenarios))


def test_scenarios_path_can_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(ur.SCENARIOS_ENV, str(_write_scenarios(tmp_path, [_scenario(scenario_id="meu")])))

    assert [s["scenario_id"] for s in ur.load_scenarios()] == ["meu"]


# --- sugestão ---------------------------------------------------------------------------------------

def test_quantile_interpolates_linearly():
    assert ur.quantile([1, 2, 3, 4, 5], 0.5) == 3
    assert ur.quantile([10, 20], 0.9) == pytest.approx(19.0)
    assert ur.quantile([7], 0.9) == 7


def test_suggestions_sum_all_tasks_of_each_run_then_take_median_for_work_and_p90_for_the_rest():
    rows = _runs(3)  # runs com 10/20/30 s por tarefa: tempo 20/40/60 s por execução

    suggestions, basis = ur.suggest_requirements(rows, resource_count=2, period_seconds=60)

    assert suggestions["g_f_gflop"] == 200  # mediana das somas (2 tarefas × 100 GFLOP)
    assert suggestions["c_m_usd"] == pytest.approx(1.0) and suggestions["e_ref_kwh"] == pytest.approx(0.004)
    assert suggestions["t_m_periods"] == 1  # p90 = 56 s de makespan somado, em períodos de 60 s
    assert suggestions["m_c_gb"] == pytest.approx(2.0) and suggestions["d_s_gb"] == pytest.approx(0.5)
    assert suggestions["n_m"] == 2
    assert "3 execuções bem-sucedidas" in basis


def test_makespan_periods_round_up_and_follow_the_declared_period():
    rows = [_row("r0", "t", time="125")]

    assert ur.suggest_requirements(rows, 1, 60)[0]["t_m_periods"] == 3  # ⌈125 / 60⌉
    assert ur.suggest_requirements(rows, 1, 300)[0]["t_m_periods"] == 1


def test_failed_runs_and_non_final_attempts_are_not_used():
    rows = (_runs(1)
            + [_row("falhou", "t", status="failed", gflops="9999")]
            + [_row("r0", "t", final="False", gflops="8888")])

    suggestions, basis = ur.suggest_requirements(rows, 1, 60)

    assert suggestions["g_f_gflop"] == 200 and "1 execuções" in basis


def test_a_metric_missing_in_any_task_is_not_suggested_from_a_partial_sum():
    rows = [_row("r0", "ingest", energy=""), _row("r0", "train", energy="0.01")]

    suggestions, _ = ur.suggest_requirements(rows, 1, 60)

    assert "e_ref_kwh" not in suggestions  # a soma parcial subestimaria a execução
    assert "c_m_usd" in suggestions


def test_tpu_estimate_counts_only_for_tasks_that_ran_on_tpu():
    rows = [_row("r0", "ingest", energy="0.001", tpu_energy="0.5", processor="CPU"),
            _row("r0", "train", energy="0.002", tpu_energy="0.1", processor="TPU")]

    suggestions, _ = ur.suggest_requirements(rows, 1, 60)

    assert suggestions["e_ref_kwh"] == pytest.approx(0.001 + 0.002 + 0.1)


def test_without_successful_runs_only_the_resource_count_is_suggested():
    suggestions, basis = ur.suggest_requirements([_row("r0", "t", status="failed")], 3, 60)

    assert suggestions == {"n_m": 3} and "0 execuções" in basis
    assert ur.suggest_requirements([], 0, 60)[0] == {}


# --- linhas -------------------------------------------------------------------------------------------

def _scenarios_for_rows():
    return [
        {"scenario_id": "a", "description": "A", "alpha1": 0.8, "alpha2": 0.1, "alpha3": 0.1,
         "requirements": {"c_m_usd": 5.0, "n_m": 2}},
        {"scenario_id": "b", "description": "B", "alpha1": 0.1, "alpha2": 0.1, "alpha3": 0.8, "requirements": {}},
    ]


def test_declared_values_win_and_suggestions_only_fill_the_gaps():
    suggestions = {"c_m_usd": 99.0, "n_m": 9, "t_m_periods": 4, "e_ref_kwh": 1.0, "d_s_gb": 2.0, "m_c_gb": 3.0,
                   "g_f_gflop": 4.0}

    a, b = ur.build_requirement_rows(_scenarios_for_rows(), suggestions, "base", 60)

    assert (a["c_m_usd"], a["c_m_usd_source"]) == (5.0, "declared")
    assert (a["n_m"], a["n_m_source"]) == (2, "declared")
    assert (a["t_m_periods"], a["t_m_periods_source"]) == (4, "suggested")
    assert (b["c_m_usd"], b["c_m_usd_source"]) == (99.0, "suggested")
    assert a["status"] == b["status"] == "needs_confirmation"
    assert a["alpha_source"] == "declared" and a["period_seconds"] == 60 and a["suggestion_basis"] == "base"


def test_status_is_ready_only_when_everything_is_declared_and_incomplete_when_a_value_is_missing():
    full = {field: 1 for field in ur.NUMERIC_FIELDS}
    ready = ur.build_requirement_rows(
        [{"scenario_id": "r", "alpha1": 0.4, "alpha2": 0.3, "alpha3": 0.3, "requirements": full}], {}, "b", 60)[0]
    incomplete = ur.build_requirement_rows(_scenarios_for_rows(), {"n_m": 1}, "b", 60)[0]

    assert ready["status"] == "ready" and ready["missing_fields"] == ""
    assert incomplete["status"] == "incomplete"
    assert set(incomplete["missing_fields"].split(";")) == set(ur.NUMERIC_FIELDS) - {"n_m", "c_m_usd"}
    assert incomplete["e_ref_kwh"] is None and incomplete["e_ref_kwh_source"] is None


# --- arquivo ------------------------------------------------------------------------------------------

def _write_summary(path, rows):
    columns = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_requirements_file_has_one_row_per_scenario_with_the_fixed_columns(tmp_path):
    _write_summary(tmp_path / "experiment_summary_20261203_TPU.csv", _runs(3))

    path = ur.write_user_requirements(tmp_path, "20261203_TPU")

    assert path == tmp_path / "user_requirements_20261203_TPU.csv" and not list(tmp_path.glob("*.tmp"))
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    assert tuple(reader.fieldnames) == ur.REQUIREMENTS_COLUMNS
    assert [r["scenario_id"] for r in rows] == ["economica", "sustentavel", "tempo", "balanceada"]
    assert all(r["status"] == "needs_confirmation" for r in rows)
    for row in rows:
        assert math.isclose(sum(float(row[a]) for a in ur.ALPHAS), 1.0, abs_tol=1e-6)
        assert row["g_f_gflop_source"] == "suggested" and float(row["g_f_gflop"]) == 200
        assert int(row["t_m_periods"]) == 1 and float(row["period_seconds"]) == 60


def test_declared_requirements_from_the_scenario_file_reach_the_csv(tmp_path):
    _write_summary(tmp_path / "experiment_summary_20261203_TPU.csv", _runs(2))
    scenarios = _write_scenarios(tmp_path, [_scenario(requirements={"g_f_gflop": 1234, "c_m_usd": 7.5})])

    path = ur.write_user_requirements(tmp_path, "20261203_TPU", scenarios)

    with open(path, newline="", encoding="utf-8") as file:
        (row,) = list(csv.DictReader(file))
    assert (row["g_f_gflop"], row["g_f_gflop_source"]) == ("1234", "declared")
    assert (row["c_m_usd"], row["c_m_usd_source"]) == ("7.5", "declared")
    assert row["e_ref_kwh_source"] == "suggested"


def test_requirements_are_not_written_without_a_summary(tmp_path):
    assert ur.write_user_requirements(tmp_path, "20261203_TPU") is None
    assert ur.write_requirements(tmp_path) == []


def test_write_requirements_filters_by_day_and_ignores_legacy_names(tmp_path):
    _write_summary(tmp_path / "experiment_summary_20261203_TPU.csv", _runs(1))
    _write_summary(tmp_path / "experiment_summary_20261125_GPU.csv", _runs(1))
    _write_summary(tmp_path / "experiment_summary_TPU-20261203.csv", _runs(1))  # nome antigo: sem snapshot canônico

    assert [p.name for p in ur.write_requirements(tmp_path, "20261203")] == ["user_requirements_20261203_TPU.csv"]
    assert {p.name for p in ur.write_requirements(tmp_path)} == {
        "user_requirements_20261125_GPU.csv", "user_requirements_20261203_TPU.csv",
    }


def test_manifest_lists_the_requirements_file(tmp_path):
    _write_summary(tmp_path / "experiment_summary_20261203_TPU.csv", _runs(1))
    ur.write_user_requirements(tmp_path, "20261203_TPU")

    data = json.loads(manifest.write_manifest(tmp_path, "20261203_TPU").read_text(encoding="utf-8"))

    assert data["files"]["requirements"] == ["user_requirements_20261203_TPU.csv"]


def test_command_line(tmp_path, capsys):
    _write_summary(tmp_path / "experiment_summary_20261203_TPU.csv", _runs(1))

    assert ur.main([str(tmp_path), "--day", "20261203"]) == 0
    assert "user_requirements_20261203_TPU.csv" in capsys.readouterr().out
    assert ur.main([str(tmp_path), "--day", "19990101"]) == 1


def test_runner_hook_writes_requirements_before_the_manifest(monkeypatch, tmp_path):
    from datetime import datetime

    from cli import runners
    from experiment import helpers

    today = datetime.now().astimezone().strftime("%Y%m%d")
    _write_summary(tmp_path / f"experiment_summary_{today}_TPU.csv", _runs(1))
    monkeypatch.setattr(helpers, "METRICS_DIR", tmp_path)

    runners._write_snapshot_artifacts()

    data = json.loads((tmp_path / f"manifest_{today}_TPU.json").read_text(encoding="utf-8"))
    assert data["files"]["requirements"] == [f"user_requirements_{today}_TPU.csv"]
