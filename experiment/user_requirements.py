"""Requisitos do usuário por cenário (D7): ``user_requirements_<dataset_id>.csv``.

Os cenários vêm de ``config/user_requirements.json`` (ou ``PSLA4ML_USER_REQUIREMENTS``): nome,
descrição, pesos ``alpha1`` (custo), ``alpha2`` (tempo) e ``alpha3`` (energia), que somam 1, e os
requisitos que o usuário já declarou. Cada requisito numérico sai com a sua origem:

- ``declared``: valor declarado no cenário;
- ``suggested``: sem declaração, calculado das execuções bem-sucedidas do snapshot (veja
  :func:`suggest_requirements`). É sugestão, não requisito: o cenário fica ``needs_confirmation``
  até o usuário copiar os valores para ``requirements``;
- vazio: sem declaração e sem dado para sugerir (``incomplete``, com ``missing_fields``).

Requisito não é estatística dos runs (D7); a sugestão só poupa o trabalho de partir do zero.

Uso::

    python -m experiment.user_requirements <diretório> --day 20261203
    python -m experiment.user_requirements <diretório> --all
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .manifest import dataset_id_of, snapshot_files

logger = logging.getLogger(__name__)

DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "config" / "user_requirements.json"
SCENARIOS_ENV = "PSLA4ML_USER_REQUIREMENTS"
FILE_PREFIX = "user_requirements_"

NUMERIC_FIELDS = ("n_m", "c_m_usd", "t_m_periods", "e_ref_kwh", "d_s_gb", "m_c_gb", "g_f_gflop")
ALPHAS = ("alpha1", "alpha2", "alpha3")
ALPHA_TOLERANCE = 1e-6
QUANTILE_BUDGET = 0.9  # orçamentos, disco e memória: cobrem 90 % das execuções
QUANTILE_WORK = 0.5  # G_f: a execução típica

REQUIREMENTS_COLUMNS = (
    "scenario_id", "description", *NUMERIC_FIELDS, *ALPHAS, "period_seconds",
    *(f"{field}_source" for field in NUMERIC_FIELDS), "alpha_source",
    "suggestion_basis", "status", "missing_fields",
)


# ---------------------------------------------------------------------------
# Cenários declarados
# ---------------------------------------------------------------------------

def _number(value: Any, label: str, *, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} deve ser um número positivo, mas é {value!r}.")
    if integer and int(value) != value:
        raise ValueError(f"{label} deve ser inteiro, mas é {value!r}.")
    return value


def load_scenarios(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Cenários declarados, validados. Levanta ``ValueError`` com o cenário e o campo inválidos."""
    source = Path(path or os.getenv(SCENARIOS_ENV) or DEFAULT_SCENARIOS_PATH)
    with open(source, encoding="utf-8") as file:
        scenarios = json.load(file).get("scenarios", [])
    if not scenarios:
        raise ValueError(f"{source} não declara nenhum cenário.")
    seen: set[str] = set()
    for scenario in scenarios:
        name = str(scenario.get("scenario_id") or "").strip()
        if not name or name in seen:
            raise ValueError(f"scenario_id ausente ou repetido: {name!r}.")
        seen.add(name)
        alphas = [scenario.get(alpha) for alpha in ALPHAS]
        if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a <= 1 for a in alphas):
            raise ValueError(f"Cenário {name}: alpha1..3 devem estar entre 0 e 1, mas são {alphas}.")
        if abs(sum(alphas) - 1) > ALPHA_TOLERANCE:
            raise ValueError(f"Cenário {name}: alpha1 + alpha2 + alpha3 deve ser 1, mas soma {sum(alphas)}.")
        declared = scenario.get("requirements") or {}
        unknown = set(declared) - set(NUMERIC_FIELDS)
        if unknown:
            raise ValueError(f"Cenário {name}: requisitos desconhecidos {sorted(unknown)}.")
        for field, value in declared.items():
            _number(value, f"Cenário {name}: {field}", integer=field in ("n_m", "t_m_periods"))
    return scenarios


# ---------------------------------------------------------------------------
# Sugestão a partir dos dados
# ---------------------------------------------------------------------------

def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def quantile(values: Sequence[float], q: float) -> float:
    """Quantil ``q`` (0–1) com interpolação linear; ``values`` não vazio."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _sum_all(values: Iterable[float | None]) -> float | None:
    """Soma de ``values``; ``None`` se algum falta (uma soma parcial subestimaria a execução)."""
    values = list(values)
    return sum(values) if values and all(v is not None for v in values) else None  # type: ignore[arg-type]


def _run_totals(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Totais de uma execução (tentativas finais de todas as tarefas)."""
    energy = [
        None if (e := _float(r.get("energy_kwh"))) is None
        else e + ((_float(r.get("tpu_energy_kwh_est")) or 0.0) if r.get("throughput_processor") == "TPU" else 0.0)
        for r in rows
    ]
    peaks = [p for r in rows if (p := _float(r.get("peak_ram_mb"))) is not None]
    return {
        "time_sec": _sum_all(_float(r.get("task_time_sec")) for r in rows),
        "cost_usd": _sum_all(_float(r.get("cost_effective_usd")) for r in rows),
        "energy_kwh": _sum_all(energy),
        "gflops": _sum_all(_float(r.get("total_gflops")) for r in rows),
        "mem_gb": max(peaks) / 1024 if peaks else None,
        "disk_gb": next((g for r in rows if (g := _float(r.get("comm_data_gb"))) is not None), None),
    }


def suggest_requirements(
    summary_rows: Iterable[Mapping[str, Any]], resource_count: int, period_seconds: float,
) -> tuple[dict[str, float], str]:
    """Sugestões ``{campo: valor}`` e a base usada, a partir das execuções bem-sucedidas.

    Por execução somam-se as tentativas finais de todas as tarefas (``G_f`` conta todas). Entre as
    execuções: ``g_f_gflop`` é a mediana; ``c_m_usd``, ``e_ref_kwh``, ``d_s_gb``, ``m_c_gb`` e o
    makespan (``t_m_periods`` = ⌈p90 do tempo ÷ período⌉) são o p90, para cobrir a maioria das
    execuções sem fixar o requisito no pior caso. ``n_m`` é o nº de recursos do catálogo (sem limite
    de concorrência). Campos sem dado completo em nenhuma execução não são sugeridos.
    """
    by_run: dict[str, list[Mapping[str, Any]]] = {}
    for row in summary_rows:
        has_flags = "is_final_attempt" in row and "workflow_status" in row
        if has_flags and (not _flag(row["is_final_attempt"]) or row["workflow_status"] != "success"):
            continue
        by_run.setdefault(str(row.get("experiment_run_id")), []).append(row)
    totals = [_run_totals(rows) for rows in by_run.values()]

    def values(key: str) -> list[float]:
        return [t[key] for t in totals if t[key] is not None]  # type: ignore[misc]

    suggestions: dict[str, float] = {}
    if resource_count > 0:
        suggestions["n_m"] = resource_count
    for field, key, q in (("c_m_usd", "cost_usd", QUANTILE_BUDGET), ("e_ref_kwh", "energy_kwh", QUANTILE_BUDGET),
                          ("d_s_gb", "disk_gb", QUANTILE_BUDGET), ("m_c_gb", "mem_gb", QUANTILE_BUDGET),
                          ("g_f_gflop", "gflops", QUANTILE_WORK)):
        if values(key):
            suggestions[field] = quantile(values(key), q)
    if values("time_sec"):
        suggestions["t_m_periods"] = max(1, math.ceil(quantile(values("time_sec"), QUANTILE_BUDGET) / period_seconds))
    basis = (f"{len(by_run)} execuções bem-sucedidas; mediana para g_f_gflop, p{int(QUANTILE_BUDGET * 100)} "
             f"para os demais; n_m = {resource_count} recursos do catálogo")
    return suggestions, basis


# ---------------------------------------------------------------------------
# Linhas e arquivo
# ---------------------------------------------------------------------------

def build_requirement_rows(
    scenarios: Sequence[Mapping[str, Any]], suggestions: Mapping[str, float], basis: str, period_seconds: float,
) -> list[dict[str, Any]]:
    """Uma linha por cenário; o declarado vale, e a sugestão só preenche o que falta."""
    rows = []
    for scenario in scenarios:
        declared = scenario.get("requirements") or {}
        row: dict[str, Any] = {
            "scenario_id": scenario["scenario_id"], "description": scenario.get("description", ""),
            **{alpha: scenario[alpha] for alpha in ALPHAS},
            "period_seconds": period_seconds, "alpha_source": "declared", "suggestion_basis": basis,
        }
        for field in NUMERIC_FIELDS:
            if field in declared:
                row[field], row[f"{field}_source"] = declared[field], "declared"
            elif field in suggestions:
                row[field], row[f"{field}_source"] = suggestions[field], "suggested"
            else:
                row[field], row[f"{field}_source"] = None, None
        missing = [field for field in NUMERIC_FIELDS if row[field] is None]
        row["missing_fields"] = ";".join(missing)
        row["status"] = (
            "incomplete" if missing
            else "needs_confirmation" if any(row[f"{f}_source"] == "suggested" for f in NUMERIC_FIELDS)
            else "ready"
        )
        rows.append(row)
    return rows


def requirements_path(directory: Path, dataset_id: str) -> Path:
    return directory / f"{FILE_PREFIX}{dataset_id}.csv"


def write_user_requirements(
    directory: str | Path, dataset_id: str, scenarios_path: str | Path | None = None,
) -> Path | None:
    """Grava ``user_requirements_<dataset_id>.csv``; ``None`` se o snapshot não tem summary."""
    from .persistence import period_seconds as default_period
    from .resource_catalog import build_catalog_rows

    directory = Path(directory)
    summaries = snapshot_files(directory, dataset_id)["summary"]
    if not summaries:
        return None
    summary_rows: list[dict[str, str]] = []
    for name in summaries:
        with open(directory / name, newline="", encoding="utf-8") as file:
            summary_rows.extend(csv.DictReader(file))
    period = next((p for row in summary_rows if (p := _float(row.get("period_seconds")))), None) or default_period()
    suggestions, basis = suggest_requirements(summary_rows, len(build_catalog_rows(summary_rows)), period)
    rows = build_requirement_rows(load_scenarios(scenarios_path), suggestions, basis, period)

    target = requirements_path(directory, dataset_id)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REQUIREMENTS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    pending = {row["scenario_id"]: row["status"] for row in rows if row["status"] != "ready"}
    logger.info("Requisitos do usuário: %s (cenários a confirmar/completar: %s)", target.name, pending or "nenhum")
    return target


def write_requirements(directory: str | Path, day: str | None = None) -> list[Path]:
    """Requisitos de cada snapshot de ``directory`` (ou do ``day``) que tem ``experiment_summary``."""
    directory = Path(directory)
    ids = sorted({i for p in directory.glob("experiment_summary_*.csv") if (i := dataset_id_of(p.name))
                  and (day is None or i.startswith(f"{day}_"))})
    written = (write_user_requirements(directory, dataset_id) for dataset_id in ids)
    return [path for path in written if path]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera user_requirements_<id>.csv a partir do summary e dos cenários.")
    parser.add_argument("directory", help="diretório dos CSVs (ex.: output/experiments/metrics)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--day", help="só os snapshots deste dia (YYYYMMDD)")
    selection.add_argument("--all", action="store_true", help="todos os snapshots (padrão)")
    parser.add_argument("--scenarios", help=f"arquivo de cenários (padrão: {DEFAULT_SCENARIOS_PATH.name})")
    args = parser.parse_args(argv)
    if args.scenarios:
        os.environ[SCENARIOS_ENV] = args.scenarios
    written = write_requirements(args.directory, args.day)
    for path in written:
        print(path)
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
