"""Catálogo de recursos em CSV (D1): uma linha por recurso observado num ``experiment_summary``.

``resource_catalog_<id>.csv`` espelha o nome do summary de onde saiu
(``experiment_summary_<id>.csv``), o que mantém os dois do mesmo snapshot. Cada linha reúne
identidade (ambiente, instância, região, zona), hardware, preço e os parâmetros do MILP medidos nas
execuções daquele recurso: potência média e throughput por núcleo (``g^p_i``, D3).

Nada é inventado: o que as execuções não mediram fica vazio e entra em ``missing_fields``, que lista
os campos obrigatórios do D1 sem valor, incluindo a regra ``n^p_i > 0`` ⇒ ``g^p_i > 0``.
Só recursos que executaram algo entram; hardware nunca usado não tem como ser descrito aqui.

Uso para regenerar a partir de um summary existente::

    python -m experiment.resource_catalog experiment_summary_20261203_TPU.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUMMARY_PREFIX = "experiment_summary_"
CATALOG_PREFIX = "resource_catalog_"

# Identidade de um recurso: o que o distingue de outro candidato.
_IDENTITY = (
    "environment_type", "provider", "instance_type", "region", "zone",
    "cpu_count", "gpu_count", "gpu_model", "tpu_count", "tpu_model",
)
PROCESSORS = ("cpu", "gpu", "tpu")

CATALOG_COLUMNS = (
    "resource_id", "environment_type", "provider", "instance_type", "region", "zone",
    "cpu_count", "cpu_model", "gpu_count", "gpu_model", "tpu_count", "tpu_model",
    "ram_total_gb", "disk_total_gb", "disk_free_gb", "vram_total_gb", "tpu_hbm_gb",
    "price_usd_per_hour", "pricing_model", "price_source",
    "power_avg_w", "tpu_power_w", "power_source",
    "g_cpu_gflops_per_core", "g_cpu_source", "g_cpu_precision",
    "g_gpu_gflops_per_core", "g_gpu_source", "g_gpu_precision",
    "g_tpu_gflops_per_core", "g_tpu_source", "g_tpu_precision",
    "observed_runs", "missing_fields",
)
# Obrigatórios do D1 que o catálogo não deriva de outra regra; ``zone``/``region``/``instance_type``
# só para nuvem. Os ``g_<p>`` e a potência têm regras próprias abaixo.
_ALWAYS_REQUIRED = ("environment_type", "provider", "cpu_count", "ram_total_gb", "disk_total_gb",
                    "price_usd_per_hour", "pricing_model", "power_avg_w")
_CLOUD_REQUIRED = ("instance_type", "region", "zone")


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # descarta NaN


def _text(value: Any) -> str | None:
    text = "" if value is None else str(value).strip()
    return text or None


def _first(rows: Sequence[Mapping[str, Any]], column: str) -> str | None:
    return next((text for row in rows if (text := _text(row.get(column)))), None)


def _last(rows: Sequence[Mapping[str, Any]], column: str) -> str | None:
    return next((text for row in reversed(rows) if (text := _text(row.get(column)))), None)


def _slug(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def _resource_slug(key: Mapping[str, str | None]) -> str:
    """Identificador legível e estável do recurso (ambiente + instância + aceleradores)."""
    parts = [_slug(key["environment_type"]) or "unknown", _slug(key["instance_type"])]
    if _float(key["tpu_count"]):
        parts.append(f"tpu-{_slug(key['tpu_model']) or key['tpu_count']}")
    if _float(key["gpu_count"]):
        parts.append(f"gpu-{_slug(key['gpu_model']) or 'unknown'}-x{int(float(key['gpu_count']))}")
    if not (_float(key["tpu_count"]) or _float(key["gpu_count"])):
        parts.append(f"cpu-{int(float(key['cpu_count']))}c" if _float(key["cpu_count"]) else "cpu")
    return "-".join(p for p in parts if p)


def _power_avg_w(rows: Iterable[Mapping[str, Any]]) -> float | None:
    """Potência média medida (CodeCarbon) do recurso: energia total / tempo total, em W."""
    energy_kwh = time_sec = 0.0
    for row in rows:
        energy, time = _float(row.get("energy_kwh")), _float(row.get("task_time_sec"))
        if energy and energy > 0 and time and time > 0:
            energy_kwh += energy
            time_sec += time
    return energy_kwh * 3.6e6 / time_sec if time_sec else None


def _throughput(rows: Sequence[Mapping[str, Any]], processor: str) -> tuple[float | None, str | None, str | None]:
    """``(g, origem, precisão)`` de um processador: média das tentativas que o mediram.

    Usa as colunas ``throughput_*`` (B8); em summaries antigos, a CPU cai no benchmark
    (``cpu_gflops_per_core``, fp64). A origem e a precisão são as mais frequentes entre as amostras.
    """
    samples = [
        (value, _text(row.get("throughput_source")), _text(row.get("throughput_precision")))
        for row in rows
        if _text(row.get("throughput_processor")) == processor.upper()
        and (value := _float(row.get("throughput_gflops_per_core"))) is not None and value > 0
    ]
    if not samples and processor == "cpu":
        values = [v for row in rows if (v := _float(row.get("cpu_gflops_per_core"))) and v > 0]
        samples = [(v, "measured_benchmark", "fp64") for v in values]
    if not samples:
        return None, None, None
    mean = sum(value for value, _, _ in samples) / len(samples)
    source = Counter(s for _, s, _ in samples if s).most_common(1)
    precision = Counter(p for _, _, p in samples if p).most_common(1)
    return mean, source[0][0] if source else None, precision[0][0] if precision else None


def _row_for(key: tuple[tuple[str, str | None], ...], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    identity = dict(key)
    power = _power_avg_w(rows)
    out: dict[str, Any] = {
        **identity,
        "cpu_model": _first(rows, "cpu_model"),
        "ram_total_gb": _first(rows, "ram_total_gb"),
        "disk_total_gb": _first(rows, "disk_total_gb"),
        "disk_free_gb": _last(rows, "disk_free_gb"),  # o mais recente: a capacidade útil de agora
        "vram_total_gb": _first(rows, "vram_total_gb"),
        "tpu_hbm_gb": _first(rows, "tpu_hbm_gb"),
        "price_usd_per_hour": _first(rows, "price_usd_per_hour"),
        "pricing_model": _first(rows, "pricing_model"),
        "price_source": _first(rows, "price_source"),
        "power_avg_w": power,
        "tpu_power_w": _first(rows, "tpu_power_w"),
        "power_source": "measured_from_runs" if power is not None else None,
        "observed_runs": len({row.get("experiment_run_id") for row in rows}),
    }
    for processor in PROCESSORS:
        value, source, precision = _throughput(rows, processor)
        out[f"g_{processor}_gflops_per_core"] = value
        out[f"g_{processor}_source"] = source
        out[f"g_{processor}_precision"] = precision
    out["resource_id"] = _resource_slug(identity)  # type: ignore[arg-type]
    out["missing_fields"] = ";".join(_missing_fields(out))
    return out


def _missing_fields(row: Mapping[str, Any]) -> list[str]:
    """Campos obrigatórios (D1) sem valor; ``g^p`` ausente com ``n^p > 0`` é violação da regra de aceitação."""
    required = list(_ALWAYS_REQUIRED)
    if row.get("environment_type") in ("COLAB", "GCP_STD"):
        required += _CLOUD_REQUIRED
    missing = [column for column in required if _text(row.get(column)) is None]
    for processor, count_column in (("cpu", "cpu_count"), ("gpu", "gpu_count"), ("tpu", "tpu_count")):
        if (_float(row.get(count_column)) or 0) > 0 and _float(row.get(f"g_{processor}_gflops_per_core")) is None:
            missing.append(f"g_{processor}_gflops_per_core")
    if (_float(row.get("gpu_count")) or 0) > 0 and _text(row.get("vram_total_gb")) is None:
        missing.append("vram_total_gb")
    if (_float(row.get("tpu_count")) or 0) > 0 and _text(row.get("tpu_hbm_gb")) is None:
        missing.append("tpu_hbm_gb")
    return missing


def build_catalog_rows(summary_rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Uma linha por recurso distinto das linhas de um ``experiment_summary``, em ordem de aparição.

    ``resource_id`` repetido para recursos diferentes (nomes que colidem) recebe sufixo ``-2``, ``-3``…
    """
    groups: dict[tuple[tuple[str, str | None], ...], list[Mapping[str, Any]]] = {}
    for row in summary_rows:
        key = tuple((column, _text(row.get(column))) for column in _IDENTITY)
        groups.setdefault(key, []).append(row)
    rows = [_row_for(key, group) for key, group in groups.items()]
    seen: Counter[str] = Counter()
    for row in rows:
        seen[row["resource_id"]] += 1
        if seen[row["resource_id"]] > 1:
            row["resource_id"] = f"{row['resource_id']}-{seen[row['resource_id']]}"
    return rows


def catalog_path_for(summary_path: str | Path) -> Path:
    """``resource_catalog_<id>.csv`` ao lado do ``experiment_summary_<id>.csv``."""
    summary_path = Path(summary_path)
    stem = summary_path.stem
    if not stem.startswith(SUMMARY_PREFIX):
        raise ValueError(f"Nome de summary inesperado: {summary_path.name}")
    return summary_path.with_name(f"{CATALOG_PREFIX}{stem[len(SUMMARY_PREFIX):]}.csv")


def write_resource_catalog(summary_path: str | Path) -> Path | None:
    """Gera o catálogo do summary; ``None`` se o summary não existe ou não tem linhas."""
    summary_path = Path(summary_path)
    if not summary_path.exists():
        return None
    with open(summary_path, newline="", encoding="utf-8") as file:
        rows = build_catalog_rows(csv.DictReader(file))
    if not rows:
        return None
    target = catalog_path_for(summary_path)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CATALOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)  # troca atômica: quem lê nunca vê o arquivo pela metade
    incomplete = [row["resource_id"] for row in rows if row["missing_fields"]]
    logger.info("Catálogo de recursos: %s (%d recursos; incompletos: %s)", target, len(rows), incomplete or "nenhum")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera resource_catalog_<id>.csv a partir de experiment_summary_<id>.csv.")
    parser.add_argument("summary", nargs="+", help="caminho(s) de experiment_summary_*.csv")
    args = parser.parse_args(argv)
    status = 0
    for summary in args.summary:
        target = write_resource_catalog(summary)
        print(target if target else f"Sem catálogo para {summary} (inexistente ou vazio)")
        status |= target is None
    return status


if __name__ == "__main__":
    raise SystemExit(main())
