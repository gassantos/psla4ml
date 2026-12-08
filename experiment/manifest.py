"""Manifesto por snapshot (D9) e migração dos nomes de arquivo antigos para o nome canônico.

Um snapshot é o conjunto de arquivos de um dia e de uma classe de hardware, identificado por
``dataset_id = <YYYYMMDD>_<TIPO>`` (ex.: ``20261203_TPU``). Os arquivos seguem
``<tipo>_<dataset_id>[_schema-<hash>].csv`` e o ``manifest_<dataset_id>.json`` declara quais são,
com ``period_seconds``, ``schema_version``, ``tariffs_version`` e a verificação de pareamento entre o
``experiment_summary`` e o ``emissions`` (``emissions.experiment_id == summary.experiment_run_id``
e ``emissions.run_id == summary.attempt_id``).

``tariffs_version`` vem de ``PSLA4ML_TARIFFS_VERSION``: a tabela de tarifas de comunicação não é
deste repositório, então a versão é declarada, nunca inferida; sem declaração fica ``null``.

Uso::

    python -m experiment.manifest <diretório> --day 20261203      # manifesto(s) do dia
    python -m experiment.manifest <diretório> --all               # de todos os snapshots
    python -m experiment.manifest <diretório> --migrate [--apply] # nomes antigos -> canônico
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TARIFFS_VERSION_ENV = "PSLA4ML_TARIFFS_VERSION"
MANIFEST_SCHEMA_VERSION = "1.0"

# Tipos de arquivo de um snapshot, na ordem do manifesto.
KINDS = {
    "summary": "experiment_summary",
    "emissions": "emissions",
    "catalog": "resource_catalog",
}
_KIND_BY_PREFIX = {prefix: kind for kind, prefix in KINDS.items()}
_PREFIXES = "|".join(sorted(KINDS.values(), key=len, reverse=True))
_SCHEMA = r"(?:_schema-[0-9a-f]{8})?"
# <tipo>_<YYYYMMDD>_<TIPO>[_schema-<hash>].csv
_CANONICAL = re.compile(rf"^(?P<prefix>{_PREFIXES})_(?P<id>\d{{8}}_[A-Z0-9]+){_SCHEMA}\.csv$")
# Nome anterior ao D9: <tipo>_<TIPO>-<YYYYMMDD>[_schema-<hash>].csv
_LEGACY = re.compile(rf"^(?P<prefix>{_PREFIXES})_(?P<hw>[A-Z0-9]+)-(?P<day>\d{{8}})(?P<schema>{_SCHEMA})\.csv$")


def canonical_name(legacy_name: str) -> str | None:
    """Nome canônico de um arquivo com o nome antigo; ``None`` se já é canônico ou não é um arquivo do snapshot."""
    match = _LEGACY.match(legacy_name)
    if not match:
        return None
    return f"{match['prefix']}_{match['day']}_{match['hw']}{match['schema']}.csv"


def dataset_id_of(name: str) -> str | None:
    """``dataset_id`` de um nome canônico; ``None`` para outros nomes."""
    match = _CANONICAL.match(name)
    return match["id"] if match else None


def snapshot_files(directory: Path, dataset_id: str) -> dict[str, list[str]]:
    """Arquivos do snapshot por tipo (``summary``, ``emissions``, ``catalog``), ordenados."""
    files: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for path in sorted(directory.glob(f"*_{dataset_id}*.csv")):
        match = _CANONICAL.match(path.name)
        if match and match["id"] == dataset_id:
            files[_KIND_BY_PREFIX[match["prefix"]]].append(path.name)
    return files


def read_data_rows(path: Path) -> list[dict[str, str]]:
    """Linhas de dados de um CSV, sem cabeçalhos repetidos no meio do arquivo.

    Um cabeçalho repetido (artefato de gravações concorrentes antigas) apareceria como um run extra
    chamado ``experiment_run_id``; é descartado com aviso.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        all_rows = list(reader)
    rows = [row for row in all_rows if [row.get(name) for name in header] != header]
    dropped = len(all_rows) - len(rows)
    if dropped:
        logger.warning("%s: %d linha(s) de cabeçalho repetida(s) ignorada(s).", path.name, dropped)
    return rows


def _read_rows(directory: Path, names: Sequence[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in names:         rows.extend(read_data_rows(directory / name))
    return rows


def pairing(summary_rows: Sequence[dict[str, str]], emissions_rows: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Confere o pareamento summary ↔ emissions por run (``experiment_id``) e por tentativa (``run_id``).

    ``paired`` é verdadeiro quando toda tentativa do summary tem sua linha de emissões e o
    emissions não tem execuções fora do summary.
    """
    runs = {row.get("experiment_run_id") for row in summary_rows} - {None, ""}
    attempts = {row.get("attempt_id") for row in summary_rows} - {None, ""}
    emission_runs = {row.get("experiment_id") for row in emissions_rows} - {None, ""}
    emission_attempts = {row.get("run_id") for row in emissions_rows} - {None, ""}
    without_emissions = sorted(attempts - emission_attempts)
    return {
        "runs_in_summary": len(runs),
        "runs_in_emissions": len(emission_runs),
        "attempts_in_summary": len(attempts),
        "attempts_without_emissions": len(without_emissions),
        "emission_runs_outside_summary": len(emission_runs - runs),
        "paired": bool(attempts) and not without_emissions and not (emission_runs - runs),
    }


def _first_value(rows: Sequence[dict[str, str]], column: str) -> str | None:
    return next((value for row in rows if (value := (row.get(column) or "").strip())), None)


def build_manifest(directory: Path, dataset_id: str, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """Manifesto do snapshot ``dataset_id`` a partir dos arquivos de ``directory``."""
    from .persistence import SUMMARY_SCHEMA_VERSION, period_seconds
    from .pricing import load_pricing_table
    from .tpu_power import load_tpu_table

    files = snapshot_files(directory, dataset_id)
    summary_rows = _read_rows(directory, files["summary"])
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    declared_period = _first_value(summary_rows, "period_seconds")
    return {
        "manifest_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "created_at": (previous or {}).get("created_at", now),
        "updated_at": now,
        "period_seconds": float(declared_period) if declared_period else period_seconds(),
        "schema_version": _first_value(summary_rows, "schema_version") or SUMMARY_SCHEMA_VERSION,
        "tariffs_version": os.getenv(TARIFFS_VERSION_ENV) or None,
        "reference_tables": {
            "pricing": load_pricing_table().get("version"),
            "tpu": load_tpu_table().get("version"),
        },
        "files": files,
        "pairing": pairing(summary_rows, _read_rows(directory, files["emissions"])),
    }


def manifest_path(directory: Path, dataset_id: str) -> Path:
    return directory / f"manifest_{dataset_id}.json"


def write_manifest(directory: str | Path, dataset_id: str) -> Path | None:
    """Grava ``manifest_<dataset_id>.json``; ``None`` se o snapshot não tem nenhum arquivo.

    Reescrever preserva ``created_at``; a troca do arquivo é atômica.
    """
    directory = Path(directory)
    if not any(snapshot_files(directory, dataset_id).values()):
        return None
    target = manifest_path(directory, dataset_id)
    previous: dict[str, Any] | None = None
    if target.exists():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
    manifest = build_manifest(directory, dataset_id, previous)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
    pairing_info = manifest["pairing"]
    level = logging.INFO if pairing_info["paired"] else logging.WARNING
    logger.log(level, "Manifesto: %s (pareado=%s, tentativas sem emissões=%d)", target.name,
               pairing_info["paired"], pairing_info["attempts_without_emissions"])
    return target


def dataset_ids(directory: str | Path, day: str | None = None) -> list[str]:
    """``dataset_id`` dos snapshots de ``directory`` (todos, ou só os de ``day``), em ordem cronológica."""
    ids = {found for path in Path(directory).glob("*.csv") if (found := dataset_id_of(path.name))}
    return sorted(i for i in ids if day is None or i.startswith(f"{day}_"))


def write_manifests(directory: str | Path, day: str | None = None) -> list[Path]:
    """Manifesto de cada snapshot de ``directory`` (ou do ``day``)."""
    written = (write_manifest(directory, dataset_id) for dataset_id in dataset_ids(directory, day))
    return [path for path in written if path]


def migrate_legacy_names(directory: str | Path, apply: bool = False) -> list[tuple[Path, Path]]:
    """Renomeia ``<tipo>_<TIPO>-<DATA>.csv`` para ``<tipo>_<DATA>_<TIPO>.csv``.

    Sem ``apply``, só lista o que seria renomeado. Nunca sobrescreve: se o destino já existe, o
    arquivo antigo fica como está (e é listado como pendência pelo chamador, que compara os retornos).
    """
    directory = Path(directory)
    changes: list[tuple[Path, Path]] = []
    for path in sorted(directory.glob("*.csv")):
        new_name = canonical_name(path.name)
        target = directory / new_name if new_name else None
        if target is None or target.exists():
            continue
        changes.append((path, target))
        if apply:
            path.rename(target)
    return changes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manifestos de snapshot e migração de nomes (D9).")
    parser.add_argument("directory", help="diretório dos CSVs (ex.: output/experiments/metrics)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--day", help="só os snapshots deste dia (YYYYMMDD)")
    selection.add_argument("--all", action="store_true", help="todos os snapshots (padrão)")
    parser.add_argument("--migrate", action="store_true", help="renomeia nomes antigos para o canônico")
    parser.add_argument("--apply", action="store_true", help="com --migrate, executa os renomeios (padrão: só lista)")
    args = parser.parse_args(argv)

    if args.migrate:
        for old, new in migrate_legacy_names(args.directory, apply=args.apply):
            print(f"{'renomeado' if args.apply else 'renomearia'}: {old.name} -> {new.name}")
        return 0
    written = write_manifests(args.directory, args.day)
    for path in written:
        print(path)
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
