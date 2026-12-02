"""Potência (TDP) e HBM da TPU da execução, para estimar a energia que o CodeCarbon não mede.

``tpu_power_profile(machine)`` devolve ``tpu_power_w`` (todos os chips), ``tpu_hbm_gb`` e
``tpu_power_source`` (a origem do valor). A energia estimada de uma tentativa é
``tpu_power_w × tempo`` e entra no summary como ``tpu_energy_kwh_est``, separada do ``energy_kwh``
medido: é um teto (TDP), não uma medição.

Prioridade: ``PSLA4ML_TPU_POWER_W`` (potência total declarada, em W) e, sem ela, a tabela
``config/tpu_reference.json`` por geração. Sem TPU, tudo é ``None``; com TPU não identificável,
o motivo vai em ``tpu_power_source`` e nada é inventado.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TABLE_PATH = Path(__file__).resolve().parents[1] / "config" / "tpu_reference.json"

TPU_POWER_ENV = "PSLA4ML_TPU_POWER_W"
TPU_TABLE_ENV = "PSLA4ML_TPU_TABLE"

_TPU_MODEL_PATTERN = re.compile(r"^(v\d+[a-z]*)-(\d+)$")
_NO_TPU = {"tpu_power_w": None, "tpu_hbm_gb": None, "tpu_power_source": None}


@lru_cache(maxsize=4)
def _load_table(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_tpu_table(path: str | Path | None = None) -> dict[str, Any]:
    """Tabela de referência (``PSLA4ML_TPU_TABLE`` ou ``config/tpu_reference.json``)."""
    return _load_table(str(path or os.getenv(TPU_TABLE_ENV) or DEFAULT_TABLE_PATH))


def _declared_power_w() -> float | None:
    try:
        value = float(os.getenv(TPU_POWER_ENV, ""))
    except ValueError:
        return None
    return value if value > 0 else None


def tpu_power_profile(machine: Mapping[str, Any], table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``tpu_power_w``, ``tpu_hbm_gb`` e ``tpu_power_source`` da TPU descrita em ``machine``."""
    count = machine.get("tpu_count")
    if count == 0:
        return dict(_NO_TPU)

    table = table if table is not None else load_tpu_table()
    match = _TPU_MODEL_PATTERN.match(str(machine.get("tpu_model") or ""))
    spec = table.get("generations", {}).get(match.group(1)) if match else None
    chips = max(int(match.group(2)) // spec["cores_per_chip"], 1) if match and spec else None
    reference = f"reference_table@{table.get('version')}:{spec['status']}" if spec else None
    hbm = round(chips * spec["hbm_gb_per_chip"], 2) if spec else None

    declared = _declared_power_w()
    if declared is not None:  # a potência declarada vale; a HBM ainda vem da tabela, se a TPU é conhecida
        return {"tpu_power_w": declared, "tpu_hbm_gb": hbm, "tpu_power_source": "declared:env"}
    if count is None or not match:
        return {**_NO_TPU, "tpu_power_source": "unavailable:tpu_unidentified"}
    if not spec:
        return {**_NO_TPU, "tpu_power_source": "unavailable:unknown_tpu_generation"}
    return {
        "tpu_power_w": round(chips * spec["tdp_w_per_chip"], 2),
        "tpu_hbm_gb": hbm,
        "tpu_power_source": reference,
    }
