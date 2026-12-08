"""
Persistência de resultados de experimentos
============================================

Construção do dicionário JSON e escrita em CSV acumulado.

Autor: Gustavo Alexandre
"""

import csv
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from .artifact_size import artifact_paths, comm_data_gb, total_size_mb
from .helpers import METRICS_DIR, cloud_identity, hardware_info
from .pricing import resolve_price
from .tpu_power import tpu_power_profile
from .workflow import (
    ExperimentDefinition,
    ExperimentRun,
    TaskActivity,
    TaskExecutionAttempt,
    TaskRun,
    TaskStatus,
    legacy_task_run,
)

logger = logging.getLogger(__name__)

_EMISSIONS_LOCK_TIMEOUT_SEC = 30.0

# Contexto de execução em colunas; grid_* espelha as chaves de gridsearch/config/param_mapping.json.
CONTEXT_COLUMNS = (
    "parallel_workers", "selected_environment",
    "configured_environment", "resource_machine_name",
    "environment_type", "provider", "instance_type", "region", "zone", "cloud_identity_source",
    "price_usd_per_hour", "pricing_model", "price_source",
    "cpu_count", "gpu_count", "gpu_model", "vram_total_gb", "tpu_count", "tpu_model",
    "tpu_power_w", "tpu_hbm_gb", "tpu_power_source",
    "ram_total_gb", "ram_available_gb", "disk_total_gb", "disk_free_gb",
)
# Coluna do CodeCarbon (emissions_*.csv) -> coluna do experiment_summary (BL D2/D5/D10).
# Unidades explícitas no nome; a linha completa segue no emissions_*.csv, ligada por attempt_id.
CODECARBON_COLUMN_MAP = {
    "cpu_power": "cpu_power_w",
    "gpu_power": "gpu_power_w",
    "ram_power": "ram_power_w",
    "cpu_energy": "cpu_energy_kwh",
    "gpu_energy": "gpu_energy_kwh",
    "ram_energy": "ram_energy_kwh",
    "cpu_model": "cpu_model",
    "ram_used_gb": "ram_used_gb",
    "cpu_utilization_percent": "cpu_utilization_percent",
    "gpu_utilization_percent": "gpu_utilization_percent",
    "ram_utilization_percent": "ram_utilization_percent",
    "country_iso_code": "country_iso_code",
    "cloud_provider": "cloud_provider",
    "cloud_region": "cloud_region",
    "on_cloud": "on_cloud",
    "pue": "pue",
    "wue": "wue",
    "tracking_mode": "tracking_mode",
    "codecarbon_version": "codecarbon_version",
}
CODECARBON_COLUMNS = tuple(CODECARBON_COLUMN_MAP.values())


def codecarbon_summary_fields(row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Campos do CodeCarbon que vão ao ``experiment_summary``; vazio se não houve linha."""
    if not row:
        return {}
    return {column: row.get(source) for source, column in CODECARBON_COLUMN_MAP.items()}


# Período t do modelo MILP (decisão D4: 60 s; ``PSLA4ML_PERIOD_SECONDS`` o substitui) e versão do esquema.
PERIOD_SECONDS = 60
PERIOD_SECONDS_ENV = "PSLA4ML_PERIOD_SECONDS"
SUMMARY_SCHEMA_VERSION = "2.0"
# Memória que conta para M_C (decisão D5): RAM do host; VRAM e HBM seguem em colunas próprias.
MEMORY_SCOPE = "host"

# Colunas derivadas de dados já medidos (D2, D4, D10).
DERIVED_COLUMNS = (
    "accelerator_type", "energy_source", "avg_power_w", "tpu_energy_kwh_est",
    "grid_intensity_gco2_per_kwh", "period_seconds", "schema_version", "memory_scope",
)


def _positive_float(value: Any) -> float | None:
    """``value`` como float > 0; ``None`` para vazio, texto inválido, zero ou negativo."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def period_seconds() -> float:
    """Período ``t`` em segundos: ``PSLA4ML_PERIOD_SECONDS`` se válido (> 0), senão 60 s (D4)."""
    declared = _positive_float(os.getenv(PERIOD_SECONDS_ENV))
    if declared is None and os.getenv(PERIOD_SECONDS_ENV):
        logger.warning("%s inválido (%r); usando %s s.", PERIOD_SECONDS_ENV, os.getenv(PERIOD_SECONDS_ENV), PERIOD_SECONDS)
    return declared if declared is not None else PERIOD_SECONDS


# Volume de dados (D6): artefatos da tentativa e dataset + artefatos do workflow, medidos em disco.
COMM_COLUMNS = ("artifact_size_mb", "comm_data_gb")


# Custo e energia por período (D4): c_i e e_i do modelo MILP, e o custo efetivo da tentativa.
PERIOD_COLUMNS = ("cost_per_period_usd", "cost_effective_usd", "energy_per_period_kwh")


def period_summary_fields(
    resources: Mapping[str, Any], avg_power_w: Any, price_usd_per_hour: Any, tpu_power_w: Any,
    processor: str, period: float,
) -> dict[str, Any]:
    """``c_i``, custo efetivo e ``e_i`` de uma tentativa.

    - ``cost_per_period_usd`` = ``price_usd_per_hour × período / 3600``: o custo de contratar o recurso
      por um período, independente de quanto a tarefa durou;
    - ``cost_effective_usd`` = ``price_usd_per_hour × tempo da tarefa / 3600``: o que a tarefa custou
      àquele preço (o ``cost_usd`` continua sendo o da telemetria);
    - ``energy_per_period_kwh`` = potência × período / 3,6e6, com a potência média medida
      (``avg_power_w``) mais ``tpu_power_w`` (TDP) quando a tarefa rodou em TPU; sem potência, vazio.
    """
    price = _positive_float(price_usd_per_hour)
    time_sec = _positive_float(resources.get("task_time_sec"))
    power_w = (_positive_float(avg_power_w) or 0.0) + (_positive_float(tpu_power_w) or 0.0 if processor == "TPU" else 0.0)
    return {
        "cost_per_period_usd": price * period / 3600 if price else None,
        "cost_effective_usd": price * time_sec / 3600 if price and time_sec else None,
        "energy_per_period_kwh": power_w * period / 3.6e6 if power_w else None,
    }


def derived_summary_fields(
    resources: Mapping[str, Any], accelerator_type: str, tpu_power_w: Any = None,
    processor: str | None = None,
) -> dict[str, Any]:
    """Campos derivados de energia, tempo e emissões de uma tentativa.

    - ``avg_power_w`` = energia medida / tempo da tarefa (potência média efetiva, em W);
    - ``grid_intensity_gco2_per_kwh`` = emissões / energia (intensidade implícita da rede);
    - ``tpu_energy_kwh_est`` = ``tpu_power_w`` × tempo, só quando a tarefa rodou em TPU (``processor``,
      de ``executing_processor``; sem ele vale o acelerador do host). Tarefas de CPU em host TPU ficam
      como ``measured``. É um teto
      (TDP) e fica separado de ``energy_kwh``: o CodeCarbon não mede TPU e as duas não se somam;
    - ``energy_source`` = ``estimated_tdp`` quando há estimativa de TPU; senão ``measured`` se o
      CodeCarbon trouxe energia; ``None`` sem medição.
    Divisões sem energia ou tempo positivos ficam vazias em vez de 0.
    """
    energy_kwh = _positive_float(resources.get("energy_kwh"))
    time_sec = _positive_float(resources.get("task_time_sec"))
    emissions_kg = _positive_float(resources.get("emissions_kg_co2"))
    power_w = _positive_float(tpu_power_w)
    ran_on_tpu = (processor or accelerator_type) == "TPU"
    tpu_energy_kwh = power_w * time_sec / 3.6e6 if ran_on_tpu and power_w and time_sec else None
    energy_source: str | None
    if tpu_energy_kwh is not None:
        energy_source = "estimated_tdp"
    else:
        energy_source = "measured" if resources.get("energy_kwh") is not None else None
    return {
        "accelerator_type": accelerator_type,
        "energy_source": energy_source,
        "avg_power_w": energy_kwh * 3.6e6 / time_sec if energy_kwh and time_sec else None,
        "tpu_energy_kwh_est": tpu_energy_kwh,
        "grid_intensity_gco2_per_kwh": emissions_kg * 1000 / energy_kwh if emissions_kg and energy_kwh else None,
        "period_seconds": period_seconds(),
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "memory_scope": MEMORY_SCOPE,
    }


# Throughput por núcleo g^p_i (D3): taxa sustentada do processador que executou a tarefa.
THROUGHPUT_COLUMNS = (
    "throughput_processor", "throughput_gflops_per_core", "throughput_source", "throughput_precision",
)
THROUGHPUT_CPU_PRECISION = "fp64"  # o benchmark de CPU multiplica matrizes numpy em dupla precisão
# Origens de ``gflops_source`` que são medição; ``estimated`` e ``cpu_time_equivalent`` não servem de taxa.
_MEASURED_GFLOPS_SOURCES = frozenset({
    "profiled_full_step", "profiled_extrapolated", "profiled_proxy_full_step", "profiled_proxy_extrapolated",
})


# Atividades equivalentes a treino: rodam no acelerador do host mesmo sem ``gpu_count`` declarado.
_TRAINING_ACTIVITIES = frozenset({TaskActivity.ADAPTATION, TaskActivity.PRETRAINING})


def executing_processor(task_definition: Any, host_accelerator: str, gpu_model: Any = None) -> str:
    """Processador que de fato executou a tarefa: ``CPU``, ``GPU`` ou ``TPU``.

    Pelos requisitos declarados na definição (``tpu_cores`` / ``gpu_count``) e desde que o host tenha
    esse acelerador. Uma tarefa de treino (adaptação ou pré-treino) em host GPU com ``gpu_model``
    identificado conta como GPU mesmo sem ``gpu_count`` declarado: o grid só o declara quando o
    ambiente traz ``gpu``, e sem isso o treino na GPU era gravado como CPU. Ingestão e avaliação
    seguem na CPU. Sem definição (resultado legado), vale o acelerador do host.
    """
    if task_definition is None:
        return host_accelerator
    resources = getattr(task_definition, "resources", None)
    if host_accelerator == "TPU" and getattr(resources, "tpu_cores", 0) > 0:
        return "TPU"
    if host_accelerator == "GPU":
        trains_on_gpu = getattr(task_definition, "activity", None) in _TRAINING_ACTIVITIES and bool(
            str(gpu_model or "").strip()
        )
        if getattr(resources, "gpu_count", 0) > 0 or trains_on_gpu:
            return "GPU"
    return "CPU"


def throughput_summary_fields(
    resources: Mapping[str, Any], processor: str, units: Any, precision: Any,
) -> dict[str, Any]:
    """``g^p_i`` em GFLOP/s por núcleo do processador ``processor`` e a origem do valor (D3).

    - CPU: o benchmark sustentado da máquina (``measured_benchmark``, em fp64);
    - GPU/TPU: ``total_gflops / tempo da tarefa / nº de unidades`` (``measured_from_run``), só quando
      o ``total_gflops`` é perfilado. O tempo inclui o que a tarefa faz fora do acelerador (dados,
      compilação), então é a taxa efetiva, um piso do pico. ``estimated`` e ``cpu_time_equivalent``
      não são medição de taxa; ficam vazios, e ``vendor_peak`` não é registrado.
    """
    empty = {"throughput_processor": processor, "throughput_gflops_per_core": None,
             "throughput_source": None, "throughput_precision": None}
    if processor == "CPU":
        value = _positive_float(resources.get("cpu_gflops_per_core"))
        if value is None:
            return empty
        return {**empty, "throughput_gflops_per_core": value, "throughput_source": "measured_benchmark",
                "throughput_precision": THROUGHPUT_CPU_PRECISION}
    gflops = _positive_float(resources.get("total_gflops"))
    time_sec = _positive_float(resources.get("task_time_sec"))
    count = _positive_float(units)
    if resources.get("gflops_source") not in _MEASURED_GFLOPS_SOURCES or not (gflops and time_sec and count):
        return empty
    return {**empty, "throughput_gflops_per_core": gflops / time_sec / count,
            "throughput_source": "measured_from_run", "throughput_precision": precision or None}


GRID_PARAM_NAMES = (
    "learning_rate", "batch_size", "optimizer", "dropout",
    "seed", "environment", "num_epochs", "max_seq_length", "precision",
)
GRID_PARAM_COLUMNS = tuple(f"grid_{name}" for name in GRID_PARAM_NAMES)

_HOST_DEVICE_TYPE_CACHE: str | None = None


def _host_device_type() -> str:
    """Retorna o tipo de recurso detectado no host (CPU/GPU/TPU)."""
    global _HOST_DEVICE_TYPE_CACHE
    if _HOST_DEVICE_TYPE_CACHE is not None:
        return _HOST_DEVICE_TYPE_CACHE
    try:
        from utils.device import get_torch_device

        detected = str(get_torch_device().get("type", "")).upper()
        if detected in {"CPU", "GPU", "TPU"}:
            _HOST_DEVICE_TYPE_CACHE = detected
            return detected
    except Exception:
        logger.warning("Falha ao detectar o tipo de dispositivo do host.", exc_info=True)
    _HOST_DEVICE_TYPE_CACHE = "CPU"
    return _HOST_DEVICE_TYPE_CACHE


def _resolve_summary_device_type(requested: str) -> str:
    """Resolve o tipo do CSV de sumário conforme recurso priorizado na execução.

    Regras:
    - usa ``requested`` quando for ``CPU/GPU/TPU`` e compatível com o host;
    - em inconsistências, faz fallback para o device detectado no host.
    """
    requested_norm = str(requested).upper()
    host = _host_device_type()
    if requested_norm == "CPU":
        return "CPU"
    if requested_norm in {"GPU", "TPU"}:
        return requested_norm if requested_norm == host else host
    return host


def build_result_dict(
    *,
    experiment_id: str,
    json_filename: str,
    seed: int,
    status: str,
    date_exec: str,
    start_iso: str,
    end_iso: str,
    device_type: str,
    device_name: str,
    precision: str,
    parallel_workers: int,
    train_dataset_name: str,
    optimizer: str,
    learning_rate: float,
    avg_gflops_per_batch: float,
    batch_size: int,
    epoch: int,
    exec_time: float,
    energy_kwh: float | None,
    emissions_kg: float | None,
    cost_usd: float | None,
    avg_ram: float | None,
    peak_ram: float | None,
    total_gflops: float,
    eval_metrics: dict[str, Any],
    stdout: str,
    stderr: str,
    water_litter: float | None = None,
    tpu_check: Any = None,
    xla_world_size: int = 1,
    failure_stage: str | None = None,
    gflops_source: str | None = None,
) -> dict[str, Any]:
    """Constrói o dicionário padronizado de resultado de um experimento."""
    result: dict[str, Any] = {
        "experiment": {
            "id": experiment_id,
            "config_name": json_filename,
            "seed": seed,
            "status": status,
            "date": date_exec,
            "timestamp_start": start_iso,
            "timestamp_end": end_iso,
        },
        "environment": {
            "device_type": device_type,
            "device_name": device_name,
            "precision": precision,
        },
        "execution": {
            "parallel_workers": parallel_workers,
            "xla_world_size": xla_world_size,
            "train_dataset": train_dataset_name,
        },
        "hyperparameters": {
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "avg_gflops_per_batch": avg_gflops_per_batch,
            "batch_size": batch_size,
            "epoch": epoch,
        },
        "resources": {
            "train_time_sec": f"{exec_time:.2f}",
            "energy_kwh": energy_kwh,
            "emissions_kg_co2": emissions_kg,
            "cost_usd": cost_usd,
            "water_litter": water_litter,
            "avg_ram_mb": avg_ram,
            "peak_ram_mb": peak_ram,
            "total_gflops": total_gflops,
            "gflops_source": gflops_source,
        },
        "evaluation": eval_metrics if eval_metrics else None,
        "logs": {
            "stdout_tail": stdout[-1000:],
            "stderr_tail": stderr[-1000:],
            "failure_stage": failure_stage,
        },
    }

    # BL-08: inclui status de ativação do TPU quando disponível
    if tpu_check is not None:
        tpu_dict = (
            tpu_check.to_dict()
            if hasattr(tpu_check, "to_dict")
            else dict(tpu_check)
        )
        result["tpu_acceleration_check"] = tpu_dict
        if tpu_dict.get("warning"):
            result["warnings"] = result.get("warnings", []) + [tpu_dict["warning"]]

    return result


def write_json_result(result: dict[str, Any], json_filename: str) -> Path:
    """Escreve o dicionário de resultado em arquivo JSON."""
    json_path = METRICS_DIR / json_filename
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    return json_path


def write_workflow_run(workflow: ExperimentRun) -> Path:
    """Persiste o manifesto e cada tarefa de uma execução de workflow."""
    run_dir = METRICS_DIR / "workflow_runs" / workflow.experiment_run_id
    tasks_dir = run_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    manifest = workflow.to_dict()
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    for task in manifest["tasks"]:
        with open(tasks_dir / f"{task['task_id']}.json", "w", encoding="utf-8") as f:
            json.dump(task, f, indent=2)

    return run_dir


def append_workflow_csv_rows(
    workflow: ExperimentRun,
    *,
    device_type: str,
    definition: ExperimentDefinition | None = None,
    context: dict[str, Any] | None = None,
) -> Path:
    """Acrescenta uma linha por tentativa ao sumário CSV de experimentos."""
    safe_context = dict(context or {})
    safe_context.pop("environment", None)
    safe_context.pop("requested_environment", None)
    grid_params = safe_context.pop("grid_params", None)
    grid_params = grid_params if isinstance(grid_params, dict) else {}
    unknown = (set(safe_context) - set(CONTEXT_COLUMNS)) | {
        f"grid_params.{name}" for name in set(grid_params) - set(GRID_PARAM_NAMES)
    }
    if unknown:
        logger.warning("Contexto sem coluna no experiment_summary, ignorado: %s", sorted(unknown))
    context_values = {
        **{column: safe_context.get(column) for column in CONTEXT_COLUMNS},
        **{f"grid_{name}": grid_params.get(name) for name in GRID_PARAM_NAMES},
    }
    headers = [
        "experiment_run_id", "definition_name", "workflow_status",
        "task_id", "task_name", "task_type", "activity", "regime", "task_status",
        "attempt_id", "attempt_number", "attempt_status", "started_at", "completed_at",
        "task_time_sec", "avg_ram_mb", "peak_ram_mb", "vram_mb", "peak_vram_mb",
        "energy_kwh", "emissions_kg_co2", "cost_usd", "water_litter",
        "dataset_name", "dataset_size_mb", "dataset_tokens_per_document", "dataset_document_count",
        "dataset_chunk_count", "dataset_train_samples", "dataset_valid_samples",
        "dataset_test_samples",
        "total_gflops", 
        "gflops_source", "cpu_time_sec", "cpu_gflops_per_core",
        *CODECARBON_COLUMNS,
        *DERIVED_COLUMNS, *THROUGHPUT_COLUMNS, *PERIOD_COLUMNS, *COMM_COLUMNS,
        # "resources_json", "evaluation_json", "artifacts_json",
        "error_type", "root_error_type", "failure_stage", "error",
        "is_infra_error", "attempt_count", "is_final_attempt",
        *CONTEXT_COLUMNS, *GRID_PARAM_COLUMNS,
    ]
    definitions = {task.task_id: task for task in definition.tasks} if definition else {}
    dataset_summary = _extract_dataset_summary_from_workflow(workflow)
    accelerator_type = _resolve_summary_device_type(device_type)
    # Sem ambiente declarado na grade, o ambiente do experimento é o acelerador do host (GPU/TPU/CPU).
    context_values["grid_environment"] = context_values.get("grid_environment") or accelerator_type
    size_cache: dict[str, float | None] = {}
    workflow_artifact_paths = list(dict.fromkeys(
        path for task in workflow.tasks for attempt in task.attempts for path in artifact_paths(attempt.artifacts)
    ))
    workflow_comm_gb = comm_data_gb(
        dataset_summary.get("dataset_size_mb"), [total_size_mb(workflow_artifact_paths, size_cache)],
    )

    # Workers paralelos terminam quase juntos: sem o lock, dois processos veem o arquivo inexistente e
    # ambos gravam o cabeçalho, que vira uma linha de dados no meio do CSV.
    from filelock import FileLock

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    lock_name = f".experiment_summary_{snapshot_id(accelerator_type)}.lock"
    with FileLock(str(METRICS_DIR / lock_name), timeout=_EMISSIONS_LOCK_TIMEOUT_SEC):
        csv_path = _workflow_summary_csv_path(device_type, headers)
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with open(csv_path, "a", newline="", encoding="utf-8") as file:
            _write_summary_rows(file, headers, write_header, workflow, definitions, accelerator_type,
                                context_values, grid_params, dataset_summary, workflow_comm_gb, size_cache)
    return csv_path


def _write_summary_rows(
    file: Any, headers: list[str], write_header: bool, workflow: ExperimentRun,
    definitions: Mapping[str, Any], accelerator_type: str, context_values: Mapping[str, Any],
    grid_params: Mapping[str, Any], dataset_summary: Mapping[str, Any], workflow_comm_gb: float | None,
    size_cache: dict[str, float | None],
) -> None:
    """Grava as linhas (e o cabeçalho, se novo) do workflow em ``file``; chamada com o lock tomado."""
    writer = csv.DictWriter(file, fieldnames=headers)
    if write_header:
        writer.writeheader()
    for task in workflow.tasks:
        task_definition = definitions.get(task.task_id)
        attempt_count = len(task.attempts)
        processor = executing_processor(task_definition, accelerator_type, context_values.get("gpu_model"))
        processor_units = context_values.get("tpu_count" if processor == "TPU" else "gpu_count")
        for attempt in task.attempts:
            metrics = attempt.metrics if isinstance(attempt.metrics, dict) else {}
            resources = metrics.get("resources", {})
            resources = resources if isinstance(resources, dict) else {}
            derived = derived_summary_fields(
                resources, accelerator_type, context_values.get("tpu_power_w"), processor,
            )
            writer.writerow({
                "experiment_run_id": workflow.experiment_run_id,
                "definition_name": workflow.definition_name,
                "workflow_status": workflow.status,
                "task_id": task.task_id,
                "task_name": task.name,
                "task_type": task.task_type,
                "activity": task_definition.activity.value if task_definition else None,
                "regime": task_definition.regime.value if task_definition else None,
                "task_status": task.status.value,
                "attempt_id": attempt.attempt_id,
                "attempt_number": attempt.attempt_number,
                "attempt_status": attempt.status.value,
                "started_at": attempt.started_at,
                "completed_at": attempt.completed_at,
                "task_time_sec": resources.get("task_time_sec"),
                "avg_ram_mb": resources.get("avg_ram_mb"),
                "peak_ram_mb": resources.get("peak_ram_mb"),
                "vram_mb": resources.get("vram_mb"),
                "peak_vram_mb": resources.get("peak_vram_mb"),
                "energy_kwh": resources.get("energy_kwh"),
                "emissions_kg_co2": resources.get("emissions_kg_co2"),
                "water_litter": resources.get("water_litter"),
                "cost_usd": resources.get("cost_usd"),
                "dataset_name": dataset_summary.get("dataset_name"),
                "dataset_size_mb": dataset_summary.get("dataset_size_mb"),
                "dataset_tokens_per_document": dataset_summary.get("dataset_tokens_per_document"),
                "dataset_document_count": dataset_summary.get("dataset_document_count"),
                "dataset_chunk_count": dataset_summary.get("dataset_chunk_count"),
                "dataset_train_samples": dataset_summary.get("dataset_train_samples"),
                "dataset_valid_samples": dataset_summary.get("dataset_valid_samples"),
                "dataset_test_samples": dataset_summary.get("dataset_test_samples"),
                "total_gflops": resources.get("total_gflops"),
                "gflops_source": resources.get("gflops_source"),
                "cpu_time_sec": resources.get("cpu_time_sec"),
                "cpu_gflops_per_core": resources.get("cpu_gflops_per_core"),
                **{column: resources.get(column) for column in CODECARBON_COLUMNS},
                **derived,
                "artifact_size_mb": total_size_mb(artifact_paths(attempt.artifacts), size_cache),
                "comm_data_gb": workflow_comm_gb,
                **throughput_summary_fields(
                    resources, processor, processor_units, grid_params.get("precision"),
                ),
                **period_summary_fields(
                    resources, derived["avg_power_w"], context_values.get("price_usd_per_hour"),
                    context_values.get("tpu_power_w"), processor, derived["period_seconds"],
                ),
                # "resources_json": json.dumps(resources, ensure_ascii=False, sort_keys=True),
                # "evaluation_json": json.dumps(metrics.get("evaluation", {}), ensure_ascii=False, sort_keys=True),
                # "artifacts_json": json.dumps(attempt.artifacts, ensure_ascii=False, sort_keys=True),
                "error_type": attempt.error_type,
                "root_error_type": attempt.root_error_type,
                "failure_stage": attempt.failure_stage,
                "error": attempt.error,
                "is_infra_error": attempt.error_type == "InfraError" if attempt.error_type else False,
                "attempt_count": attempt_count,
                "is_final_attempt": attempt.attempt_number == attempt_count,
                **context_values,
            })


def legacy_result_context(result: dict[str, Any]) -> dict[str, Any]:
    """Contexto do sumário a partir do dicionário de resultado legado (``build_result_dict``)."""
    hyperparameters = result.get("hyperparameters", {})
    params = {
        "optimizer": hyperparameters.get("optimizer"),
        "learning_rate": hyperparameters.get("learning_rate"),
        "batch_size": hyperparameters.get("batch_size"),
        "num_epochs": hyperparameters.get("epoch"),
        "seed": result.get("experiment", {}).get("seed"),
    }
    machine = {**cloud_identity(), **hardware_info()}
    return {
        **machine,
        **resolve_price(machine),
        **tpu_power_profile(machine),
        "parallel_workers": result.get("execution", {}).get("parallel_workers"),
        "grid_params": {name: value for name, value in params.items() if value is not None},
    }


def _dataset_name(dataset: Mapping[str, Any]) -> str | None:
    """Identidade do dataset (``dataset_id[/dataset_config]``), distinta do ``definition_name`` do grid.

    Vem dos metadados da ingestão; sem eles, deriva da URI (``hf://datasets/<id>`` ou ``data/<id>.json``).
    """
    name = str(dataset.get("dataset_id") or "").strip()
    if not name:
        uri = str(dataset.get("uri") or "").strip()
        name = uri.removeprefix("hf://datasets/")
        if name == uri and uri.startswith("data/") and uri.endswith(".json"):
            name = uri[len("data/"):-len(".json")]
    if not name:
        return None
    config = str(dataset.get("dataset_config") or "").strip()
    return f"{name}/{config}" if config else name


def _extract_dataset_summary_from_workflow(workflow: ExperimentRun) -> dict[str, Any]:
    """Extrai estatísticas do dataset a partir da tarefa de ingestão do workflow."""
    defaults: dict[str, Any] = {
        "dataset_name": None,
        "dataset_size_mb": None,
        "dataset_tokens_per_document": None,
        "dataset_document_count": None,
        "dataset_chunk_count": None,
        "dataset_train_samples": None,
        "dataset_valid_samples": None,
        "dataset_test_samples": None,
    }
    ingest_candidates = [
        task
        for task in workflow.tasks
        if task.task_id in {"ingest_dataset", "ingest_data", "ingest"}
    ]
    if not ingest_candidates:
        return defaults

    for task in ingest_candidates:
        for attempt in task.attempts:
            metrics = attempt.metrics if isinstance(attempt.metrics, dict) else {}
            dataset = metrics.get("dataset") if isinstance(metrics, dict) else None
            if not isinstance(dataset, dict):
                continue
            summary = dict(defaults)
            summary["dataset_name"] = _dataset_name(dataset)
            summary["dataset_size_mb"] = dataset.get("dataset_size_mb")
            summary["dataset_tokens_per_document"] = dataset.get("tokens_per_document")
            summary["dataset_document_count"] = dataset.get("document_count")
            summary["dataset_chunk_count"] = dataset.get("chunk_count")
            summary["dataset_train_samples"] = dataset.get("train_samples")
            summary["dataset_valid_samples"] = dataset.get("valid_samples")
            summary["dataset_test_samples"] = dataset.get("test_samples")
            return summary
    return defaults


def snapshot_id(device_type: str, day: str | None = None) -> str:
    """Identificador do snapshot, ``<YYYYMMDD>_<TIPO>`` (ex.: ``20261203_TPU``), a data primeiro (D9).

    Os arquivos são ``<tipo>_<snapshot_id>.csv``; com a data antes da classe de hardware, a ordem
    alfabética dos nomes é a ordem cronológica.
    """
    return f"{day or datetime.now().astimezone().strftime('%Y%m%d')}_{device_type}"


def _workflow_summary_csv_path(device_type: str, headers: list[str]) -> Path:
    """Arquivo do dia; se o cabeçalho existente for outro, usa um arquivo próprio do esquema."""
    device_type = _resolve_summary_device_type(device_type)
    return _schema_csv_path(METRICS_DIR, f"experiment_summary_{snapshot_id(device_type)}", headers)


def _schema_csv_path(directory: Path, stem: str, headers: list[str]) -> Path:
    """``<stem>.csv`` ou, se o cabeçalho existente diferir, ``<stem>_schema-<hash>.csv``.

    Anexar a um CSV com cabeçalho diferente desalinharia as colunas sem erro.
    """
    csv_path = directory / f"{stem}.csv"
    if _csv_header(csv_path) in (None, headers):
        return csv_path
    schema = hashlib.sha1(",".join(headers).encode("utf-8")).hexdigest()[:8]
    return directory / f"{stem}_schema-{schema}.csv"


def append_emissions_row(
    values: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    device_type: str = "",
) -> Path:
    """Acrescenta a linha padrão do CodeCarbon ao ``emissions_<DATA>_<DEVICE>.csv`` do dia.

    ``experiment_id`` leva o ``attempt_id`` do workflow, a chave de junção com o
    ``experiment_summary``. A gravação é serializada entre processos porque o
    CodeCarbon não trava o arquivo e workers paralelos perderiam linhas.
    """
    from filelock import FileLock

    directory = output_dir or METRICS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    headers = list(values)
    stem = f"emissions_{snapshot_id(_resolve_summary_device_type(device_type))}"
    with FileLock(str(directory / f".{stem}.lock"), timeout=_EMISSIONS_LOCK_TIMEOUT_SEC):
        csv_path = _schema_csv_path(directory, stem, headers)
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=headers)
            if write_header:
                writer.writeheader()
            writer.writerow(values)
    return csv_path


def _csv_header(path: Path) -> list[str] | None:
    """Cabeçalho do CSV, ou ``None`` se o arquivo ainda não existe."""
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as file:
        return next(csv.reader(file), [])


def load_workflow_run(run_dir: Path) -> ExperimentRun:
    """Carrega um manifesto persistido para retomada seletiva do workflow."""
    with open(run_dir / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    tasks = [
        TaskRun(
            task_id=task["task_id"],
            name=task["name"],
            task_type=task["task_type"],
            status=TaskStatus(task["status"]),
            attempts=[
                TaskExecutionAttempt(
                    attempt_id=attempt["attempt_id"],
                    attempt_number=attempt["attempt_number"],
                    status=TaskStatus(attempt["status"]),
                    started_at=attempt.get("started_at"),
                    completed_at=attempt.get("completed_at"),
                    metrics=attempt.get("metrics", {}),
                    artifacts=attempt.get("artifacts", {}),
                    error=attempt.get("error"),
                    error_type=attempt.get("error_type"),
                )
                for attempt in task.get("attempts", [])
            ],
            config=task.get("config", {}),
            input_signatures=task.get("input_signatures", {}),
        )
        for task in manifest["tasks"]
    ]
    return ExperimentRun(
        experiment_run_id=manifest["experiment_run_id"],
        definition_name=manifest["definition_name"],
        status=manifest["status"],
        tasks=tasks,
        schema_version=manifest.get("schema_version", "1.0"),
    )


def append_csv_row(
    *,
    experiment_id: str,
    json_filename: str,
    seed: int,
    device_type: str,
    parallel_workers: int,
    train_dataset_name: str,
    optimizer: str,
    learning_rate: float,
    batch_size: int,
    epoch: int,
    exec_time: float,
    energy_kwh: float | None,
    emissions_kg: float | None,
    cost_usd: float | None,
    avg_ram: float | None,
    peak_ram: float | None,
    avg_gflops_per_batch: float,
    total_gflops: float,
    status: str,
    end_iso: str,
    eval_metrics: dict[str, Any],
    start_iso: str | None = None,
    water_litter: float | None = None,
) -> Path:
    """Acrescenta ao sumário uma linha no mesmo esquema de ``append_workflow_csv_rows``.

    O experimento legado entra como workflow de uma tarefa implícita
    (:func:`legacy_task_run`), igual ao caminho de ``experiment.runner``.
    """
    result = {
        "experiment": {
            "id": experiment_id,
            "config_name": json_filename,
            "seed": seed,
            "status": status,
            "timestamp_start": start_iso,
            "timestamp_end": end_iso,
        },
        "execution": {"parallel_workers": parallel_workers, "train_dataset": train_dataset_name},
        "hyperparameters": {
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "avg_gflops_per_batch": avg_gflops_per_batch,
            "batch_size": batch_size,
            "epoch": epoch,
        },
        "resources": {
            "train_time_sec": f"{exec_time:.2f}",
            "energy_kwh": energy_kwh,
            "emissions_kg_co2": emissions_kg,
            "water_litter": water_litter,
            "cost_usd": cost_usd,
            "avg_ram_mb": avg_ram,
            "peak_ram_mb": peak_ram,
            "total_gflops": total_gflops,
        },
        "evaluation": eval_metrics or None,
    }
    return append_workflow_csv_rows(
        legacy_task_run(result), device_type=device_type, context=legacy_result_context(result),
    )
