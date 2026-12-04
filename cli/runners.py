"""
Funções de execução (runners) do CLI
======================================

Funções que orquestram a execução de experimentos únicos, grid search
e análise Skyband. Também inclui helpers de validação, parsing de SLA
e overrides de dataset.

Autor: Gustavo Alexandre
"""

import json
import logging
import os
import sys
from pathlib import Path

from gridsearch.core import GRID_OUTPUT_DIR, run_grid_search
from gridsearch.skyband import (
    DEFAULT_METRICS,
    compare_skyband_vs_ranking,
    skyband_report,
)

from .constants import DEFAULT_SLA_PROFILES, DEFAULT_TRAIN_DATASET

logger = logging.getLogger(__name__)


def _print_console_safe(text: str = "") -> None:
    """Imprime texto no console sem quebrar em encodings restritos (ex.: cp1252)."""
    try:
        print(text)
    except UnicodeEncodeError:
        stream = sys.stdout
        encoding = getattr(stream, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe_text)


def _write_snapshot_artifacts() -> None:
    """Gera o catálogo de recursos (D1), os requisitos do usuário (D7) e o manifesto (D9) do dia.

    Falhar aqui não derruba o grid: tudo se regenera depois com
    ``python -m experiment.resource_catalog <summary>``, ``python -m experiment.user_requirements <dir>``
    e ``python -m experiment.manifest <dir>``.
    """
    try:
        from datetime import datetime

        from experiment.helpers import METRICS_DIR
        from experiment.manifest import write_manifests
        from experiment.resource_catalog import write_resource_catalog
        from experiment.user_requirements import write_requirements

        today = datetime.now().astimezone().strftime("%Y%m%d")
        for summary in sorted(METRICS_DIR.glob(f"experiment_summary_{today}_*.csv")):
            write_resource_catalog(summary)
        write_requirements(METRICS_DIR, today)
        write_manifests(METRICS_DIR, today)  # por último: o manifesto lista os demais arquivos
    except Exception as exc:  # noqa: BLE001
        logger.warning("Catálogo, requisitos e manifesto não gerados: %s", exc)


def ensure_gcp_catalog_collection(grid_config_path: str) -> None:
    """Dispara coleta de catálogo GCP/Colab sem bloquear execução principal.

    A coleta é melhor-esforço: falhas geram warning e não interrompem single/grid.
    """
    from scripts.collect_gcp_catalog import collect_gcp_catalog
    from utils.device import get_torch_device

    device_type = get_torch_device().get("type", "CPU")
    if device_type not in {"CPU", "GPU", "TPU"}:
        device_type = "CPU"

    try:
        result = collect_gcp_catalog(
            grid_config=grid_config_path,
            device_type=device_type,
            fetch_gcp_api=True,
            gcloud_fallback=True,
            strict_no_gcp=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Coleta automática de catálogo GCP/Colab falhou (não bloqueante): %s", exc)
        return

    if result.get("collected"):
        logger.info(
            "Coleta automática de catálogo GCP/Colab concluída: resources=%s communication=%s",
            result.get("resource_path"),
            result.get("communication_path"),
        )


def _resolve_model_id_for_prewarm(base_config_path: str) -> str:
    """Resolve o identificador/caminho do backbone BERT definido no config."""
    from experiment.helpers import load_config

    cfg = load_config(base_config_path)
    return cfg.get("model", "bert_path", fallback="bert-base-uncased")


def _prewarm_huggingface_assets(model_id_or_path: str) -> None:
    """Pré-carrega tokenizer/modelo no cache local do projeto.

    Isso reduz corrida entre workers no primeiro acesso e evita chamadas de rede
    durante a inicialização de cada tentativa quando o modo offline estiver ativo.
    """
    from transformers import AutoModel, AutoTokenizer

    from utils.paths import PathManager

    logger.info("Prewarm Hugging Face: carregando '%s' no cache local...", model_id_or_path)
    AutoTokenizer.from_pretrained(
        model_id_or_path,
        cache_dir=str(PathManager.HF_HUB_CACHE_DIR),
    )
    AutoModel.from_pretrained(
        model_id_or_path,
        cache_dir=str(PathManager.HF_HUB_CACHE_DIR),
    )


def _prewarm_huggingface_dataset(
    dataset_id: str,
    dataset_config: str | None = None,
    splits: tuple[str, ...] = ("train", "validation", "test"),
) -> None:
    """Pré-carrega todos os splits do dataset HF no cache local antes do modo offline.

    Deve ser chamada ANTES de _enable_hf_offline_mode(). Sem isso, os workers
    falham instantaneamente em T0 (ingest_dataset) ao tentar chamar load_dataset
    com HF_HUB_OFFLINE=1 sem cache local disponível.
    """
    from datasets import load_dataset

    from utils.paths import PathManager

    cache_dir = str(PathManager.HF_HUB_CACHE_DIR)
    label = f"{dataset_id}" + (f"/{dataset_config}" if dataset_config else "")
    logger.info("Prewarm dataset HF: carregando '%s' no cache local...", label)
    for split in splits:
        kwargs: dict = {"split": split, "cache_dir": cache_dir}
        if dataset_config:
            kwargs["name"] = dataset_config
        try:
            load_dataset(dataset_id, **kwargs)
            logger.info("  split '%s' cacheado.", split)
        except Exception as exc:  # noqa: BLE001
            logger.warning("  split '%s' indisponível (ignorado): %s", split, exc)


def _enable_hf_offline_mode() -> None:
    """Força execução offline para chamadas da Hugging Face Hub."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    logger.info("HF_HUB_OFFLINE=1 ativado para execução do grid.")


def prewarm_huggingface(
    base_config_path: str,
    dataset_overrides: dict[str, str] | None = None,
    *,
    strict: bool = True,
) -> None:
    """Carrega modelo e dataset HF no cache antes da janela medida pela telemetria.

    Com ``strict=False`` uma falha vira aviso: o download passa a entrar no tempo
    e na energia de ``ingest_dataset``/``adapt_model``, mas a execução não aborta.
    """
    try:
        _prewarm_huggingface_assets(_resolve_model_id_for_prewarm(base_config_path))
        if dataset_overrides and dataset_overrides.get("hf_dataset_source") == "hub":
            _prewarm_huggingface_dataset(
                dataset_id=dataset_overrides.get("hf_dataset_id", ""),
                dataset_config=dataset_overrides.get("hf_dataset_config"),
            )
    except Exception as exc:
        if strict:
            raise
        logger.warning("Prewarm Hugging Face falhou; downloads podem entrar na medição: %s", exc)


def validate_paths(config_path: str, grid_config_path: str | None = None) -> bool:
    """
    Valida se os caminhos de configuração existem.

    Args:
        config_path: Caminho do arquivo de configuração base
        grid_config_path: Caminho do arquivo de grid config (opcional)

    Returns:
        True se todos os arquivos existem, False caso contrário
    """
    config_file = Path(config_path)
    if not config_file.exists():
        logger.error(f"Arquivo de configuração não encontrado: {config_path}")
        return False

    if grid_config_path:
        grid_file = Path(grid_config_path)
        if not grid_file.exists():
            logger.error(f"Arquivo de grid config não encontrado: {grid_config_path}")
            return False

    return True


def single_run_context(config_path: str) -> dict:
    """Contexto do ``experiment_summary`` de uma execução single, no formato do grid.

    Os hiperparâmetros vêm do próprio config, pelo mesmo ``param_mapping.json`` do grid.
    """
    from experiment.helpers import execution_context
    from gridsearch.grid import read_config_hyperparameters

    return {
        **execution_context(),
        "parallel_workers": 1,
        "grid_params": read_config_hyperparameters(config_path),
    }


def run_single_experiment(
    config_path: str,
    train_dataset: str = DEFAULT_TRAIN_DATASET,
    dataset_overrides: dict[str, str] | None = None,
    gpu_list: list[int] | None = None,
    tpu_cores: int = 1,
    precision: str | None = None,
):
    """Executa uma combinação única pelo template workflow T0 -> T2 -> T5."""
    from experiment.helpers import load_config
    from experiment.persistence import append_workflow_csv_rows, write_workflow_run
    from experiment.task_executor import SequentialWorkflowExecutor
    from experiment.task_telemetry import TaskTelemetryCollector
    from experiment.workflow import ResourceRequirements
    from experiment.workflow_templates import (
        LauncherWorkflowConfig,
        build_launcher_task_functions,
        build_launcher_workflow,
    )
    from utils.device import get_torch_device

    if not validate_paths(config_path):
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {config_path}")
    prewarm_huggingface(config_path, strict=False)
    config = LauncherWorkflowConfig(
        name=f"single-{train_dataset}",
        config_path=config_path,
        train_dataset=train_dataset,
        resources=ResourceRequirements(gpu_count=len(gpu_list or []), coupling_degree=0.9 if gpu_list else 0.0),
    )
    monitoring = load_config(config_path).getboolean("monitoring", "enable_monitoring", fallback=False)
    definition = build_launcher_workflow(config)
    workflow = SequentialWorkflowExecutor(
        build_launcher_task_functions(
            config,
            gpu_list=gpu_list,
            environment_overrides={"precision": precision} if precision else None,
            tpu_cores=tpu_cores,
        ),
        telemetry=TaskTelemetryCollector(enable_emissions=monitoring),
    ).execute(definition)
    run_dir = write_workflow_run(workflow)
    append_workflow_csv_rows(
        workflow,
        device_type=get_torch_device()["type"],
        definition=definition,
        context=single_run_context(config_path),
    )
    if workflow.status != "success":
        raise RuntimeError(f"Workflow single falhou. Manifesto: {run_dir}")
    return workflow


def _build_dataset_overrides(args) -> dict[str, str] | None:
    """Constrói o dict de overrides de [data] a partir dos args CLI HF.

    Retorna ``None`` se nenhum argumento HF foi informado.
    """
    if not args.dataset_source:
        return None

    overrides: dict[str, str] = {
        "hf_dataset_source": args.dataset_source,
        "train_dataset_type": "HuggingFace",
        "valid_dataset_type": "HuggingFace",
        "test_dataset_type": "HuggingFace",
    }
    if args.dataset_id:
        overrides["hf_dataset_id"] = args.dataset_id
    if args.dataset_config:
        overrides["hf_dataset_config"] = args.dataset_config

    return overrides


def _parse_sla_constraints(constraint_list: list[str] | None) -> dict[str, float]:
    """
    Converte a lista de strings "metrica=valor" em dicionário de constraints.

    Exemplo::

        _parse_sla_constraints(["cost_usd=5.0", "train_time_sec=7200"])
        # → {"cost_usd": 5.0, "train_time_sec": 7200.0}
    """
    if not constraint_list:
        return {}
    constraints = {}
    for item in constraint_list:
        if "=" not in item:
            raise ValueError(
                f"Formato inválido para --sla-constraint: '{item}'. "
                "Use 'metrica=valor' (ex: cost_usd=5.0)"
            )
        key, val = item.split("=", 1)
        try:
            constraints[key.strip()] = float(val.strip())
        except ValueError:
            raise ValueError(
                f"Valor não numérico em --sla-constraint: '{item}'. "
                f"Esperado float, recebido: '{val}'"
            )
    return constraints


def _load_sla_profile(profile_name: str) -> dict[str, float]:
    """
    Carrega um perfil de SLA do arquivo de perfis padrão.

    Returns:
        Dicionário do perfil solicitado.

    Raises:
        ValueError: quando o perfil não existe.
        FileNotFoundError: quando o arquivo de perfis não existe.
    """
    profiles_path = Path(DEFAULT_SLA_PROFILES)
    if not profiles_path.exists():
        raise FileNotFoundError(f"Arquivo de perfis SLA não encontrado: {profiles_path}")

    with open(profiles_path, encoding="utf-8") as f:
        sla_cfg = json.load(f)

    profiles = sla_cfg.get("profiles", {})
    if profile_name not in profiles:
        available = list(profiles.keys())
        raise ValueError(
            f"Perfil '{profile_name}' não encontrado. Disponíveis: {available}"
        )

    return profiles[profile_name]


def run_skyband_analysis(
    k: int = 1,
    sla_constraints: dict[str, float] | None = None,
    sla_profile_name: str | None = None,
    metrics: list[str] | None = None,
    compare: bool = False,
    state_file: str | None = None,
    require_state: bool = True,
) -> None:
    """
    Carrega resultados do estado do grid search e executa análise Skyband.

    Args:
        k:                Ordem do Skyband (padrão 1 = frente de Pareto).
        sla_constraints:  Dicionário {metrica: valor_max} já processado.
        sla_profile_name: Nome de perfil em ``sla_profiles.json``.
        metrics:          Lista de métricas para dominância.
        compare:          Se True, imprime comparação Skyband vs ranking escalar.
        state_file:       Caminho direto ao JSON de estado.
        require_state:    Quando ``True`` (padrão), encerra o processo com erro
                          se nenhum estado de grid search for encontrado.
                          Quando ``False``, registra aviso e retorna sem análise
                          (comportamento adequado para ``--mode single``, que não
                          gera arquivo de estado).
    """
    # ── Localiza o arquivo de estado ────────────────────────────────────────
    if state_file:
        sf = Path(state_file)
    else:
        candidates = sorted(GRID_OUTPUT_DIR.glob("grid_search_state_*.json"), reverse=True)
        if not candidates:
            if require_state:
                logger.error(
                    "Nenhum arquivo de estado encontrado em: %s", GRID_OUTPUT_DIR
                )
                sys.exit(1)
            else:
                logger.info(
                    "Análise Skyband ignorada: nenhum estado de grid search em '%s'. "
                    "Execute '--mode grid' primeiro para gerar o estado, ou use "
                    "'--no-skyband' para suprimir este aviso.",
                    GRID_OUTPUT_DIR,
                )
                return
        sf = candidates[0]

    if not sf.exists():
        if require_state:
            logger.error("Arquivo de estado não encontrado: %s", sf)
            sys.exit(1)
        else:
            logger.warning("Arquivo de estado não encontrado: %s — Skyband ignorado.", sf)
            return

    logger.info("Carregando estado de: %s", sf)
    with open(sf, encoding="utf-8") as f:
        state = json.load(f)

    # ── Normaliza campos numéricos (JSON pode armazenar como string) ─────────
    def _norm(r: dict) -> dict:
        for key, val in r.get("resources", {}).items():
            if val is not None:
                try:
                    r["resources"][key] = float(val)
                except (TypeError, ValueError):
                    pass
        return r

    results = [_norm(r) for r in state.get("results", [])]
    success = [r for r in results if r.get("status") == "success"]
    logger.info("%d resultados carregados (%d bem-sucedidos)", len(results), len(success))

    if not success:
        if require_state:
            logger.error("Nenhum experimento com status=success encontrado.")
            sys.exit(1)
        logger.info(
            "Análise Skyband ignorada: estado carregado sem resultados com status=success. "
            "Isso é esperado quando a execução atual não é um grid search completo."
        )
        return

    # ── Carrega perfil de SLA (sobrescreve constraints/k/metrics se fornecido) ─
    if sla_profile_name:
        try:
            profile = _load_sla_profile(sla_profile_name)
        except (FileNotFoundError, ValueError) as exc:
            logger.error(str(exc))
            sys.exit(1)

        sla_constraints = {m: v for m, v in profile["constraints"].items() if v is not None} # type: ignore
        k = profile["skyband_k"] # type: ignore
        metrics = profile["metrics"] # type: ignore
        logger.info(
            "Perfil SLA '%s' carregado: k=%d, metrics=%s, constraints=%s",
            sla_profile_name, k, metrics, sla_constraints,
        )

    effective_metrics = metrics or DEFAULT_METRICS

    # ── Relatório principal ──────────────────────────────────────────────────
    _print_console_safe()
    report = skyband_report(
        success,
        k=k,
        sla_constraints=sla_constraints or None,
        metrics=effective_metrics,
    )
    _print_console_safe(report)

    # ── Comparação opcional Skyband vs Ranking Escalar ───────────────────────
    if compare:
        print()
        cmp = compare_skyband_vs_ranking(
            success,
            sla=sla_constraints or None,
            metrics=effective_metrics,
            k=k,
        )
        print("=" * 72)
        print("SKYBAND vs RANKING ESCALAR")
        print("=" * 72)
        print(f"  k                  : {cmp['k']}")
        print(f"  Jaccard similarity : {cmp['jaccard_similarity']:.3f}")
        print(f"  Somente no Skyband : {cmp['only_in_skyband']}")
        print(f"  Somente no Escalar : {cmp['only_in_scalar']}")
        print(f"  Interseção         : {cmp['intersection']}")
        print()
        print("  Skyband (preserva estrutura de dominância):")
        for r in cmp["skyband"]:
            p = r["grid_params"]
            rs = r["resources"]
            vals = "  ".join(
                f"{m}={rs.get(m, float('inf')):.4g}" for m in effective_metrics[:3]
            )
            print(
                f"    rank={r['skyband_rank']} dom={r['domination_count']}  "
                f"{p.get('optimizer','?'):<10}  {vals}"
            )
        print()
        print("  Ranking Escalar (score ponderado min-max):")
        for i, r in enumerate(cmp["scalar_top"]):
            p = r["grid_params"]
            rs = r["resources"]
            vals = "  ".join(
                f"{m}={rs.get(m, float('inf')):.4g}" for m in effective_metrics[:3]
            )
            print(f"    [{i + 1}] {p.get('optimizer','?'):<10}  {vals}")
        print("=" * 72)


def run_grid_search_experiments(
    base_config_path: str,
    grid_config_path: str,
    parallel: int = 1,
    resume: bool = False,
    sla_profile_name: None | str = None,
    sla_constraints: dict[str, float] | None = None,
    train_dataset: str = DEFAULT_TRAIN_DATASET,
    dataset_overrides: dict[str, str] | None = None,
    gpu_ids: list[int] | None = None,
    tpu_cores: int = 1,
    precision: str | None = None,
    collect_resource_catalog: bool = True,
):
    """
    Executa grid search de hiperparâmetros.

    Args:
        base_config_path: Caminho do arquivo de configuração base
        grid_config_path: Caminho do arquivo JSON com grade de hiperparâmetros
        parallel: Número de processos paralelos
        resume: Se True, retoma execução anterior
        sla_profile_name: Nome do perfil de SLA.
        sla_constraints: Constraints SLA manuais para pré-filtro.
        train_dataset: Nome do arquivo de treino sem extensão.
        dataset_overrides: Chaves da seção ``[data]`` a sobrescrever.
        gpu_ids: IDs das GPUs para distribuição round-robin (None = auto).
        precision: Precisão que sobrescreve ``[environment] precision``.
        collect_resource_catalog: Controla a etapa explícita de coleta de baseline
            por host antes dos experimentos (``resource_catalog_*.json``).
    """
    from .sla_summary import _emit_sla_execution_summary, _load_latest_grid_state

    logger.info("=" * 70)
    logger.info("MODO: Grid Search")
    logger.info(f"Configuração base: {base_config_path}")
    logger.info(f"Grid config: {grid_config_path}")
    logger.info(f"Execução: {'Paralela (' + str(parallel) + ' workers)' if parallel > 1 else 'Sequencial'}")
    if dataset_overrides:
        logger.info(f"Dataset HF overrides: {dataset_overrides}")
    else:
        logger.info(f"Dataset de treino: {train_dataset}.json")
    logger.info("=" * 70)

    if not validate_paths(base_config_path, grid_config_path):
        sys.exit(1)
    if tpu_cores > 1 and parallel > 1:
        raise ValueError("TPU multicore requer --parallel 1 para evitar spawn aninhado.")

    prewarm_huggingface(base_config_path, dataset_overrides)
    _enable_hf_offline_mode()

    # Carrega configuração da grade
    with open(grid_config_path, 'r', encoding='utf-8') as f:
        grid_config = json.load(f)

    execution_sla_constraints = dict(sla_constraints or {})
    if sla_profile_name:
        try:
            profile = _load_sla_profile(sla_profile_name)
        except (FileNotFoundError, ValueError) as exc:
            logger.error(str(exc))
            sys.exit(1)

        execution_sla_constraints = {
            metric: value
            for metric, value in profile.get("constraints", {}).items() # type: ignore
            if value is not None
        }
        logger.info(
            "Pré-filtro SLA de execução ativo via perfil '%s': constraints=%s",
            sla_profile_name,
            execution_sla_constraints,
        )
    elif execution_sla_constraints:
        logger.info(
            "Pré-filtro SLA de execução ativo via --sla-constraint: constraints=%s",
            execution_sla_constraints,
        )

    # Extrai custo horário por ambiente (fórmula PSLA4ML: cost_usd = t/3600 × rate)
    # Presente em grid_search_multienv.json → environments.details.*.cost_per_hour_usd
    env_cost_registry: dict[str, float] = {
        name: float(details.get("cost_per_hour_usd", 0.0))
        for name, details in (
            grid_config.get("environments", {}).get("details", {}).items()
        )
        if isinstance(details, dict) and details.get("cost_per_hour_usd") is not None
    }
    if env_cost_registry:
        logger.info(
            "Custo horário por ambiente carregado (fórmula PSLA4ML): %s",
            env_cost_registry,
        )

    # Executa grid search
    results = run_grid_search(
        base_config_path=base_config_path,
        grid_config=grid_config,
        resume=resume,
        parallel=parallel,
        gpu_ids=gpu_ids,
        execution_sla_constraints=execution_sla_constraints or None,
        train_dataset=train_dataset,
        dataset_overrides=dataset_overrides,
        env_cost_registry=env_cost_registry or None,
        tpu_cores=tpu_cores,
        environment_overrides={"precision": precision} if precision else None,
        collect_resource_catalog=collect_resource_catalog,
    ) # type: ignore

    logger.info("Grid search concluído com sucesso!")
    logger.info(f"Total de experimentos executados: {len(results)}")
    _write_snapshot_artifacts()

    # Exibe resumo SLA pré-execução (impresso + log) para auditoria final.
    state = _load_latest_grid_state()
    sla_prefilter = state.get("sla_prefilter") if state else None
    state_results = state.get("results", []) if state else []
    _emit_sla_execution_summary(
        sla_prefilter=sla_prefilter,
        sla_profile_name=sla_profile_name,
        results=state_results,
    )
