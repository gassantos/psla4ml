"""
Helpers de execução de experimentos
====================================

Funções utilitárias, constantes e classes auxiliares usadas pelo
motor de execução de experimentos.

Autor: Gustavo Alexandre
"""

import configparser
import logging
import os
import platform
import re
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime
from functools import lru_cache
from typing import Any

import psutil

from utils.paths import PathManager

from .pricing import resolve_price
from .tpu_power import tpu_power_profile

logger = logging.getLogger(__name__)

# Constantes de diretórios e arquivos
METRICS_DIR = PathManager.EXPERIMENTS_DIR / "metrics"
PathManager.ensure_dir(METRICS_DIR)

# Tarifa de energia (USD/kWh) — configurável via variável de ambiente
ENERGY_COST_USD_PER_KWH = float(os.getenv("ENERGY_COST_USD_PER_KWH", "0.12"))


def _current_energy_cost_usd_per_kwh() -> float:
    """Retorna a tarifa atual em USD/kWh considerando o ambiente de execução."""
    return float(os.getenv("ENERGY_COST_USD_PER_KWH", str(ENERGY_COST_USD_PER_KWH)))


def compute_cost_usd(
    energy_kwh: "float | None",
    train_time_sec: "float | None" = None,
    environment_cost_per_hour_usd: "float | None" = None,
) -> "float | None":
    """Calcula o custo estimado em USD do experimento.

    Quando ``environment_cost_per_hour_usd`` é fornecido usa a fórmula
    do artigo PSLA4ML (Seção 3.2), baseada no custo horário de nuvem::

        cost_usd = (train_time_sec / 3600) × environment_cost_per_hour_usd

    Caso contrário usa a tarifa de energia flat configurada via
    ``ENERGY_COST_USD_PER_KWH``::

        cost_usd = energy_kwh × ENERGY_COST_USD_PER_KWH

    Args:
        energy_kwh: Energia consumida em kWh. Pode ser ``None`` quando o
            CodeCarbon não está habilitado.
        train_time_sec: Duração do treinamento em segundos. Necessário
            quando ``environment_cost_per_hour_usd`` é fornecido.
        environment_cost_per_hour_usd: Custo horário do ambiente de nuvem
            (ex: CPU=0.10, GPU=1.20, TPU=1.50 segundo o artigo PSLA4ML).
            ``None`` ativa o fallback para tarifa flat.

    Returns:
        Custo estimado em USD, ou ``None`` quando os dados de entrada
        são insuficientes.
    """
    if environment_cost_per_hour_usd is not None:
        if train_time_sec is None:
            return None
        return (train_time_sec / 3600.0) * environment_cost_per_hour_usd
    if energy_kwh is None:
        return None
    return energy_kwh * _current_energy_cost_usd_per_kwh()


def now_iso() -> str:
    """Retorna o instante atual em formato ISO 8601 com timezone UTC."""
    return datetime.now().astimezone().isoformat()


def get_machine_name() -> str:
    """Retorna o identificador da máquina de execução de forma estável.

    Prioriza variáveis de ambiente comuns em cloud e desktop e faz fallback
    para ``platform.node()`` quando necessário.
    """
    for key in ("PSLA4ML_MACHINE_NAME", "COMPUTERNAME", "HOSTNAME"):
        value = os.getenv(key)
        if value and value.strip():
            return value.strip()
    node = platform.node().strip()
    return node or "unknown-machine"


def normalize_environment_label(value: str | None) -> str:
    """Normaliza um rótulo de ambiente para o conjunto canônico do projeto.

    Valores suportados: ``LOCAL``, ``COLAB``, ``AWS``, ``AZURE``, ``GCP``.
    """
    raw = (value or "").strip().upper()
    if raw in {"COLAB", "AZURE", "GCP", "AWS"}:
        return raw
    else:
        return "LOCAL"


def detect_execution_environment() -> str:
    """Detecta o ambiente real de execução da máquina atual.

    Regras:
    - ``COLAB``: execução no Google Colab.
    - ``AZURE``: variáveis típicas de App Service/Functions/identidade Azure.
    - ``GCP``: variáveis típicas de Cloud Run/Functions/App Engine/GCE.
    - ``AWS``: variáveis típicas de Lambda/ECS/EC2.
    - fallback ``LOCAL``.
    """
    env = os.environ
    if any(env.get(key) for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")):
        return "COLAB"
    if any(env.get(key) for key in ("WEBSITE_SITE_NAME", "FUNCTIONS_WORKER_RUNTIME", "AZURE_HTTP_USER_AGENT", "IDENTITY_ENDPOINT")):
        return "AZURE"
    if any(env.get(key) for key in ("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT", "K_SERVICE", "FUNCTION_TARGET", "GAE_ENV")):
        return "GCP"
    if any(env.get(key) for key in ("AWS_EXECUTION_ENV", "AWS_REGION", "AWS_DEFAULT_REGION", "LAMBDA_TASK_ROOT", "ECS_CONTAINER_METADATA_URI", "ECS_CONTAINER_METADATA_URI_V4")):
        return "AWS"
    return "LOCAL"


@lru_cache(maxsize=1)
def _static_hardware() -> tuple[int, int, str | None, float | None]:
    """CPU lógicas, nº de GPUs, modelo(s) e VRAM total (GB); fixos no processo e custosos de consultar no CUDA."""
    gpu_count, gpu_model, vram_total_gb = 0, None, None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_model = ", ".join(dict.fromkeys(torch.cuda.get_device_name(i) for i in range(gpu_count)))
            try:
                total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(gpu_count))
                vram_total_gb = round(total / 1024 ** 3, 2)
            except Exception as exc:  # noqa: BLE001
                logger.debug("VRAM total indisponível: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Detecção de GPU indisponível: %s", exc)
    return psutil.cpu_count(logical=True) or 1, gpu_count, gpu_model, vram_total_gb


_TPU_TYPE_PATTERN = re.compile(r"^(v\d+)(litepod|[a-z]*)-(\d+)$")


@lru_cache(maxsize=1)
def _tpu_hardware() -> tuple[int | None, str | None]:
    """``(tpu_count, tpu_model)`` do runtime, lidos só do ambiente (``TPU_ACCELERATOR_TYPE``).

    Não inicializa o runtime XLA: fazê-lo no processo pai atrapalharia os workers.
    ``TPU_ACCELERATOR_TYPE`` (ex.: ``v5litepod-8``, ``v2-8``) vira ``tpu_model`` normalizado
    (``v5e-8``, ``v2-8``); ``tpu_count`` é o sufixo, que é o nº de núcleos. Sem TPU: ``(0, None)``.
    Com TPU sinalizada (``PJRT_DEVICE=TPU``) mas sem o tipo: ``(None, None)``, nunca um valor inventado.
    """
    raw = (os.getenv("TPU_ACCELERATOR_TYPE") or "").strip().lower()
    match = _TPU_TYPE_PATTERN.match(raw)
    if match:
        generation, variant, cores = match.groups()
        model = f"{generation}{'e' if variant == 'litepod' else variant}-{cores}"
        return int(cores), model
    if raw or os.getenv("PJRT_DEVICE", "").upper() == "TPU" or os.getenv("COLAB_TPU_ADDR"):
        return None, None
    return 0, None


def hardware_info() -> dict[str, Any]:
    """CPU, GPU, TPU, memória e disco da máquina, nas colunas do ``experiment_summary`` (sem rede nem benchmark).

    Memória e disco são relidos a cada chamada; ``ram_available_gb`` é a RAM do host
    disponível agora (``memory_scope=host``).
    """
    cpu_count, gpu_count, gpu_model, vram_total_gb = _static_hardware()
    tpu_count, tpu_model = _tpu_hardware()
    disk = shutil.disk_usage(METRICS_DIR)
    memory = psutil.virtual_memory()
    return {
        "cpu_count": cpu_count,
        "gpu_count": gpu_count,
        "gpu_model": gpu_model,
        "vram_total_gb": vram_total_gb,
        "tpu_count": tpu_count,
        "tpu_model": tpu_model,
        "ram_total_gb": round(memory.total / 1024 ** 3, 2),
        "ram_available_gb": round(memory.available / 1024 ** 3, 2),
        "disk_total_gb": round(disk.total / 1024 ** 3, 2),
        "disk_free_gb": round(disk.free / 1024 ** 3, 2),
    }


# Servidor de metadados do GCE (também alcançável nas VMs do Colab). Endereço IP, sem DNS, e sem
# proxy: o endereço é link-local e um proxy do sistema não o alcançaria.
_METADATA_BASE_URL = "http://169.254.169.254/computeMetadata/v1/instance/"
_METADATA_TIMEOUT_SEC = 0.25
# Com esta variável (qualquer valor não vazio) a sondagem de rede é pulada; os testes a definem.
SKIP_CLOUD_PROBE_ENV = "PSLA4ML_SKIP_CLOUD_PROBE"
_CLOUD_ENVIRONMENT_TYPES = {"COLAB": "COLAB", "GCP": "GCP_STD", "GCP_STD": "GCP_STD", "LOCAL": "LOCAL"}
_ZONE_PATTERN = re.compile(r"^([a-z]+-[a-z]+\d+)-[a-z]$")


def _read_gce_metadata(path: str) -> str | None:
    """Valor de ``instance/<path>`` no servidor de metadados; ``None`` se inacessível."""
    request = urllib.request.Request(_METADATA_BASE_URL + path, headers={"Metadata-Flavor": "Google"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=_METADATA_TIMEOUT_SEC) as response:
            return response.read().decode("utf-8").strip() or None
    except (OSError, ValueError):  # URLError, timeout e recusa de conexão são OSError
        return None


def _last_segment(value: str | None) -> str | None:
    """``projects/1/zones/us-west4-a`` -> ``us-west4-a``."""
    return value.rsplit("/", 1)[-1] if value else None


@lru_cache(maxsize=1)
def cloud_identity() -> dict[str, Any]:
    """Onde a execução ocorre, nas colunas do ``experiment_summary`` e do catálogo (D1/D6).

    Prioridade por campo: variável ``PSLA4ML_*`` declarada pelo usuário, depois o servidor de
    metadados do GCE (que também responde no Colab), depois a detecção por variáveis de ambiente.
    ``cloud_identity_source`` registra a origem: ``env``, ``metadata`` ou ``detected``. Campos que
    não puderem ser obtidos ficam ``None``, nunca inventados. ``environment_type``: ``COLAB``,
    ``GCP_STD`` ou ``LOCAL`` (``AWS``/``AZURE`` quando detectados).
    """
    overrides = {
        name: (os.getenv(f"PSLA4ML_{name.upper()}") or "").strip() or None
        for name in ("environment_type", "provider", "instance_type", "region", "zone")
    }
    detected = detect_execution_environment()
    zone, instance_type = overrides["zone"], overrides["instance_type"]

    on_gce = False
    if not os.getenv(SKIP_CLOUD_PROBE_ENV) and (zone is None or instance_type is None):
        probed_zone = _last_segment(_read_gce_metadata("zone"))
        if probed_zone is not None:
            on_gce = True
            zone = zone or probed_zone
            instance_type = instance_type or _last_segment(_read_gce_metadata("machine-type"))

    environment_type = overrides["environment_type"]
    if environment_type is None:
        environment_type = "GCP_STD" if on_gce and detected == "LOCAL" else detected
        environment_type = _CLOUD_ENVIRONMENT_TYPES.get(environment_type, environment_type)
    is_gcp = environment_type in {"COLAB", "GCP_STD"} or on_gce
    provider = overrides["provider"] or ("gcp" if is_gcp else detected.lower() if detected != "LOCAL" else "local")

    zone_match = _ZONE_PATTERN.match(zone or "")
    region = overrides["region"] or (zone_match.group(1) if zone_match else None)

    if any(overrides.values()):
        source = "env"
    elif on_gce:
        source = "metadata"
    else:
        source = "detected"
    return {
        "environment_type": environment_type,
        "provider": provider,
        "instance_type": instance_type,
        "region": region,
        "zone": zone,
        "cloud_identity_source": source,
    }


def execution_context(declared_price_usd_per_hour: float | None = None) -> dict[str, Any]:
    """Ambiente, máquina, hardware e preço por hora da execução, nas colunas do ``experiment_summary``.

    ``declared_price_usd_per_hour`` é o custo horário declarado do ambiente (grid); sem ele, o preço
    é estimado por componentes (ver ``experiment.pricing``).
    """
    machine_name = get_machine_name()
    machine = {**cloud_identity(), **hardware_info()}
    return {
        "selected_environment": machine_name,
        "configured_environment": detect_execution_environment(),
        "resource_machine_name": machine_name,
        **machine,
        **resolve_price(machine, declared_price_usd_per_hour),
        **tpu_power_profile(machine),
    }


def benchmark_cpu_gflops_per_core(matrix_size: int = 512, repeats: int = 3) -> float:
    """Mede o poder de processamento REAL da CPU local via multiplicação de matrizes.

    Executa ``repeats`` multiplicações de matrizes quadradas
    ``matrix_size x matrix_size`` (numpy/BLAS) e calcula o throughput médio
    em GFLOPS, dividido pelo número de núcleos físicos — uma medição real
    (não uma constante de catálogo). BLAS pode paralelizar entre núcleos;
    dividir pelo total de núcleos físicos dá uma estimativa por núcleo sob
    utilização plena.

    Returns:
        GFLOPS por núcleo medidos empiricamente nesta máquina.
    """
    import numpy as np

    a = np.random.rand(matrix_size, matrix_size)
    b = np.random.rand(matrix_size, matrix_size)
    np.dot(a, b)  # warm-up (alocação/cache)

    elapsed = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        np.dot(a, b)
        elapsed += time.perf_counter() - start
    avg_seconds = elapsed / repeats

    flops = 2 * (matrix_size ** 3)  # multiplicação de matrizes n×n: 2n³ FLOPs
    gflops_total = (flops / avg_seconds) / 1e9
    cores = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
    return gflops_total / cores


@lru_cache(maxsize=1)
def cpu_gflops_per_core() -> float | None:
    """GFLOP/s sustentado por núcleo da CPU desta máquina, medido uma vez por processo; ``None`` se falhar."""
    try:
        return benchmark_cpu_gflops_per_core()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Benchmark de CPU indisponível: %s", exc)
        return None


def load_config(path: str) -> configparser.ConfigParser:
    """Lê e retorna um ConfigParser padrão da stdlib a partir do arquivo.

    Args:
        path: Caminho para o arquivo ``.config``.

    Returns:
        ``configparser.ConfigParser`` com as seções e chaves carregadas.
    """
    cfg = configparser.ConfigParser()
    cfg.read(path)
    return cfg


def estimate_bert_flops(
    seq_len: int,
    hidden_size: int = 768,
    num_layers: int = 12,
    num_heads: int = 12,
) -> float:
    """Estima os GFLOPs de uma passagem forward pelo BERT.

    Args:
        seq_len: Comprimento da sequência de tokens.
        hidden_size: Dimensão oculta do modelo. Padrão: 768 (BERT-base).
        num_layers: Número de camadas Transformer. Padrão: 12.
        num_heads: Número de cabeças de atenção. Padrão: 12.

    Returns:
        GFLOPs estimados por forward pass.
    """
    attention = (
        4 * seq_len * hidden_size * hidden_size +
        2 * num_heads * seq_len * seq_len * (hidden_size // num_heads)
    )
    ffn = 8 * seq_len * hidden_size * hidden_size
    return num_layers * (attention + ffn) / 1e9  # GFLOPs


class TeeStream:
    """Stream que escreve simultaneamente no terminal e em um buffer em memória.

    Permite capturar o stdout do loop de treino sem perder a saída em
    tempo real. Implementa a interface mínima exigida pelo Python e pelo
    Transformers >= 5.x (``write``, ``flush``, ``isatty``, ``fileno``).
    """

    def __init__(self, original) -> None:
        self.original = original
        self.lines: list = []

    def write(self, text: str) -> None:
        """Escreve ``text`` no stream original e acrescenta à lista ``lines``."""
        self.original.write(text)
        self.lines.append(text)

    def flush(self) -> None:
        """Propaga flush para o stream original."""
        self.original.flush()

    def isatty(self) -> bool:
        """Delega ``isatty()`` ao stream original; retorna ``False`` se não implementado."""
        return getattr(self.original, "isatty", lambda: False)()

    def fileno(self) -> int:
        """Retorna o descritor de arquivo do stream original."""
        return self.original.fileno()
