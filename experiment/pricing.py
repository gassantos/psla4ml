"""Preço por hora do recurso de execução (``price_usd_per_hour``) e a origem do valor.

Prioridade: valor declarado (variável ``PSLA4ML_PRICE_USD_PER_HOUR`` ou custo horário do ambiente no
grid) e, sem declaração, estimativa por componentes de hardware:

- **GCP_STD** e **LOCAL** (equivalente em SKU de nuvem, pela decisão do projeto): vCPU, RAM, GPU e TPU.
  vCPU, RAM e GPU vêm da **Cloud Billing Catalog API**, a mesma de ``scripts/collect_gcp_catalog.py``,
  com uma passagem por região, cache em disco e validade de 7 dias. Sem a API (offline, sem
  credenciais) ou para TPU, vale ``config/pricing_reference.json``, cujos valores trazem o status de
  verificação; o pior status usado entra em ``price_source``.
- **COLAB**: unidades de computação por hora × preço da unidade, também da tabela de referência.

Nada é inventado: sem dados suficientes o preço fica ``None`` e ``price_source`` diz o motivo.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TABLE_PATH = Path(__file__).resolve().parents[1] / "config" / "pricing_reference.json"

PRICE_ENV = "PSLA4ML_PRICE_USD_PER_HOUR"
PRICING_MODEL_ENV = "PSLA4ML_PRICING_MODEL"
PRICING_TABLE_ENV = "PSLA4ML_PRICING_TABLE"
PRICING_REGION_ENV = "PSLA4ML_PRICING_REGION"
PRICING_CACHE_DIR_ENV = "PSLA4ML_PRICING_CACHE_DIR"
PRICING_TTL_DAYS_ENV = "PSLA4ML_PRICING_TTL_DAYS"
# Qualquer valor não vazio desliga a consulta à API de billing (os testes definem).
PRICING_OFFLINE_ENV = "PSLA4ML_PRICING_OFFLINE"

DEFAULT_TTL_DAYS = 7.0
FAILURE_RETRY_HOURS = 1.0
LOCAL_FAMILY = "n2"  # família de VM usada como equivalente de CPU/RAM de uma máquina local

_STATUS_RANK = {"unverified_estimate": 0, "third_party_measurement": 1, "verified_public": 2}
_DEFAULT_PRICING_MODEL = {"COLAB": "compute_units", "GCP_STD": "on_demand", "LOCAL": "sku_equivalent"}
_CORE_RAM_PATTERN = re.compile(r"^(?P<family>[A-Z0-9]+)(?: Predefined)? Instance (?P<kind>Core|Ram) running in ")
# Chave da tabela -> expressão que identifica o modelo na descrição do SKU de GPU.
_GPU_SKU_PATTERNS = {
    "t4": re.compile(r"\bT4\b"),
    "l4": re.compile(r"\bL4\b"),
    "p100": re.compile(r"\bP100\b"),
    "v100": re.compile(r"\bV100\b"),
    "a100-40gb": re.compile(r"\bA100\b(?!\s*80GB)"),
}
_TPU_MODEL_PATTERN = re.compile(r"^(v\d+[a-z]*)-(\d+)$")

SkuFetcher = Callable[[], Iterable[Any]]
_API_MEMO: dict[tuple[str, str], dict[str, Any] | None] = {}


# ---------------------------------------------------------------------------
# Tabela de referência
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _load_table(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_pricing_table(path: str | Path | None = None) -> dict[str, Any]:
    """Tabela de referência (``PSLA4ML_PRICING_TABLE`` ou ``config/pricing_reference.json``)."""
    return _load_table(str(path or os.getenv(PRICING_TABLE_ENV) or DEFAULT_TABLE_PATH))


class _Tracker:
    """Acumula as origens e o pior status dos valores da tabela usados em um preço."""

    def __init__(self, table: Mapping[str, Any]) -> None:
        self._version = table.get("version", "?")
        self._worst: str | None = None
        self.origins: set[str] = set()

    def from_table(self, entry: Mapping[str, Any]) -> float:
        status = entry.get("status", "unverified_estimate")
        if self._worst is None or _STATUS_RANK.get(status, 0) < _STATUS_RANK.get(self._worst, 0):
            self._worst = status
        return float(entry["value"])

    def from_api(self, origin: str) -> None:
        self.origins.add(origin)

    @property
    def source(self) -> str:
        parts = set(self.origins)
        if self._worst is not None:
            parts.add(f"reference_table@{self._version}:{self._worst}")
        return "+".join(sorted(parts))


# ---------------------------------------------------------------------------
# Cloud Billing Catalog API (a mesma de scripts/collect_gcp_catalog.py)
# ---------------------------------------------------------------------------

def _sku_unit_price(sku: Any) -> float:
    """Primeiro preço unitário positivo do SKU (mesma regra de ``_extract_unit_price`` do script)."""
    if not sku.pricing_info:
        return 0.0
    for rate in sku.pricing_info[0].pricing_expression.tiered_rates:
        price = rate.unit_price.units + rate.unit_price.nanos * 1e-9
        if price > 0:
            return float(price)
    return 0.0


def prices_from_skus(skus: Iterable[Any], region: str) -> dict[str, Any]:
    """Preços sob demanda por hora de uma região: vCPU e RAM por família de VM, e GPU por modelo.

    Uma única passagem pelos SKUs do Compute Engine. Só entram SKUs ``OnDemand`` da região, o que
    exclui Spot (``Preemptible``) e compromissos de uso (``Commit1Yr``).
    """
    families: dict[str, dict[str, float]] = {}
    gpus: dict[str, float] = {}
    for sku in skus:
        if region not in sku.service_regions or sku.category.usage_type != "OnDemand":
            continue
        description = sku.description
        match = _CORE_RAM_PATTERN.match(description)
        if match and sku.category.resource_family == "Compute":
            price = _sku_unit_price(sku)
            key = "vcpu_hour" if match.group("kind") == "Core" else "ram_gb_hour"
            if price > 0:
                families.setdefault(match.group("family").lower(), {}).setdefault(key, price)
        elif sku.category.resource_family in {"Compute", "GPU"} and "GPU" in description.upper():
            if "WORKSTATION" in description.upper():
                continue
            price = _sku_unit_price(sku)
            if price <= 0:
                continue
            for key, pattern in _GPU_SKU_PATTERNS.items():
                if pattern.search(description):
                    gpus.setdefault(key, price)
    return {"region": region, "families": families, "gpus": gpus}


def _fetch_compute_engine_skus() -> Iterable[Any]:
    """SKUs do Compute Engine pela Billing Catalog API, reaproveitando o módulo de catálogo GCP."""
    from google.cloud import billing_v1

    from scripts.collect_gcp_catalog import (
        COMPUTE_ENGINE_SERVICE_DISPLAY_NAME,
        DEFAULT_COMPUTE_ENGINE_SERVICE_ID,
        _resolve_service_id,
    )

    client = billing_v1.CloudCatalogClient()
    service_id = _resolve_service_id(
        client,
        display_name=COMPUTE_ENGINE_SERVICE_DISPLAY_NAME,
        fallback_service_id=DEFAULT_COMPUTE_ENGINE_SERVICE_ID,
    )
    return client.list_skus(parent=f"services/{service_id}")


def _default_cache_dir() -> Path:
    configured = os.getenv(PRICING_CACHE_DIR_ENV)
    if configured:
        return Path(configured)
    from .helpers import METRICS_DIR

    return METRICS_DIR.parent / "pricing_cache"


def _read_cache(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def gcp_unit_prices(
    region: str,
    *,
    fetch: SkuFetcher | None = None,
    cache_dir: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Preços unitários do GCP na região, do cache em disco ou da Billing Catalog API.

    ``None`` quando a API está desligada (``PSLA4ML_PRICING_OFFLINE``) ou indisponível. Uma falha
    fica registrada por 1 h para que os workers do grid não repitam a consulta lenta; o resultado
    de cada região é guardado em memória pelo processo. O cache em disco vale 7 dias
    (``PSLA4ML_PRICING_TTL_DAYS``) e a gravação é serializada entre processos.
    """
    if os.getenv(PRICING_OFFLINE_ENV):
        return None
    directory = cache_dir or _default_cache_dir()
    memo_key = (region, str(directory))
    if memo_key in _API_MEMO:
        return _API_MEMO[memo_key]

    now = now or datetime.now(UTC)
    ttl = timedelta(days=float(os.getenv(PRICING_TTL_DAYS_ENV) or DEFAULT_TTL_DAYS))
    path = directory / f"gcp_prices_{region}.json"

    def usable() -> dict[str, Any] | None:
        cached = _read_cache(path)
        if not cached:
            return None
        fetched_at = _parse_time(cached.get("fetched_at"))
        if fetched_at and cached.get("error") is None and now - fetched_at < ttl:
            return cached
        failed_at = _parse_time(cached.get("failed_at"))
        if failed_at and now - failed_at < timedelta(hours=FAILURE_RETRY_HOURS):
            return {"error": cached.get("error")}
        return None

    prices: dict[str, Any] | None = None
    cached = usable()
    if cached is None:
        from filelock import FileLock

        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / f".gcp_prices_{region}.lock"), timeout=300):
            cached = usable()  # outro processo pode ter preenchido enquanto este esperava o lock
            if cached is None:
                try:
                    logger.info("Consultando a Cloud Billing Catalog API (região %s); pode levar alguns minutos.", region)
                    prices = {
                        **prices_from_skus((fetch or _fetch_compute_engine_skus)(), region),
                        "fetched_at": now.isoformat(),
                    }
                    path.write_text(json.dumps(prices, indent=2), encoding="utf-8")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Preços do GCP indisponíveis pela Billing API (%s); usando a tabela de referência.", exc)
                    path.write_text(json.dumps({"failed_at": now.isoformat(), "error": str(exc)}), encoding="utf-8")
    if prices is None and cached is not None and "error" not in cached:
        prices = cached
    _API_MEMO[memo_key] = prices
    return prices


def clear_pricing_caches() -> None:
    """Esquece tabela e preços em memória (para testes e para forçar nova leitura)."""
    _load_table.cache_clear()
    _API_MEMO.clear()


# ---------------------------------------------------------------------------
# Resolução do preço
# ---------------------------------------------------------------------------

def _result(price: float | None, model: str | None, source: str) -> dict[str, Any]:
    return {
        "price_usd_per_hour": None if price is None else round(price, 6),
        "pricing_model": model,
        "price_source": source,
    }


def _gpu_key(context: Mapping[str, Any], table: Mapping[str, Any], *, local: bool) -> str | None:
    """Chave de GPU da tabela: pelo nome do modelo; em máquina local, pela VRAM equivalente."""
    first_model = str(context.get("gpu_model") or "").split(",")[0].lower()
    for needle, key in table.get("gpu_aliases", []):
        if re.search(rf"\b{re.escape(needle)}\b", first_model):
            return key
    if not local:
        return None
    count = int(context.get("gpu_count") or 0)
    vram = context.get("vram_total_gb")
    if not count or vram is None:
        return None
    per_gpu = float(vram) / count
    for tier in table.get("local_gpu_equivalence", {}).get("tiers", []):
        if per_gpu <= tier["max_vram_gb"]:
            return tier["gpu"]
    return None


def _tpu_chips(context: Mapping[str, Any], table: Mapping[str, Any]) -> tuple[int, str | None] | None:
    """``(chips, geração)`` da TPU; ``(0, None)`` sem TPU; ``None`` se há TPU não identificável."""
    count = context.get("tpu_count")
    if count == 0:
        return 0, None
    match = _TPU_MODEL_PATTERN.match(str(context.get("tpu_model") or ""))
    if count is None or not match:
        return None
    generation, cores = match.group(1), int(match.group(2))
    per_chip = table.get("tpu_cores_per_chip", {}).get(generation)
    return (max(cores // per_chip, 1), generation) if per_chip else None


def _colab_price(context: Mapping[str, Any], table: Mapping[str, Any], tracker: _Tracker) -> float | str:
    colab = table.get("colab", {})
    rates = colab.get("cu_per_hour", {})
    tpu = _tpu_chips(context, table)
    if tpu is None:
        return "tpu_unidentified"
    if tpu[0] > 0:
        key = str(context.get("tpu_model"))
    elif int(context.get("gpu_count") or 0) > 0:
        key = _gpu_key(context, table, local=False)
        key = "a100" if key == "a100-40gb" else key
    else:
        key = "cpu"
    if key not in rates:
        return "colab_rate_missing"
    unit = colab.get("usd_per_compute_unit")
    if unit is None:
        return "colab_unit_price_missing"
    return tracker.from_table(rates[key]) * tracker.from_table(unit)


def _gcp_price(
    context: Mapping[str, Any], table: Mapping[str, Any], tracker: _Tracker, *,
    local: bool, fetch: SkuFetcher | None, cache_dir: Path | None,
) -> float | str:
    gcp = table.get("gcp_on_demand", {})
    tpu = _tpu_chips(context, table)
    if tpu is None:
        return "tpu_unidentified"
    chips, generation = tpu
    instance = str(context.get("instance_type") or "")
    family = LOCAL_FAMILY if local else instance.split("-")[0].lower()
    tpu_host = chips > 0 and family.startswith("ct")  # VM de TPU: o preço do chip já inclui o host
    region = (
        os.getenv(PRICING_REGION_ENV)
        or (None if local else context.get("region"))
        or gcp.get("region_basis", "us-central1")
    )
    api = gcp_unit_prices(region, fetch=fetch, cache_dir=cache_dir)
    api_origin = f"gcp_billing_api@{str(api.get('fetched_at', ''))[:10]}:{region}" if api else None

    total = 0.0
    if not tpu_host:
        vcpus, ram = context.get("cpu_count"), context.get("ram_total_gb")
        if vcpus is None or ram is None:
            return "hardware_unknown"
        api_family = (api or {}).get("families", {}).get(family, {})
        if "vcpu_hour" in api_family and "ram_gb_hour" in api_family:
            tracker.from_api(api_origin or "")
            vcpu_rate, ram_rate = api_family["vcpu_hour"], api_family["ram_gb_hour"]
        else:
            vcpu_rate = tracker.from_table(gcp["usd_per_vcpu_hour"])
            ram_rate = tracker.from_table(gcp["usd_per_gb_ram_hour"])
        total += float(vcpus) * vcpu_rate + float(ram) * ram_rate

    gpu_count = int(context.get("gpu_count") or 0)
    if gpu_count:
        key = _gpu_key(context, table, local=local)
        if key is None:
            return "unmatched_gpu"
        if api and key in api.get("gpus", {}):
            tracker.from_api(api_origin or "")
            gpu_rate = api["gpus"][key]
        elif key in gcp.get("gpu_usd_per_hour", {}):
            gpu_rate = tracker.from_table(gcp["gpu_usd_per_hour"][key])
        else:
            return "gpu_rate_missing"
        total += gpu_count * gpu_rate

    if chips:
        entry = gcp.get("tpu_usd_per_chip_hour", {}).get(generation)
        if entry is None:
            return "tpu_rate_missing"
        total += chips * tracker.from_table(entry)  # SKUs de TPU não são lidos da API: só a tabela
    return total


def resolve_price(
    context: Mapping[str, Any],
    declared_usd_per_hour: float | None = None,
    *,
    table: Mapping[str, Any] | None = None,
    fetch: SkuFetcher | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """``price_usd_per_hour``, ``pricing_model`` e ``price_source`` da máquina descrita em ``context``.

    ``context`` usa as colunas do summary (``environment_type``, ``instance_type``, ``region``,
    ``cpu_count``, ``ram_total_gb``, ``gpu_count``, ``gpu_model``, ``vram_total_gb``, ``tpu_count``,
    ``tpu_model``). Ordem: ``PSLA4ML_PRICE_USD_PER_HOUR``, custo declarado, estimativa por componentes.
    """
    environment_type = str(context.get("environment_type") or "")
    model = os.getenv(PRICING_MODEL_ENV) or _DEFAULT_PRICING_MODEL.get(environment_type)

    declared_env = os.getenv(PRICE_ENV)
    if declared_env:
        try:
            return _result(float(declared_env), model, "declared:env")
        except ValueError:
            logger.warning("%s=%r não é um número; ignorado.", PRICE_ENV, declared_env)
    if declared_usd_per_hour is not None:
        return _result(float(declared_usd_per_hour), model, "declared:grid_config")

    if environment_type not in _DEFAULT_PRICING_MODEL:
        return _result(None, model, f"unavailable:no_pricing_for_{environment_type or 'unknown_environment'}")
    table = table if table is not None else load_pricing_table()
    tracker = _Tracker(table)
    if environment_type == "COLAB":
        price = _colab_price(context, table, tracker)
    else:
        price = _gcp_price(
            context, table, tracker, local=environment_type == "LOCAL", fetch=fetch, cache_dir=cache_dir,
        )
    if isinstance(price, str):
        return _result(None, model, f"unavailable:{price}")
    return _result(price, model, tracker.source)
