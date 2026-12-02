"""Preço por hora do recurso: declarado, Billing Catalog API (com cache) e tabela de referência."""
import csv
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from experiment import pricing

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def clean_pricing(monkeypatch):
    for name in (
        pricing.PRICE_ENV, pricing.PRICING_MODEL_ENV, pricing.PRICING_TABLE_ENV, pricing.PRICING_REGION_ENV,
        pricing.PRICING_CACHE_DIR_ENV, pricing.PRICING_TTL_DAYS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    pricing.clear_pricing_caches()
    yield
    pricing.clear_pricing_caches()


def _sku(description, price, *, family="Compute", usage="OnDemand", regions=("us-central1",)):
    rate = SimpleNamespace(unit_price=SimpleNamespace(units=int(price), nanos=round((price % 1) * 1e9)))
    return SimpleNamespace(
        description=description,
        category=SimpleNamespace(resource_family=family, usage_type=usage, resource_group=""),
        service_regions=list(regions),
        pricing_info=[SimpleNamespace(pricing_expression=SimpleNamespace(tiered_rates=[rate]))],
    )


SKUS = [
    _sku("N2 Instance Core running in Americas", 0.03),
    _sku("N2 Instance Ram running in Americas", 0.004),
    _sku("G2 Instance Core running in Americas", 0.05),
    _sku("G2 Instance Ram running in Americas", 0.006),
    _sku("N1 Predefined Instance Core running in Americas", 0.02),
    _sku("Nvidia Tesla T4 GPU running in Americas", 0.35, family="GPU"),
    _sku("Nvidia L4 GPU running in Americas", 0.5, family="GPU"),
    _sku("Nvidia Tesla A100 GPU running in Americas", 2.9, family="GPU"),
    _sku("Nvidia Tesla A100 80GB GPU running in Americas", 5.0, family="GPU"),
    # Não devem entrar:
    _sku("Spot Preemptible N2 Instance Core running in Americas", 0.01, usage="Preemptible"),
    _sku("N2 Instance Core running in Europe", 0.09, regions=("europe-west1",)),
    _sku("Commitment v1: N2 Cpu in Americas for 1 Year", 0.02, usage="Commit1Yr"),
    _sku("Nvidia Tesla T4 Virtual Workstation GPU running in Americas", 0.45, family="GPU"),
    _sku("Nvidia Tesla V100 GPU running in Americas", 0.0, family="GPU"),
]


def test_prices_are_extracted_per_family_and_gpu_model_for_the_region():
    prices = pricing.prices_from_skus(SKUS, "us-central1")

    expected = {
        "n2": {"vcpu_hour": 0.03, "ram_gb_hour": 0.004},
        "g2": {"vcpu_hour": 0.05, "ram_gb_hour": 0.006},
        "n1": {"vcpu_hour": 0.02},
    }
    assert prices["families"].keys() == expected.keys()
    for family, units in expected.items():
        assert prices["families"][family] == pytest.approx(units)
    # A100 de 40 GB não pega o SKU de 80 GB; estação virtual e preço zero ficam de fora.
    assert prices["gpus"].keys() == {"t4", "l4", "a100-40gb"}
    assert prices["gpus"] == pytest.approx({"t4": 0.35, "l4": 0.5, "a100-40gb": 2.9})


def test_api_prices_are_cached_on_disk_and_not_fetched_again(monkeypatch, tmp_path):
    monkeypatch.delenv(pricing.PRICING_OFFLINE_ENV)
    calls = []

    def fetch():
        calls.append(1)
        return SKUS

    first = pricing.gcp_unit_prices("us-central1", fetch=fetch, cache_dir=tmp_path, now=NOW)
    pricing.clear_pricing_caches()  # novo processo: a memória some, o disco não
    second = pricing.gcp_unit_prices("us-central1", fetch=fetch, cache_dir=tmp_path, now=NOW + timedelta(days=3))

    assert len(calls) == 1
    assert first["families"]["n2"]["vcpu_hour"] == pytest.approx(0.03)
    assert second["families"] == first["families"]
    assert (tmp_path / "gcp_prices_us-central1.json").exists()


def test_api_prices_are_refreshed_after_the_ttl(monkeypatch, tmp_path):
    monkeypatch.delenv(pricing.PRICING_OFFLINE_ENV)
    calls = []

    def fetch():
        calls.append(1)
        return SKUS

    pricing.gcp_unit_prices("us-central1", fetch=fetch, cache_dir=tmp_path, now=NOW)
    pricing.clear_pricing_caches()
    pricing.gcp_unit_prices("us-central1", fetch=fetch, cache_dir=tmp_path, now=NOW + timedelta(days=8))

    assert len(calls) == 2


def test_api_failure_returns_none_and_is_not_retried_within_an_hour(monkeypatch, tmp_path):
    monkeypatch.delenv(pricing.PRICING_OFFLINE_ENV)
    calls = []

    def broken():
        calls.append(1)
        raise PermissionError("sem credenciais")

    assert pricing.gcp_unit_prices("us-central1", fetch=broken, cache_dir=tmp_path, now=NOW) is None
    pricing.clear_pricing_caches()
    assert pricing.gcp_unit_prices("us-central1", fetch=broken, cache_dir=tmp_path, now=NOW + timedelta(minutes=30)) is None
    assert len(calls) == 1

    pricing.clear_pricing_caches()
    pricing.gcp_unit_prices("us-central1", fetch=broken, cache_dir=tmp_path, now=NOW + timedelta(hours=2))
    assert len(calls) == 2


def test_offline_flag_skips_the_api_entirely(tmp_path):  # o conftest define PSLA4ML_PRICING_OFFLINE
    def boom():
        raise AssertionError("não deveria consultar a API")

    assert pricing.gcp_unit_prices("us-central1", fetch=boom, cache_dir=tmp_path) is None


# --- resolução do preço -------------------------------------------------------------------------

TABLE = {
    "version": "t1",
    "colab": {
        "usd_per_compute_unit": {"value": 0.1, "status": "verified_public"},
        "cu_per_hour": {
            "cpu": {"value": 0.07, "status": "third_party_measurement"},
            "t4": {"value": 1.0, "status": "third_party_measurement"},
            "v5e-1": {"value": 3.0, "status": "third_party_measurement"},
        },
    },
    "gcp_on_demand": {
        "region_basis": "us-central1",
        "usd_per_vcpu_hour": {"value": 0.04, "status": "unverified_estimate"},
        "usd_per_gb_ram_hour": {"value": 0.005, "status": "unverified_estimate"},
        "gpu_usd_per_hour": {"t4": {"value": 0.4, "status": "unverified_estimate"}},
        "tpu_usd_per_chip_hour": {"v5e": {"value": 1.2, "status": "unverified_estimate"}},
    },
    "tpu_cores_per_chip": {"v5e": 1, "v2": 2},
    "gpu_aliases": [["a100", "a100-40gb"], ["l4", "l4"], ["t4", "t4"]],
    "local_gpu_equivalence": {"tiers": [{"max_vram_gb": 16, "gpu": "t4"}, {"max_vram_gb": 1000, "gpu": "a100-40gb"}]},
}


def _machine(**overrides):
    base = {
        "environment_type": "GCP_STD", "instance_type": "n2-standard-4", "region": "us-central1",
        "cpu_count": 4, "ram_total_gb": 16.0, "gpu_count": 0, "gpu_model": None, "vram_total_gb": None,
        "tpu_count": 0, "tpu_model": None,
    }
    return {**base, **overrides}


def _api(monkeypatch, tmp_path, skus=SKUS):
    monkeypatch.delenv(pricing.PRICING_OFFLINE_ENV)
    return {"fetch": lambda: skus, "cache_dir": tmp_path}


def test_gcp_price_comes_from_the_billing_api_when_available(monkeypatch, tmp_path):
    result = pricing.resolve_price(_machine(), table=TABLE, **_api(monkeypatch, tmp_path))

    assert result["price_usd_per_hour"] == pytest.approx(4 * 0.03 + 16 * 0.004)
    assert result["pricing_model"] == "on_demand"
    assert result["price_source"].startswith("gcp_billing_api@") and "reference_table" not in result["price_source"]


def test_gcp_price_falls_back_to_the_table_and_flags_it_unverified():
    result = pricing.resolve_price(_machine(), table=TABLE)  # API desligada

    assert result["price_usd_per_hour"] == pytest.approx(4 * 0.04 + 16 * 0.005)
    assert result["price_source"] == "reference_table@t1:unverified_estimate"


def test_gcp_gpu_machine_adds_the_gpu_price_from_the_api(monkeypatch, tmp_path):
    machine = _machine(instance_type="g2-standard-12", cpu_count=12, ram_total_gb=48.0, gpu_count=1, gpu_model="NVIDIA L4")

    result = pricing.resolve_price(machine, table=TABLE, **_api(monkeypatch, tmp_path))

    assert result["price_usd_per_hour"] == pytest.approx(12 * 0.05 + 48 * 0.006 + 0.5)


def test_gcp_tpu_vm_is_priced_by_chips_only_from_the_table(monkeypatch, tmp_path):
    machine = _machine(instance_type="ct5lp-hightpu-1t", tpu_count=8, tpu_model="v5e-8", cpu_count=24, ram_total_gb=96.0)

    result = pricing.resolve_price(machine, table=TABLE, **_api(monkeypatch, tmp_path))

    assert result["price_usd_per_hour"] == pytest.approx(8 * 1.2)  # host incluído no preço do chip
    assert result["price_source"] == "reference_table@t1:unverified_estimate"


def test_local_machine_is_priced_as_an_equivalent_cloud_sku():
    machine = _machine(
        environment_type="LOCAL", instance_type=None, region=None, cpu_count=16, ram_total_gb=31.7,
        gpu_count=1, gpu_model="NVIDIA GeForce RTX 2050", vram_total_gb=4.0,
    )

    result = pricing.resolve_price(machine, table=TABLE)

    assert result["pricing_model"] == "sku_equivalent"
    assert result["price_usd_per_hour"] == pytest.approx(16 * 0.04 + 31.7 * 0.005 + 0.4)  # GPU de 4 GB -> T4


def test_local_gpu_equivalent_follows_the_vram_tier():
    machine = _machine(environment_type="LOCAL", gpu_count=1, gpu_model="NVIDIA GeForce RTX 4090", vram_total_gb=24.0)

    assert pricing._gpu_key(machine, TABLE, local=True) == "a100-40gb"  # acima de 16 GB


def test_unknown_cloud_gpu_is_not_priced():
    machine = _machine(gpu_count=1, gpu_model="Acme Accel 9000", vram_total_gb=16.0)

    assert pricing.resolve_price(machine, table=TABLE) == {
        "price_usd_per_hour": None, "pricing_model": "on_demand", "price_source": "unavailable:unmatched_gpu",
    }


def test_unidentified_tpu_is_not_priced():
    machine = _machine(environment_type="COLAB", tpu_count=None, tpu_model=None)

    assert pricing.resolve_price(machine, table=TABLE)["price_source"] == "unavailable:tpu_unidentified"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"gpu_count": 1, "gpu_model": "Tesla T4"}, 1.0 * 0.1),
        ({"tpu_count": 1, "tpu_model": "v5e-1"}, 3.0 * 0.1),
        ({}, 0.07 * 0.1),
    ],
)
def test_colab_price_is_compute_units_per_hour_times_unit_price(overrides, expected):
    result = pricing.resolve_price(_machine(environment_type="COLAB", **overrides), table=TABLE)

    assert result["price_usd_per_hour"] == pytest.approx(expected)
    assert result["pricing_model"] == "compute_units"
    assert result["price_source"] == "reference_table@t1:third_party_measurement"  # o pior status entre os usados


def test_colab_accelerator_without_a_known_rate_is_not_priced():
    result = pricing.resolve_price(_machine(environment_type="COLAB", gpu_count=1, gpu_model="NVIDIA L4"), table=TABLE)

    assert result["price_usd_per_hour"] is None and result["price_source"] == "unavailable:colab_rate_missing"


def test_declared_prices_win_in_order_env_then_grid(monkeypatch):
    machine = _machine()

    assert pricing.resolve_price(machine, 1.5, table=TABLE) == {
        "price_usd_per_hour": 1.5, "pricing_model": "on_demand", "price_source": "declared:grid_config",
    }
    monkeypatch.setenv(pricing.PRICE_ENV, "0.75")
    monkeypatch.setenv(pricing.PRICING_MODEL_ENV, "spot")
    assert pricing.resolve_price(machine, 1.5, table=TABLE) == {
        "price_usd_per_hour": 0.75, "pricing_model": "spot", "price_source": "declared:env",
    }


def test_invalid_env_price_is_ignored(monkeypatch):
    monkeypatch.setenv(pricing.PRICE_ENV, "caro")

    assert pricing.resolve_price(_machine(), 2.0, table=TABLE)["price_source"] == "declared:grid_config"


def test_environment_without_pricing_data_is_not_priced():
    result = pricing.resolve_price(_machine(environment_type="AWS"), table=TABLE)

    assert result["price_usd_per_hour"] is None and result["price_source"] == "unavailable:no_pricing_for_AWS"


def test_shipped_reference_table_is_well_formed():
    table = pricing.load_pricing_table()

    def entries(node):
        if isinstance(node, dict) and "value" in node:
            yield node
        elif isinstance(node, dict):
            for child in node.values():
                yield from entries(child)

    found = list(entries({key: table[key] for key in ("colab", "gcp_on_demand")}))
    assert found
    for entry in found:
        assert entry["status"] in pricing._STATUS_RANK and entry["source"] and entry["value"] > 0
    assert set(table["statuses"]) == set(pricing._STATUS_RANK)


def test_execution_context_carries_the_price_columns():
    from experiment import helpers

    helpers.cloud_identity.cache_clear()
    context = helpers.execution_context(declared_price_usd_per_hour=3.25)
    helpers.cloud_identity.cache_clear()

    assert context["price_usd_per_hour"] == 3.25 and context["price_source"] == "declared:grid_config"
    assert {"price_usd_per_hour", "pricing_model", "price_source"} <= set(context)


def test_summary_records_the_price_columns(isolated_metrics_dir):
    from experiment import persistence
    from experiment.workflow import (
        ExperimentRun,
        TaskExecutionAttempt,
        TaskRun,
        TaskStatus,
    )

    workflow = ExperimentRun("r", "w", "success", [TaskRun(
        "t", "T", "train", TaskStatus.SUCCEEDED, [TaskExecutionAttempt("a1", 1, TaskStatus.SUCCEEDED)],
    )])

    path = persistence.append_workflow_csv_rows(
        workflow, device_type="CPU",
        context={
            "price_usd_per_hour": 1.1, "pricing_model": "on_demand",
            "price_source": "gcp_billing_api@2026-12-02:us-west4",
        },
    )

    with open(path, newline="", encoding="utf-8") as file:
        (row,) = csv.DictReader(file)
    assert float(row["price_usd_per_hour"]) == 1.1 and row["pricing_model"] == "on_demand"
    assert row["price_source"] == "gcp_billing_api@2026-12-02:us-west4"
