"""scripts/collect_gcp_catalog.py: utilitários puros e o contrato de ``collect_gcp_catalog``.

O script hoje é uma ferramenta de provisionamento/estimativa de custo no GCP. A geração dos CSVs de
catálogo que estes testes cobriam antes (``_resource_rows``, ``_communication_rows`` etc.) saiu do
script; o catálogo agora vem de ``experiment.resource_catalog`` (testado em ``test_resource_catalog``).
"""
from types import SimpleNamespace

import pytest

from scripts import collect_gcp_catalog as script


def _sku(units, nanos):
    rate = SimpleNamespace(unit_price=SimpleNamespace(units=units, nanos=nanos))
    return SimpleNamespace(pricing_info=[SimpleNamespace(pricing_expression=SimpleNamespace(tiered_rates=[rate]))])


def test_unit_price_combines_units_and_nanos_and_skips_free_tiers():
    assert script._extract_unit_price(_sku(1, 250_000_000)) == pytest.approx(1.25)
    assert script._extract_unit_price(_sku(0, 0)) == 0.0
    assert script._extract_unit_price(SimpleNamespace(pricing_info=[])) == 0.0

    free_then_paid = SimpleNamespace(pricing_info=[SimpleNamespace(pricing_expression=SimpleNamespace(tiered_rates=[
        SimpleNamespace(unit_price=SimpleNamespace(units=0, nanos=0)),
        SimpleNamespace(unit_price=SimpleNamespace(units=0, nanos=500_000_000)),
    ]))])
    assert script._extract_unit_price(free_then_paid) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("gpu_type", "expected"),
    [
        ("nvidia-tesla-a100", "a100"),
        ("projects/p/zones/z/acceleratorTypes/nvidia-l4", "l4"),
        ("NVIDIA-TESLA-T4", "t4"),
        ("", None),
        (None, None),
    ],
)
def test_gpu_model_is_normalized_from_resource_names(gpu_type, expected):
    assert script._normalize_gpu_model(gpu_type) == expected


def test_gpu_match_tokens_use_aliases_and_fall_back_to_the_model_name():
    assert "NVIDIA L4" in script._gpu_match_tokens("nvidia-l4")
    assert script._gpu_match_tokens("nvidia-tesla-a100")[0] == "A100"
    assert script._gpu_match_tokens("nvidia-b200")[0] == "B200"
    assert script._gpu_match_tokens(None) == ()


def test_gpu_short_name_for_quota_metrics():
    assert script._gpu_type_short_name("nvidia-tesla-a100") == "A100"
    assert script._gpu_type_short_name("nvidia-l4") == "L4"


def test_zone_to_region_drops_the_zone_suffix():
    assert script._zone_to_region("us-central1-a") == "us-central1"
    with pytest.raises(ValueError, match="Zona inválida"):
        script._zone_to_region("global")


def test_machine_type_name_keeps_the_last_path_segment():
    assert script._machine_type_name("zones/us-central1-a/machineTypes/a2-highgpu-1g") == "a2-highgpu-1g"
    assert script._machine_type_name("g2-standard-8") == "g2-standard-8"


def test_required_setting_fails_with_the_setting_name(monkeypatch):
    monkeypatch.setattr(script, "settings", {"PROJECT_ID": "meu-projeto"})

    assert script._required_setting("PROJECT_ID") == "meu-projeto"
    with pytest.raises(RuntimeError, match="ZONE_NAME"):
        script._required_setting("ZONE_NAME")


def test_llm_profiles_describe_complete_gpu_machines():
    for name, profile in script.LLM_PROFILES.items():
        if name == "none":
            assert profile == {}
            continue
        assert profile["enable_gpu"] and profile["gpu_count"] >= 1
        assert profile["machine_type"] and profile["gpu_type"] and profile["boot_disk_size_gb"] > 0


def test_collect_gcp_catalog_without_api_returns_the_status_contract_without_calling_gcp(monkeypatch):
    monkeypatch.setattr(script, "_load_config", lambda: pytest.fail("não deve consultar o GCP"))

    result = script.collect_gcp_catalog(grid_config="g.json", device_type="TPU", fetch_gcp_api=False)

    assert result["collected"] is False and "error" not in result
    assert result["device_type"] == "TPU" and result["grid_config"] == "g.json"
    assert result["resource_path"] is None and result["communication_path"] is None


def test_collect_gcp_catalog_reports_success_and_passes_the_configured_machine(monkeypatch):
    calls = {}
    monkeypatch.setattr(script, "_load_config", lambda: {"machine_type": "zones/z/machineTypes/e2-standard-4"})
    monkeypatch.setattr(script, "_collect_gcp_catalog", lambda cfg, **kwargs: calls.update(kwargs))

    result = script.collect_gcp_catalog()

    assert result["collected"] is True and "error" not in result
    assert calls["machine_type_name"] == "e2-standard-4" and calls["gpu_count"] == 0


def test_collect_gcp_catalog_never_raises_unless_strict(monkeypatch):
    def broken():
        raise RuntimeError("sem credenciais")

    monkeypatch.setattr(script, "_load_config", broken)

    result = script.collect_gcp_catalog()

    assert result["collected"] is False and result["error"] == "sem credenciais"
    with pytest.raises(RuntimeError, match="sem credenciais"):
        script.collect_gcp_catalog(strict_no_gcp=True)
