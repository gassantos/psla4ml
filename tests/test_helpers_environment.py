"""Testes de detecção e normalização de ambiente de execução."""

import pytest

from experiment.helpers import detect_execution_environment, normalize_environment_label


def test_normalize_environment_label_maps_supported_values():
    assert normalize_environment_label("local") == "LOCAL"
    assert normalize_environment_label("CoLaB") == "COLAB"
    assert normalize_environment_label("gcp") == "GCP"
    assert normalize_environment_label("azure") == "AZURE"
    assert normalize_environment_label("aws") == "AWS"
    assert normalize_environment_label("") == "LOCAL"


def test_detect_execution_environment_defaults_to_local(monkeypatch):
    for key in (
        "COLAB_RELEASE_TAG",
        "COLAB_GPU",
        "COLAB_BACKEND_VERSION",
        "WEBSITE_SITE_NAME",
        "FUNCTIONS_WORKER_RUNTIME",
        "AZURE_HTTP_USER_AGENT",
        "IDENTITY_ENDPOINT",
        "GOOGLE_CLOUD_PROJECT",
        "GCP_PROJECT",
        "K_SERVICE",
        "FUNCTION_TARGET",
        "GAE_ENV",
        "AWS_EXECUTION_ENV",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "LAMBDA_TASK_ROOT",
        "ECS_CONTAINER_METADATA_URI",
        "ECS_CONTAINER_METADATA_URI_V4",
    ):
        monkeypatch.delenv(key, raising=False)

    assert detect_execution_environment() == "LOCAL"


def test_detect_execution_environment_prioritizes_colab(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-test")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")

    assert detect_execution_environment() == "COLAB"


def test_execution_context_reports_detected_environment_and_machine(monkeypatch):
    for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-x")
    monkeypatch.setenv("PSLA4ML_MACHINE_NAME", "host-42")

    from experiment.helpers import execution_context

    context = execution_context()

    assert context.items() >= {
        "selected_environment": "host-42",
        "configured_environment": "COLAB",
        "resource_machine_name": "host-42",
    }.items()
    assert {
        "cpu_count", "gpu_count", "gpu_model", "vram_total_gb", "tpu_count", "tpu_model",
        "ram_total_gb", "ram_available_gb", "disk_total_gb", "disk_free_gb",
    } <= set(context)


def test_hardware_info_reports_cpu_gpu_and_output_disk(monkeypatch):
    from experiment import helpers

    helpers._static_hardware.cache_clear()
    monkeypatch.setattr(helpers.psutil, "cpu_count", lambda logical=True: 12)
    monkeypatch.setattr(helpers.shutil, "disk_usage", lambda _path: type("U", (), {
        "total": 500 * 1024 ** 3, "free": 125.5 * 1024 ** 3,
    })())
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda _i: "NVIDIA T4")
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda _i: type("P", (), {"total_memory": 16 * 1024 ** 3})()
    )
    monkeypatch.setattr(helpers.psutil, "virtual_memory", lambda: type("M", (), {
        "total": 64 * 1024 ** 3, "available": 40.25 * 1024 ** 3,
    })())
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.delenv("PJRT_DEVICE", raising=False)
    monkeypatch.delenv("COLAB_TPU_ADDR", raising=False)
    helpers._tpu_hardware.cache_clear()

    try:
        info = helpers.hardware_info()
    finally:
        helpers._static_hardware.cache_clear()
        helpers._tpu_hardware.cache_clear()

    assert info == {
        "cpu_count": 12, "gpu_count": 2, "gpu_model": "NVIDIA T4", "vram_total_gb": 32.0,
        "tpu_count": 0, "tpu_model": None,
        "ram_total_gb": 64.0, "ram_available_gb": 40.25,
        "disk_total_gb": 500.0, "disk_free_gb": 125.5,
    }


def test_hardware_info_without_cuda_has_no_gpu(monkeypatch):
    from experiment import helpers

    helpers._static_hardware.cache_clear()
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    try:
        info = helpers.hardware_info()
    finally:
        helpers._static_hardware.cache_clear()

    assert info["gpu_count"] == 0 and info["gpu_model"] is None and info["vram_total_gb"] is None
    assert info["cpu_count"] >= 1 and info["disk_total_gb"] > 0
    assert 0 < info["ram_available_gb"] <= info["ram_total_gb"]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"TPU_ACCELERATOR_TYPE": "v5litepod-8"}, (8, "v5e-8")),
        ({"TPU_ACCELERATOR_TYPE": "v2-8"}, (8, "v2-8")),
        ({"TPU_ACCELERATOR_TYPE": "V6e-1"}, (1, "v6e-1")),
        ({"PJRT_DEVICE": "TPU"}, (None, None)),  # TPU sinalizada, tipo desconhecido: não inventa
        ({"TPU_ACCELERATOR_TYPE": "formato-estranho"}, (None, None)),
        ({}, (0, None)),
    ],
)
def test_tpu_hardware_is_read_from_the_environment_only(monkeypatch, env, expected):
    from experiment import helpers

    for key in ("TPU_ACCELERATOR_TYPE", "PJRT_DEVICE", "COLAB_TPU_ADDR"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    helpers._tpu_hardware.cache_clear()

    try:
        assert helpers._tpu_hardware() == expected
    finally:
        helpers._tpu_hardware.cache_clear()
