"""Identidade da nuvem (ambiente, provedor, tipo de instância, região e zona) da execução."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from experiment import helpers

ENV_NAMES = (
    "PSLA4ML_ENVIRONMENT_TYPE", "PSLA4ML_PROVIDER", "PSLA4ML_INSTANCE_TYPE", "PSLA4ML_REGION", "PSLA4ML_ZONE",
    "COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION", "GOOGLE_CLOUD_PROJECT", "GCP_PROJECT",
    "K_SERVICE", "FUNCTION_TARGET", "GAE_ENV", "AWS_EXECUTION_ENV", "AWS_REGION", "AWS_DEFAULT_REGION",
    "WEBSITE_SITE_NAME", "FUNCTIONS_WORKER_RUNTIME", "AZURE_HTTP_USER_AGENT", "IDENTITY_ENDPOINT",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(helpers.SKIP_CLOUD_PROBE_ENV, raising=False)
    helpers.cloud_identity.cache_clear()
    yield
    helpers.cloud_identity.cache_clear()


def _metadata(monkeypatch, values):
    """Simula o servidor de metadados; ``values`` vazio simula máquina fora do GCE."""
    calls = []

    def fake(path):
        calls.append(path)
        return values.get(path)

    monkeypatch.setattr(helpers, "_read_gce_metadata", fake)
    return calls


GCE = {"zone": "projects/123/zones/us-west4-a", "machine-type": "projects/123/machineTypes/g2-standard-12"}


def test_gce_vm_is_identified_from_the_metadata_server(monkeypatch):
    _metadata(monkeypatch, GCE)

    assert helpers.cloud_identity() == {
        "environment_type": "GCP_STD", "provider": "gcp", "instance_type": "g2-standard-12",
        "region": "us-west4", "zone": "us-west4-a", "cloud_identity_source": "metadata",
    }


def test_colab_keeps_its_type_and_gets_the_underlying_vm_zone(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-1")
    _metadata(monkeypatch, GCE)

    identity = helpers.cloud_identity()

    assert identity["environment_type"] == "COLAB" and identity["provider"] == "gcp"
    assert identity["zone"] == "us-west4-a" and identity["instance_type"] == "g2-standard-12"


def test_colab_without_metadata_has_no_invented_zone(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-1")
    _metadata(monkeypatch, {})

    assert helpers.cloud_identity() == {
        "environment_type": "COLAB", "provider": "gcp", "instance_type": None,
        "region": None, "zone": None, "cloud_identity_source": "detected",
    }


def test_local_machine_is_marked_local(monkeypatch):
    _metadata(monkeypatch, {})

    assert helpers.cloud_identity() == {
        "environment_type": "LOCAL", "provider": "local", "instance_type": None,
        "region": None, "zone": None, "cloud_identity_source": "detected",
    }


def test_declared_values_win_over_metadata(monkeypatch):
    monkeypatch.setenv("PSLA4ML_ZONE", "us-central1-b")
    monkeypatch.setenv("PSLA4ML_INSTANCE_TYPE", "ct5lp-hightpu-1t")
    monkeypatch.setenv("PSLA4ML_ENVIRONMENT_TYPE", "GCP_STD")
    calls = _metadata(monkeypatch, GCE)

    identity = helpers.cloud_identity()

    assert identity["zone"] == "us-central1-b" and identity["region"] == "us-central1"
    assert identity["instance_type"] == "ct5lp-hightpu-1t" and identity["environment_type"] == "GCP_STD"
    assert identity["cloud_identity_source"] == "env"
    assert calls == []  # zona e instância declaradas: nada a sondar


def test_probe_is_skipped_with_the_skip_variable(monkeypatch):
    monkeypatch.setenv(helpers.SKIP_CLOUD_PROBE_ENV, "1")
    calls = _metadata(monkeypatch, GCE)

    assert helpers.cloud_identity()["zone"] is None
    assert calls == []


def test_identity_is_probed_once_per_process(monkeypatch):
    calls = _metadata(monkeypatch, GCE)

    helpers.cloud_identity()
    helpers.cloud_identity()

    assert calls == ["zone", "machine-type"]


def test_aws_is_reported_with_its_own_provider(monkeypatch):
    monkeypatch.setenv("AWS_EXECUTION_ENV", "AWS_ECS_FARGATE")
    _metadata(monkeypatch, {})

    identity = helpers.cloud_identity()

    assert identity["environment_type"] == "AWS" and identity["provider"] == "aws"


@pytest.mark.parametrize("zone, region", [("us-west4-a", "us-west4"), ("europe-west1-d", "europe-west1"), ("estranha", None)])
def test_region_is_derived_from_the_full_zone(monkeypatch, zone, region):
    monkeypatch.setenv("PSLA4ML_ZONE", zone)
    monkeypatch.setenv("PSLA4ML_INSTANCE_TYPE", "n2-standard-24")

    assert helpers.cloud_identity()["region"] == region


def test_execution_context_carries_the_cloud_columns(monkeypatch):
    _metadata(monkeypatch, GCE)

    context = helpers.execution_context()

    assert {"environment_type", "provider", "instance_type", "region", "zone", "cloud_identity_source"} <= set(context)
    assert context["zone"] == "us-west4-a"


class _MetadataHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.headers.get("Metadata-Flavor") != "Google":
            self.send_response(403)
            self.end_headers()
            return
        body = {"/zone": "projects/1/zones/us-west4-a"}.get(self.path.removeprefix("/computeMetadata/v1/instance"))
        self.send_response(200 if body else 404)
        self.end_headers()
        self.wfile.write((body or "").encode())

    def log_message(self, *args):
        pass


def test_read_gce_metadata_sends_the_flavor_header_and_tolerates_failures(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _MetadataHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(helpers, "_METADATA_BASE_URL", f"http://127.0.0.1:{server.server_port}/computeMetadata/v1/instance/")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # o proxy do sistema não pode interferir

        assert helpers._read_gce_metadata("zone") == "projects/1/zones/us-west4-a"
        assert helpers._read_gce_metadata("machine-type") is None  # 404
    finally:
        server.shutdown()
        server.server_close()

    # Servidor encerrado: a conexão é recusada e o resultado é None, sem exceção.
    assert helpers._read_gce_metadata("zone") is None
