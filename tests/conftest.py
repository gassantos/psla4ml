"""
Fixtures compartilhadas para os testes unitários do projeto Gridsearch.
"""
import os
from unittest.mock import MagicMock

import pytest
from torch import nn

# Nenhum teste sonda o servidor de metadados do GCE; os de ``cloud_identity`` o simulam.
os.environ.setdefault("PSLA4ML_SKIP_CLOUD_PROBE", "1")
# Nem a Billing API: o preço dos testes vem só da tabela de referência ou é injetado.
os.environ.setdefault("PSLA4ML_PRICING_OFFLINE", "1")


@pytest.fixture(autouse=True)
def isolated_metrics_dir(tmp_path, monkeypatch):
    """Isola o diretório de métricas: nenhum teste grava CSVs no ``output/`` real.

    ``task_telemetry`` resolve ``METRICS_DIR`` no próprio módulo; sem isto, qualquer
    teste com o CodeCarbon real poluiria o emissions CSV consolidado.
    """
    from experiment import persistence, task_telemetry

    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    monkeypatch.setattr(persistence, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(task_telemetry, "METRICS_DIR", metrics_dir)
    return metrics_dir


class _OfflineEmissionsTracker:
    """Substituto do ``EmissionsTracker``: sem rede (geolocalização), sem threads e sem medir nada.

    O real gasta ~4 a 8 s por tarefa só em chamadas HTTP e ``join`` de threads, e os testes de
    workflow não afirmam nada sobre a energia medida. ``final_emissions_data`` fica ``None``: a
    tentativa registra energia vazia, como num ambiente sem medição.
    """

    final_emissions_data = None

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        return None

    def stop(self):
        return None


@pytest.fixture(autouse=True)
def fast_telemetry(request, monkeypatch):
    """Evita o custo fixo de telemetria real em cada tarefa dos testes (rede do CodeCarbon, sonda CUDA).

    Para usar o CodeCarbon real marque o teste com ``@pytest.mark.real_codecarbon`` ou rode a suíte com
    ``PSLA4ML_REAL_CODECARBON=1``. Testes que já injetam ``tracker_factory`` ou substituem
    ``EmissionsTracker``/``_warmup_cuda_runtime`` por conta própria não são afetados.
    """
    if os.environ.get("PSLA4ML_REAL_CODECARBON") or request.node.get_closest_marker("real_codecarbon"):
        return
    from experiment import task_telemetry

    monkeypatch.setattr(task_telemetry, "EmissionsTracker", _OfflineEmissionsTracker)
    monkeypatch.setattr(task_telemetry, "_warmup_cuda_runtime", lambda: None)


# ---------------------------------------------------------------------------
# Modelo mínimo para ser usado nos testes de otimizador, checkpoint, etc.
# ---------------------------------------------------------------------------

class TinyModel(nn.Module):
    """Modelo PyTorch mínimo — apenas um Linear — para uso nos testes."""

    def __init__(self, in_features: int = 8, out_features: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x)


@pytest.fixture
def tiny_model() -> TinyModel:
    return TinyModel()


# ---------------------------------------------------------------------------
# Fábrica de configs mock
# ---------------------------------------------------------------------------

def make_mock_config(
    optimizer: str = "adam",
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    warmup_ratio: float = 0.1,
    step_size: int = 1,
    lr_multiplier: float = 0.9,
    epoch: int = 10,
    output_time: int = 1,
    test_time: int = 1,
    model_path: str = "/tmp/models",
    model_name: str = "test_model",
    tensorboard_path: str = "/tmp/tb",
    delimiter: str = " ",
) -> MagicMock:
    """Retorna um mock de ConfigParser com os valores especificados."""
    _str = {
        ("train", "optimizer"): optimizer,
        ("output", "model_path"): model_path,
        ("output", "model_name"): model_name,
        ("output", "tensorboard_path"): tensorboard_path,
        ("output", "delimiter"): delimiter,
    }
    _float = {
        ("train", "learning_rate"): learning_rate,
        ("train", "weight_decay"): weight_decay,
        ("train", "warmup_ratio"): warmup_ratio,
        ("train", "lr_multiplier"): lr_multiplier,
    }
    _int = {
        ("train", "step_size"): step_size,
        ("train", "epoch"): epoch,
        ("output", "output_time"): output_time,
        ("output", "test_time"): test_time,
    }

    config = MagicMock()
    # Retorna valor mapeado ou string sentinela para chaves não configuradas,
    # evitando KeyError quando init_all acessa seções como ("model", "model_name").
    config.get.side_effect = lambda section, key: _str.get((section, key), f"mock_{section}_{key}")
    config.getfloat.side_effect = lambda section, key: _float[(section, key)]
    config.getint.side_effect = lambda section, key: _int[(section, key)]
    return config


@pytest.fixture
def mock_config():
    """Config padrão com optimizer=adam."""
    return make_mock_config()


@pytest.fixture
def bert_adam_config():
    """Config com optimizer=bert_adam e warmup_ratio=0.1."""
    return make_mock_config(optimizer="bert_adam", learning_rate=2e-5, weight_decay=0.01)
