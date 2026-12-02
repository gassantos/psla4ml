"""FLOPs de inferência por amostragem de batches, para ``total_gflops`` das tarefas de inferência."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from torch.profiler import ProfilerActivity, profile, record_function

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_BATCHES = 3

# Origem do ``total_gflops`` (coluna ``gflops_source`` do experiment_summary).
GFLOPS_SOURCE_FULL_STEP = "profiled_full_step"  # treino: forward + backward + otimizador, extrapolado pelos passos
GFLOPS_SOURCE_EXTRAPOLATED = "profiled_extrapolated"  # só forward, extrapolado (inferência e treino antigo)
GFLOPS_SOURCE_SAMPLED = "profiled_sampled"  # só os batches perfilados, sem extrapolar (limite inferior)
GFLOPS_SOURCE_ESTIMATED = "estimated"  # fórmula analítica, sem medição
GFLOPS_SOURCE_CPU_TIME = "cpu_time_equivalent"  # tempo de CPU × GFLOP/s sustentado da CPU


def profiling_path_for(result_path: str | Path) -> Path:
    """Arquivo de FLOPs gravado ao lado do resultado de uma tarefa de inferência."""
    result_path = Path(result_path)
    return result_path.with_name(result_path.name + ".profiling.json")


class BatchFlopsProfiler:
    """Mede os FLOPs dos primeiros batches e extrapola para o total, como no treino.

    Só operações com FLOPs registrados no ``torch.profiler`` (matmul, convolução etc.) entram.
    Em XLA o profiler não é usado: ``summary`` devolve ``None`` e a tarefa fica sem a medição.
    """

    def __init__(self, device: Any, sample_batches: int = DEFAULT_SAMPLE_BATCHES) -> None:
        self._enabled = getattr(device, "type", None) != "xla"
        self._cuda = getattr(device, "type", None) == "cuda"
        self._sample_batches = sample_batches
        self._flops: list[float] = []

    @contextmanager
    def batch(self, step: int) -> Iterator[None]:
        """Envolve o forward de um batch; só os ``sample_batches`` primeiros são perfilados."""
        if not self._enabled or step >= self._sample_batches:
            yield
            return
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self._cuda else [])
        with profile(activities=activities, record_shapes=True, with_flops=True) as prof:  # noqa: SIM117
            with record_function("inference_batch"):
                yield
        self._flops.append(float(sum(evt.flops for evt in prof.key_averages() if evt.flops > 0)))

    def summary(self, total_batches: int) -> dict[str, Any] | None:
        """FLOPs médios por batch e total extrapolado; ``None`` se nenhum batch foi perfilado."""
        if not self._flops:
            return None
        avg_gflops = sum(self._flops) / len(self._flops) / 1e9
        return {
            "avg_gflops_per_batch": avg_gflops,
            "profiled_batches": len(self._flops),
            "actual_batches": total_batches,
            "total_gflops": avg_gflops * total_batches,
            "gflops_source": GFLOPS_SOURCE_EXTRAPOLATED,
        }

    def write(self, path: str | Path | None, total_batches: int) -> Path | None:
        """Grava o resumo em ``path``; sem caminho ou sem medição, não faz nada."""
        summary = self.summary(total_batches)
        if path is None or summary is None:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(
            "Inferência perfilada: %.3f GFLOPs/batch × %d batches = %.1f GFLOPs",
            summary["avg_gflops_per_batch"], total_batches, summary["total_gflops"],
        )
        return path


def read_inference_profile(result_path: str | Path) -> dict[str, float | str]:
    """Campos de ``resources`` (``total_gflops``, ``avg_gflops_per_batch``, ``gflops_source``) de uma inferência.

    Vazio quando o arquivo não existe ou é ilegível (ex.: XLA, execução anterior ao perfil).
    """
    try:
        data = json.loads(profiling_path_for(result_path).read_text(encoding="utf-8"))
        return {
            "total_gflops": float(data["total_gflops"]),
            "avg_gflops_per_batch": float(data["avg_gflops_per_batch"]),
            "gflops_source": str(data.get("gflops_source", GFLOPS_SOURCE_EXTRAPOLATED)),
        }
    except (OSError, ValueError, TypeError, KeyError):
        return {}
