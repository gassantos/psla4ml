"""FLOPs de inferência por amostragem de batches, para ``total_gflops`` das tarefas de inferência."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_BATCHES = 3

# Origem do ``total_gflops`` (coluna ``gflops_source`` do experiment_summary).
GFLOPS_SOURCE_FULL_STEP = "profiled_full_step"  # treino: forward + backward + otimizador, extrapolado pelos passos
GFLOPS_SOURCE_EXTRAPOLATED = "profiled_extrapolated"  # só forward, extrapolado (inferência e treino antigo)
GFLOPS_SOURCE_SAMPLED = "profiled_sampled"  # só os batches perfilados, sem extrapolar (limite inferior)
GFLOPS_SOURCE_ESTIMATED = "estimated"  # fórmula analítica, sem medição
GFLOPS_SOURCE_CPU_TIME = "cpu_time_equivalent"  # tempo de CPU × GFLOP/s sustentado da CPU
# TPU/XLA: o profiler não conta FLOPs no dispositivo; mede-se uma cópia do modelo na CPU do host.
GFLOPS_SOURCE_PROXY_FULL_STEP = "profiled_proxy_full_step"  # treino: forward + backward da cópia, extrapolado
GFLOPS_SOURCE_PROXY_EXTRAPOLATED = "profiled_proxy_extrapolated"  # inferência: forward da cópia, extrapolado


def profiling_path_for(result_path: str | Path) -> Path:
    """Arquivo de FLOPs gravado ao lado do resultado de uma tarefa de inferência."""
    result_path = Path(result_path)
    return result_path.with_name(result_path.name + ".profiling.json")


def _xla_process() -> tuple[int, bool]:
    """``(world_size, é_o_processo_mestre)`` do runtime XLA; ``(1, True)`` se ele não está disponível."""
    try:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr

        return max(int(xr.world_size()), 1), bool(xm.is_master_ordinal(local=False))
    except Exception:  # noqa: BLE001
        return 1, True


class CpuProxyProfiler:
    """FLOPs de um modelo em TPU/XLA medidos numa cópia dele na CPU do host.

    O ``torch.profiler`` não registra FLOPs de operações executadas no XLA. O custo em FLOPs depende
    das formas dos tensores, não do dispositivo; por isso os primeiros batches rodam, uma vez, numa
    cópia do modelo na CPU, sob o profiler. Só o processo mestre mede (os demais não gastam RAM do host
    com a cópia) e o total é escalado por ``world_size``, pois cada réplica processa o seu shard.

    ``forward(modelo_cpu, batch_cpu)`` roda o passo a medir: no treino, forward + backward; na
    inferência, o forward. Qualquer falha desliga o perfil e a tarefa segue sem a medição.
    """

    def __init__(
        self, model: Any, forward: Callable[[Any, dict[str, Any]], Any],
        sample_batches: int = DEFAULT_SAMPLE_BATCHES,
    ) -> None:
        self.world_size, self.primary = _xla_process()
        self._model = model
        self._forward = forward
        self._sample_batches = sample_batches
        self._shadow: Any = None
        self._failed = False
        self.measured_batches = 0

    def measure(self, step: int, batch: dict[str, Any]) -> float | None:
        """FLOPs do ``batch`` (um passo, uma réplica); ``None`` fora da amostra, fora do mestre ou com falha."""
        if not self.primary or self._failed or step >= self._sample_batches:
            return None
        try:
            if self._shadow is None:
                self._shadow = copy.deepcopy(self._model).to("cpu")
            cpu_batch = {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:  # noqa: SIM117
                with record_function("proxy_step"):
                    self._forward(self._shadow, cpu_batch)
            flops = float(sum(evt.flops for evt in prof.key_averages() if evt.flops > 0))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Perfil de FLOPs em TPU (cópia na CPU) desligado: %s", exc)
            self._failed, self._shadow = True, None
            return None
        self.measured_batches += 1
        return flops


class BatchFlopsProfiler:
    """Mede os FLOPs dos primeiros batches e extrapola para o total, como no treino.

    Só operações com FLOPs registrados no ``torch.profiler`` (matmul, convolução etc.) entram.
    Em XLA o profiler não conta FLOPs no dispositivo: com ``model`` e ``shadow_forward`` a medição vem
    de uma cópia do modelo na CPU (:class:`CpuProxyProfiler`); sem eles, ``summary`` devolve ``None``.
    """

    def __init__(
        self, device: Any, sample_batches: int = DEFAULT_SAMPLE_BATCHES, *,
        model: Any = None, shadow_forward: Callable[[Any, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._enabled = getattr(device, "type", None) != "xla"
        self._cuda = getattr(device, "type", None) == "cuda"
        self._sample_batches = sample_batches
        self._flops: list[float] = []
        self._proxy: CpuProxyProfiler | None = None
        if not self._enabled and model is not None and shadow_forward is not None:
            def forward(shadow: Any, batch: dict[str, Any]) -> Any:
                with torch.no_grad():
                    return shadow_forward(shadow, batch)

            self._proxy = CpuProxyProfiler(model, forward, sample_batches)

    @contextmanager
    def batch(self, step: int, data: dict[str, Any] | None = None) -> Iterator[None]:
        """Envolve o forward de um batch; só os ``sample_batches`` primeiros são perfilados.

        ``data`` é o batch, necessário só no modo XLA (cópia na CPU).
        """
        if not self._enabled or step >= self._sample_batches:
            yield
            if self._proxy is not None and data is not None:
                flops = self._proxy.measure(step, data)
                if flops is not None:
                    self._flops.append(flops)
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
        world_size = self._proxy.world_size if self._proxy is not None else 1
        return {
            "avg_gflops_per_batch": avg_gflops,
            "profiled_batches": len(self._flops),
            "actual_batches": total_batches,
            "world_size": world_size,
            "total_gflops": avg_gflops * total_batches * world_size,
            "gflops_source": GFLOPS_SOURCE_PROXY_EXTRAPOLATED if self._proxy is not None else GFLOPS_SOURCE_EXTRAPOLATED,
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
