"""Tamanho em disco dos artefatos de uma tentativa e volume de dados do workflow (D6).

``artifact_size_mb`` é o que a tentativa produziu e teria de ser transferido entre ambientes;
``comm_data_gb`` é o volume do workflow inteiro: dataset + artefatos distintos. Ambos são medidos
nos arquivos que os artefatos declaram; caminhos que não existem (URIs remotas, nomes lógicos,
arquivos apagados) ficam fora e nunca contam como zero.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_MB = 1024 * 1024
_EPOCH_CHECKPOINT = re.compile(r"^(\d+)\.pkl$")
_DATASET_KEYS = frozenset({"dataset"})  # já contado em ``dataset_size_mb``


def artifact_paths(artifacts: Mapping[str, Any] | None) -> list[str]:
    """Caminhos declarados em ``artifacts``: strings com separador ou dicionários com ``uri``.

    Nomes sem separador (ex.: ``result_config_name``) não são caminhos. O artefato ``dataset`` fica
    de fora, porque o dataset entra por ``dataset_size_mb``.
    """
    paths: list[str] = []
    for key, value in (artifacts or {}).items():
        if key in _DATASET_KEYS:
            continue
        candidate = value.get("uri") if isinstance(value, Mapping) else value
        if isinstance(candidate, (str, os.PathLike)) and re.search(r"[\\/]", str(candidate)):
            paths.append(str(candidate))
    return list(dict.fromkeys(paths))


def _directory_bytes(directory: Path) -> int | None:
    """Bytes de um diretório; de ``<n>.pkl`` por época conta só o último (o que se transfere)."""
    files = [entry for entry in directory.rglob("*") if entry.is_file()]
    if not files:
        return None
    epochs = {f: int(m.group(1)) for f in files if f.parent == directory and (m := _EPOCH_CHECKPOINT.match(f.name))}
    if epochs:
        latest = max(epochs, key=epochs.__getitem__)
        files = [f for f in files if f not in epochs or f == latest]
    return sum(f.stat().st_size for f in files)


def path_size_mb(path: str) -> float | None:
    """MB do arquivo ou diretório; ``None`` se não existe, está vazio ou não pode ser lido."""
    try:
        target = Path(path)
        if target.is_file():
            return target.stat().st_size / _MB
        if target.is_dir():
            size = _directory_bytes(target)
            return None if size is None else size / _MB
    except OSError:
        return None
    return None


def total_size_mb(paths: Iterable[str], cache: dict[str, float | None] | None = None) -> float | None:
    """Soma dos tamanhos dos ``paths`` que existem; ``None`` se nenhum pôde ser medido."""
    cache = cache if cache is not None else {}
    sizes = []
    for path in paths:
        if path not in cache:
            cache[path] = path_size_mb(path)
        if cache[path] is not None:
            sizes.append(cache[path])
    return sum(sizes) if sizes else None


def comm_data_gb(dataset_size_mb: Any, artifact_sizes_mb: Iterable[float | None]) -> float | None:
    """Volume do workflow em GB: dataset + artefatos distintos já medidos; ``None`` sem nenhum dado.

    Com só uma das partes conhecida, o valor é um limite inferior.
    """
    try:
        dataset = float(dataset_size_mb) if dataset_size_mb not in (None, "") else None
    except (TypeError, ValueError):
        dataset = None
    parts = [size for size in [dataset, *artifact_sizes_mb] if size is not None]
    return sum(parts) / 1024 if parts else None
