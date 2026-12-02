"""Domain-independent contracts for data sources and task generators."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SourceRecord:
    id: str
    kind: str
    uri: str
    revision: str
    split: str
    split_group: str
    episode_id: str | None = None
    scene_id: str | None = None
    evidence: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("id", "kind", "uri", "revision", "split_group"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"source {name} must be a non-empty string")
        if self.revision.lower() in {"latest", "main", "master", "head"}:
            raise ValueError("source revision must be pinned, not a moving reference")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("sources require an explicit train/validation/test split")
        for name in ("episode_id", "scene_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"source {name} must be a non-empty string when declared")
        if not isinstance(self.evidence, dict) or not isinstance(self.metadata, dict):
            raise ValueError("source evidence and metadata must be objects")
        fingerprint(self.metadata)

    @property
    def identity(self):
        return self.uri, self.revision, self.episode_id


@dataclass(frozen=True)
class GenerationRequest:
    task_id: str
    seed: int
    split: str
    source: SourceRecord
    parameters: Mapping[str, Any]
    initialization: Mapping[str, str]
    budgets: Mapping[str, int]
    base_dir: Path
    provenance: Mapping[str, Any]


@dataclass(frozen=True)
class TaskGenerator:
    name: str
    domain: str
    version: str
    build: Callable[[GenerationRequest, Path], None]
    inputs: Callable[[Mapping[str, Any], Path], Mapping[str, str]]
    source_kinds: tuple[str, ...] = ()
    contract_version: str = "worldline.task_generator/0.1"
