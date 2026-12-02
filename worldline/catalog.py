"""Task catalog consumers shared by native generation and external adapters."""

from __future__ import annotations

import json
from pathlib import Path

from worldline.storage import file_sha256


def _load_entry(path, entry):
    backend = entry.get("backend", "harbor")
    if backend == "native":
        from worldline.tasks import load_native_task

        return load_native_task(path).task
    if backend == "harbor":
        from worldline.adapters.harbor import load_task

        return load_task(path)
    raise ValueError(f"unknown catalog backend: {backend}")


def catalog_task_paths(catalog_path: Path) -> list[Path]:
    catalog_path = Path(catalog_path).resolve()
    data = json.loads(catalog_path.read_text())
    if data.get("schema_version") != "worldline.catalog/0.1":
        raise ValueError("unsupported catalog schema")
    root = (catalog_path.parent / data["root"]).resolve()
    paths = []
    for entry in data["tasks"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("catalog task path escapes its root")
        task = _load_entry(path, entry)
        if task.id != entry["id"] or task.version != entry["version"]:
            raise ValueError(f"catalog identity changed: {entry['id']}")
        if entry.get("seed", task.seed) != task.seed:
            raise ValueError("catalog seed differs from the underlying task")
        if task.split != "unspecified" and entry.get("split", task.split) != task.split:
            raise ValueError("catalog cannot override a task's declared split")
        if (
            entry.get("backend") == "native"
            and entry.get("split_group", task.metadata["split_group"]) != task.metadata["split_group"]
        ):
            raise ValueError("catalog cannot override a native source group")
        paths.append(path)
    return paths


def catalog_task_metadata(catalog_path: Path) -> dict[Path, dict]:
    paths = catalog_task_paths(catalog_path)
    data = json.loads(Path(catalog_path).read_text())
    revision = file_sha256(Path(catalog_path))
    return {
        path: {
            "split": entry.get("split", "unspecified"),
            "split_group": entry.get("split_group", entry["id"]),
            "catalog_sha256": revision,
        }
        for path, entry in zip(paths, data["tasks"], strict=True)
    }
