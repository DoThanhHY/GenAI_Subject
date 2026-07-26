from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ModelRegistry:
    def __init__(self, registry_path: str | Path) -> None:
        self.path = Path(registry_path)

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"models": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def register(self, entry: dict[str, Any]) -> None:
        registry = self.load()
        models = registry.setdefault("models", [])
        models = [item for item in models if item.get("id") != entry.get("id")]
        models.append(entry)
        registry["models"] = models
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    def production_model(self, task: str, language: str) -> dict[str, Any] | None:
        for model in self.load().get("models", []):
            if (
                model.get("task") == task
                and model.get("language") == language
                and model.get("status") == "production"
            ):
                return model
        return None
