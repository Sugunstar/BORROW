"""Durable task progress and small, provenance-aware findings for workers."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .contracts import ExecutionLedger, Plan, SubTask


@dataclass
class ContextArtifact:
    id: str
    content: str
    source_task: int
    files: Dict[str, str] = field(default_factory=dict)  # path -> SHA256 at creation


class ContextStore:
    def __init__(self, root: Path, artifacts: Optional[List[ContextArtifact]] = None):
        self.root = root.resolve()
        self.artifacts = {item.id: item for item in (artifacts or [])}

    def _fingerprint(self, raw_path: str) -> Optional[str]:
        path = (self.root / raw_path).resolve()
        try:
            path.relative_to(self.root)
            if not path.is_file():
                return None
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except (OSError, ValueError):
            return None

    def add(self, task: SubTask, content: str) -> ContextArtifact:
        files = {}
        for raw_path in task.files:
            digest = self._fingerprint(raw_path)
            if digest:
                files[raw_path] = digest
        item = ContextArtifact(f"task_{task.id}", content.strip()[:3000], task.id, files)
        self.artifacts[item.id] = item
        return item

    def render(self, refs: List[str]) -> str:
        lines = []
        for ref in dict.fromkeys(refs):
            item = self.artifacts.get(ref)
            if not item:
                continue
            changed = [path for path, old in item.files.items() if self._fingerprint(path) != old]
            if changed:
                lines.append(f"- {ref}: stale; recheck {', '.join(changed)}")
            else:
                lines.append(f"- {ref} (task {item.source_task}): {item.content}")
        return "\n".join(lines) or "No relevant findings yet."

    def to_list(self):
        return [asdict(item) for item in self.artifacts.values()]


class TaskStore:
    """One resumable run per workspace; writes replace the previous snapshot atomically."""

    def __init__(self, path: Path):
        self.path = path

    def save(self, plan: Plan, ledger: ExecutionLedger, contexts: ContextStore) -> None:
        data = {
            "schema": 1,
            "plan": asdict(plan),
            "ledger": {"completed": ledger.completed,
                       "files_modified": sorted(ledger.files_modified),
                       "checks": ledger.checks},
            "contexts": contexts.to_list(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(str(temporary), flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(data, output, indent=2)
        os.replace(temporary, self.path)

    def load(self, request: str, root: Path):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema") != 1:
                return None
            raw = data["plan"]
            if raw.get("request") != request:
                return None
            plan = Plan(goal=raw["goal"], subtasks=[SubTask(**item) for item in raw["subtasks"]],
                        raw_response=raw.get("raw_response", ""), request=request,
                        review_status=raw.get("review_status", "pending"))
            plan.validate()
            if (all(task.status in ("completed", "recovered") for task in plan.subtasks)
                    and plan.review_status == "passed"):
                return None
            repair_targets = {task.repair_for for task in plan.subtasks if task.repair_for is not None}
            for task in plan.subtasks:
                if task.status in ("running", "skipped"):
                    task.status = "pending"  # re-run after inspecting files on resume
                elif task.status == "failed" and task.id not in repair_targets:
                    task.status = "pending"
            raw_ledger = data.get("ledger", {})
            ledger = ExecutionLedger(raw_ledger.get("completed", []),
                                     set(raw_ledger.get("files_modified", [])),
                                     raw_ledger.get("checks", []))
            contexts = ContextStore(root, [ContextArtifact(**item) for item in data.get("contexts", [])])
            return plan, ledger, contexts
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
