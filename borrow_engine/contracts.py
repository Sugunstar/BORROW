"""Typed boundaries between Borrow's planner, workers, and orchestrator."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


class PlanError(ValueError):
    """The planner did not produce a usable execution plan."""


@dataclass
class AgentResult:
    status: str  # completed, incomplete, interrupted, error
    text: str
    actions: List[str] = field(default_factory=list)
    reason: str = ""

    @property
    def success(self) -> bool:
        return self.status == "completed"

    def __iter__(self):
        """Preserve older integrations that unpack (text, success, actions)."""
        return iter((self.text, self.success, self.actions))


@dataclass
class SubTask:
    id: int
    title: str
    description: str
    files: List[str] = field(default_factory=list)
    verification: Optional[str] = None
    status: str = "pending"
    summary: Optional[str] = None
    executed_actions: List[str] = field(default_factory=list)
    error: Optional[str] = None
    role: str = "coder"  # explorer, coder, verifier
    depends_on: List[int] = field(default_factory=list)
    acceptance: List[str] = field(default_factory=list)
    context_refs: List[str] = field(default_factory=list)
    repair_for: Optional[int] = None


@dataclass
class Plan:
    goal: str
    subtasks: List[SubTask] = field(default_factory=list)
    raw_response: str = ""
    request: str = ""
    review_status: str = "pending"  # pending, passed, failed, invalid

    def validate(self) -> None:
        if not self.subtasks:
            raise PlanError("Plan has no tasks")
        ids = [task.id for task in self.subtasks]
        if len(ids) != len(set(ids)):
            raise PlanError("Plan has duplicate task IDs")
        known = set(ids)
        for task in self.subtasks:
            if not task.title.strip() or not task.description.strip():
                raise PlanError(f"Task {task.id} needs a title and instructions")
            if task.role not in {"explorer", "coder", "verifier"}:
                raise PlanError(f"Task {task.id} has unknown role {task.role!r}")
            if task.id in task.depends_on or any(dep not in known for dep in task.depends_on):
                raise PlanError(f"Task {task.id} has an invalid dependency")
            if task.repair_for is not None and task.repair_for not in known:
                raise PlanError(f"Task {task.id} refers to an unknown repair target")
        visiting, visited = set(), set()
        by_id = {task.id: task for task in self.subtasks}

        def visit(task_id):
            if task_id in visiting:
                raise PlanError("Plan contains a dependency cycle")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dep in by_id[task_id].depends_on:
                visit(dep)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in ids:
            visit(task_id)


@dataclass
class ExecutionLedger:
    completed: List[Dict[str, Any]] = field(default_factory=list)
    files_modified: Set[str] = field(default_factory=set)
    checks: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, subtask: SubTask, summary: str, actions: List[str]):
        self.completed.append({
            "id": subtask.id, "title": subtask.title, "summary": summary,
            "actions": actions, "files": subtask.files,
        })
        self.files_modified.update(subtask.files)

    def record_check(self, subtask: SubTask, command: str, result: "VerificationResult"):
        self.checks.append({"task_id": subtask.id, "command": command,
                            "status": result.status, "attempts": result.attempts,
                            "output": result.output[-1200:]})

    def render(self) -> str:
        if not self.completed:
            return "No previous steps executed yet."
        lines = ["Previous completed steps in this plan:"]
        for item in self.completed:
            files_str = f" (files: {', '.join(item['files'])})" if item["files"] else ""
            lines.append(f"- Step {item['id']} ({item['title']}){files_str}: {item['summary']}")
        if self.files_modified:
            lines.append(f"Files modified so far: {', '.join(sorted(self.files_modified))}")
        for check in self.checks:
            lines.append(f"- Verification for task {check['task_id']}: {check['command']} -> "
                         f"{check['status']} ({check['attempts']} attempt(s))\n"
                         f"  {check['output'][:400]}")
        return "\n".join(lines)


@dataclass
class VerificationResult:
    status: str  # passed, skipped, unverified, failed, interrupted, error
    output: str = ""
    attempts: int = 0
    correction_actions: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status in ("passed", "skipped")


@dataclass
class AuditResult:
    passed: bool
    findings: List[str] = field(default_factory=list)
    status: str = "valid"  # valid or invalid; invalid is a review failure, not a code finding
