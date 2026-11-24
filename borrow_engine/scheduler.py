"""Deterministic dependency scheduling; the model never chooses which task is ready."""

from .contracts import Plan, PlanError


SATISFIED = {"completed", "recovered"}


def next_ready_task(plan: Plan):
    """Return a pending task whose dependencies have finished, preserving plan order."""
    by_id = {task.id: task for task in plan.subtasks}
    for task in plan.subtasks:
        if task.status == "pending" and all(by_id[dep].status in SATISFIED for dep in task.depends_on):
            return task
    return None


def insert_repairs(plan: Plan, failed_id: int, repairs):
    """Give repair tasks stable IDs and unblock dependents when the last repair succeeds."""
    if not repairs:
        raise PlanError("Recovery produced no corrective tasks")
    failed = next(task for task in plan.subtasks if task.id == failed_id)
    next_id = max(task.id for task in plan.subtasks) + 1
    previous = None
    for task in repairs:
        task.id = next_id
        next_id += 1
        task.depends_on = [previous] if previous is not None else list(failed.depends_on)
        task.repair_for = None
        previous = task.id
    repairs[-1].repair_for = failed_id
    index = plan.subtasks.index(failed) + 1
    plan.subtasks[index:index] = repairs
    plan.validate()
