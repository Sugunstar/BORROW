"""Strict plan decoding with a legacy lenient parser for older callers."""

import json
import re
from typing import List

from .contracts import Plan, PlanError, SubTask


def parse_plan_json(raw: str, fallback_goal: str = "", strict=False) -> Plan:
    """Parse model output into a Plan object with robust fallback extraction."""
    if not raw or not raw.strip():
        if strict:
            raise PlanError("Planner returned no text")
        goal = fallback_goal or "Accomplish task"
        return Plan(goal=goal, subtasks=[SubTask(id=1, title=goal[:60], description=goal)])

    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = m.group(1) if m else text

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = candidate[start:end+1]

    data = None
    try:
        data = json.loads(candidate)
    except Exception:
        cleaned = re.sub(r",\s*([\}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except Exception:
            pass

    if isinstance(data, dict) and "subtasks" in data and isinstance(data["subtasks"], list):
        goal = str(data.get("goal") or fallback_goal or "Accomplish task").strip()
        subtasks = []
        for i, item in enumerate(data["subtasks"], 1):
            if strict and not isinstance(item, dict):
                raise PlanError(f"Task {i} must be a JSON object")
            if isinstance(item, dict):
                if strict:
                    needed = {"id", "title", "description", "role", "depends_on", "acceptance",
                              "context_refs", "files", "verification"}
                    missing = sorted(needed - set(item))
                    if missing:
                        raise PlanError(f"Task {i} is missing: {', '.join(missing)}")
                    if item["id"] != i:
                        raise PlanError(f"Task {i} must use ID {i}")
                # IDs are internal checklist positions; model-provided IDs may be
                # duplicated, missing, or non-numeric.
                tid = i
                title = str(item.get("title") or f"Step {tid}").strip()
                desc = str(item.get("description") or item.get("instructions") or title).strip()
                raw_files = item.get("files") or []
                files = [str(f).strip() for f in raw_files if f] if isinstance(raw_files, list) else []
                verif = str(item["verification"]).strip() if item.get("verification") else None
                role = str(item.get("role") or "coder").strip()
                deps = item.get("depends_on", [i-1] if i > 1 else [])
                if not isinstance(deps, list) or any(not isinstance(dep, int) for dep in deps):
                    raise PlanError(f"Task {tid} has malformed dependencies")
                acceptance = item.get("acceptance") or []
                refs = item.get("context_refs") or []
                if not isinstance(acceptance, list) or not isinstance(refs, list):
                    raise PlanError(f"Task {tid} has malformed acceptance or context refs")
                if strict and not any(isinstance(x, str) and x.strip() for x in acceptance):
                    raise PlanError(f"Task {tid} needs an observable acceptance criterion")
                subtasks.append(SubTask(id=tid, title=title, description=desc, files=files,
                                        verification=verif, role=role, depends_on=deps,
                                        acceptance=[str(x) for x in acceptance],
                                        context_refs=[str(x) for x in refs]))
        if subtasks:
            plan = Plan(goal=goal, subtasks=subtasks, raw_response=raw)
            plan.validate()
            return plan

    if strict:
        raise PlanError("Planner did not return a valid JSON plan with tasks")

    lines = raw.splitlines()
    subtasks = []
    step_pattern = re.compile(r"^(?:Step\s*)?(\d+)[\.\:\)]\s*(.+)$", re.IGNORECASE)
    for line in lines:
        sm = step_pattern.match(line.strip())
        if sm:
            tid = int(sm.group(1))
            stitle = sm.group(2).strip()
            subtasks.append(SubTask(id=tid, title=stitle[:60], description=stitle))

    if subtasks:
        return Plan(goal=fallback_goal or "Accomplish task", subtasks=subtasks, raw_response=raw)

    goal = fallback_goal or "Accomplish task"
    return Plan(goal=goal, subtasks=[SubTask(id=1, title=goal[:60], description=goal)], raw_response=raw)


def parse_replan_json(raw: str, start_id: int = 2) -> List[SubTask]:
    """Parse re-plan output into revised SubTasks."""
    if not raw or not raw.strip():
        return []

    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = m.group(1) if m else text

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = candidate[start:end+1]

    data = None
    try:
        data = json.loads(candidate)
    except Exception:
        cleaned = re.sub(r",\s*([\}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except Exception:
            pass

    items = []
    if isinstance(data, dict):
        items = data.get("revised_subtasks") or data.get("subtasks") or []

    subtasks = []
    if isinstance(items, list):
        for i, item in enumerate(items, start_id):
            if isinstance(item, dict):
                tid = i
                title = str(item.get("title") or f"Step {tid}").strip()
                desc = str(item.get("description") or item.get("instructions") or title).strip()
                raw_files = item.get("files") or []
                files = [str(f).strip() for f in raw_files if f] if isinstance(raw_files, list) else []
                verif = str(item["verification"]).strip() if item.get("verification") else None
                subtasks.append(SubTask(id=tid, title=title, description=desc, files=files, verification=verif))
    return subtasks
