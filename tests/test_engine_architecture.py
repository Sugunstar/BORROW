"""Regression tests for the planner/worker/orchestrator boundaries."""

import json

import pytest

import borrow
from borrow_engine.contracts import ExecutionLedger, Plan, PlanError, SubTask
from borrow_engine.scheduler import next_ready_task
from borrow_engine.state import ContextStore, TaskStore


def test_planner_repairs_malformed_response_instead_of_running_one_large_task(monkeypatch):
    replies = iter(["I will handle everything", json.dumps({"goal": "Build API", "subtasks": [
        {"id": 1, "title": "Inspect", "description": "Find patterns", "role": "explorer",
         "depends_on": [], "acceptance": ["Relevant files identified"], "context_refs": [],
         "files": [], "verification": None},
        {"id": 2, "title": "Implement", "description": "Build API", "role": "coder", "depends_on": [1],
         "acceptance": ["API responds"], "context_refs": ["task_1"],
         "files": ["server.py"], "verification": None},
    ]})])
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: (next(replies), "stop", []))
    plan = borrow.decompose_task("Build an API in logical stages with dependencies")
    assert [task.role for task in plan.subtasks] == ["explorer", "coder"]
    assert plan.subtasks[1].depends_on == [1]


def test_planner_stops_when_invalid_response_repeats(monkeypatch):
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: ("not a plan", "stop", []))
    with pytest.raises(PlanError, match="repeated an invalid plan"):
        borrow.decompose_task("Build a multi-stage API")


def test_planner_repairs_missing_test_command(monkeypatch):
    def payload(command):
        return json.dumps({"goal": "Build", "subtasks": [{
            "id": 1, "title": "Implement", "description": "Build it", "role": "coder",
            "depends_on": [], "acceptance": ["Works"], "context_refs": [],
            "files": ["app.py"], "verification": command}]})

    replies = iter([payload(None), payload("python3 -m unittest discover -s tests")])
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: (next(replies), "stop", []))
    plan = borrow.decompose_task("Build a small API and run tests")
    assert plan.subtasks[0].verification == "python3 -m unittest discover -s tests"


def test_read_only_worker_cannot_write_even_with_textual_tool_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = borrow.execute_tool("write_file", {"path": "surprise.py", "content": "x"},
                                 auto_approve=True, role="explorer")
    assert "cannot use write_file" in result
    assert not (tmp_path / "surprise.py").exists()
    assert {item["function"]["name"] for item in borrow.tools_for_role("explorer")} == {
        "read_file", "list_directory", "search_files"}


def test_explorer_loop_rejects_forged_write_tool_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = [{"id": "forged", "type": "function", "function": {
        "name": "write_file", "arguments": json.dumps({"path": "forged.py", "content": "x"})}}]
    replies = iter([("", "tool_calls", calls), ("Inspection finished", "stop", [])])
    exposed_tools = []

    def stream(messages, **kwargs):
        exposed_tools.append(kwargs.get("tools"))
        return next(replies)

    monkeypatch.setattr(borrow, "stream_chat", stream)
    result = borrow.run_agent("Inspect files", isolated=True, role="explorer",
                              update_history=False, return_details=True)
    assert result.success
    assert not (tmp_path / "forged.py").exists()
    assert all(tool["function"]["name"] != "write_file" for tool in exposed_tools[0])


def test_dependency_scheduler_and_cycle_validation():
    plan = Plan("Build", [
        SubTask(3, "Verify", "Check", depends_on=[2]),
        SubTask(1, "Inspect", "Look"),
        SubTask(2, "Code", "Write", depends_on=[1]),
    ])
    plan.validate()
    assert next_ready_task(plan).id == 1
    plan.subtasks[1].status = "completed"
    assert next_ready_task(plan).id == 2
    plan.subtasks[2].status = "completed"
    assert next_ready_task(plan).id == 3
    plan.subtasks[1].depends_on = [3]
    with pytest.raises(PlanError, match="cycle"):
        plan.validate()


def test_context_store_marks_changed_source_stale(tmp_path):
    source = tmp_path / "api.py"
    source.write_text("version = 1\n")
    contexts = ContextStore(tmp_path)
    contexts.add(SubTask(1, "Inspect", "Inspect", files=["api.py"]), "API uses version one")
    assert "API uses version one" in contexts.render(["task_1"])
    source.write_text("version = 2\n")
    assert "stale; recheck api.py" in contexts.render(["task_1"])


def test_task_store_resumes_running_task_without_repeating_completed_task(tmp_path):
    plan = Plan("Build", [SubTask(1, "Inspect", "Inspect", status="completed"),
                          SubTask(2, "Code", "Code", status="running", depends_on=[1])],
                request="Build a tool")
    ledger = ExecutionLedger()
    ledger.record(plan.subtasks[0], "Inspected", [])
    contexts = ContextStore(tmp_path)
    store = TaskStore(tmp_path / ".borrow" / "active_plan.json")
    store.save(plan, ledger, contexts)
    resumed, saved_ledger, _ = store.load("Build a tool", tmp_path)
    assert [task.status for task in resumed.subtasks] == ["completed", "pending"]
    assert next_ready_task(resumed).id == 2
    assert "Inspected" in saved_ledger.render()


def test_task_store_ignores_malformed_snapshot(tmp_path):
    path = tmp_path / "active_plan.json"
    path.write_text('{"schema": 1, "plan": []}')
    assert TaskStore(path).load("Build a tool", tmp_path) is None


def test_invalid_review_verdict_is_retried_as_review_not_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "api.py").write_text("pass\n")
    calls = []
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: (
        calls.append(1) or "looks fine", "stop", []))
    plan = Plan("Build", [SubTask(1, "Code", "Code", files=["api.py"])], request="Build API")
    result = borrow.audit_plan(plan, ExecutionLedger())
    assert result.status == "invalid"
    assert not result.passed
    assert len(calls) == 2


def test_declined_verification_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(borrow, "prompt_confirm", lambda *args, **kwargs: False)
    step = SubTask(1, "Check", "Check", verification="python3 -m unittest")
    result = borrow.verify_subtask(step, Plan("Check"), ExecutionLedger())
    assert result.status == "unverified"
    assert not result.passed


def test_orchestrator_resumes_saved_plan_after_interruption(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(borrow.STATE, "session_enabled", True)
    plan_calls = []

    def make_plan(prompt):
        plan_calls.append(prompt)
        return Plan("Build", [SubTask(1, "Inspect", "Inspect"),
                              SubTask(2, "Code", "Code", depends_on=[1])], request=prompt)

    replies = iter([borrow.AgentResult("interrupted", "stream stopped"),
                    borrow.AgentResult("completed", "inspected"),
                    borrow.AgentResult("completed", "coded")])
    worker_calls = []
    monkeypatch.setattr(borrow, "decompose_task", make_plan)
    monkeypatch.setattr(borrow, "run_agent", lambda prompt, **kwargs: (
        worker_calls.append(prompt) or next(replies)))
    monkeypatch.setattr(borrow, "audit_plan", lambda *args, **kwargs: borrow.AuditResult(True))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    assert "aborted" in borrow.run_orchestrator("Build a tool", auto_approve=True)
    assert "completed" in borrow.run_orchestrator("Build a tool", auto_approve=True)
    assert plan_calls == ["Build a tool"]
    assert worker_calls == ["Inspect", "Inspect", "Code"]


def test_invalid_final_review_does_not_launch_coder_correction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = Plan("Build", [SubTask(1, "Code", "Code")], request="Build API")
    calls = []
    monkeypatch.setattr(borrow, "run_agent", lambda prompt, **kwargs: (
        calls.append(prompt) or borrow.AgentResult("completed", "coded")))
    monkeypatch.setattr(borrow, "audit_plan", lambda *args, **kwargs: borrow.AuditResult(
        False, ["Final requirement review did not return a valid verdict."], status="invalid"))
    monkeypatch.setattr(borrow, "save_session", lambda: None)
    summary = borrow.run_orchestrator(plan, auto_approve=True)
    assert calls == ["Code"]
    assert "needs work" in summary


def test_unexpected_worker_error_is_recorded_without_crashing_plan(monkeypatch):
    plan = Plan("Build", [SubTask(1, "Code", "Code")])
    monkeypatch.setattr(borrow, "run_agent", lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("connection broke")))
    monkeypatch.setattr(borrow, "save_session", lambda: None)
    summary = borrow.run_orchestrator(plan, auto_approve=True)
    assert "aborted" in summary
    assert plan.subtasks[0].status == "failed"
    assert "connection broke" in plan.subtasks[0].error


def test_final_review_stops_when_correction_changes_no_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "api.py").write_text("pass\n")
    plan = Plan("Build", [SubTask(1, "Code", "Code", files=["api.py"])], request="Build API")
    reviews = iter([borrow.AuditResult(False, ["First issue"]),
                    borrow.AuditResult(False, ["Different issue"])])
    calls = []
    monkeypatch.setattr(borrow, "run_agent", lambda prompt, **kwargs: (
        calls.append(prompt) or borrow.AgentResult("completed", "done")))
    monkeypatch.setattr(borrow, "audit_plan", lambda *args, **kwargs: next(reviews))
    monkeypatch.setattr(borrow, "save_session", lambda: None)
    summary = borrow.run_orchestrator(plan, auto_approve=True)
    assert len(calls) == 2
    assert "needs work" in summary


def test_final_review_requires_recorded_test_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "api.py").write_text("pass\n")
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: (
        '{"passed": true, "findings": []}', "stop", []))
    plan = Plan("Build", [SubTask(1, "Code", "Code", files=["api.py"])],
                request="Build API and run tests after implementation")
    result = borrow.audit_plan(plan, ExecutionLedger())
    assert not result.passed
    assert any("No passing verification command" in finding for finding in result.findings)


def test_review_parser_accepts_fenced_verdict_after_reasoning_text():
    raw = 'I checked the source.\n```json\n{"passed": false, "findings": ["missing test"]}\n```'
    assert borrow.parse_review_verdict(raw) == {
        "passed": False, "findings": ["missing test"]}


def test_planned_run_hands_findings_between_roles_and_records_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = Plan("Create module", [
        SubTask(1, "Inspect", "Inspect workspace", role="explorer", acceptance=["Path known"]),
        SubTask(2, "Implement", "Write module", role="coder", depends_on=[1],
                context_refs=["task_1"], files=["hello.py"], verification="python3 -m unittest",
                acceptance=["hello.py contains value"]),
        SubTask(3, "Review", "Review module", role="verifier", depends_on=[2],
                context_refs=["task_2"], acceptance=["Implementation inspected"]),
    ], request="Create hello.py and run tests in logical stages")
    roles_and_context = []

    def worker(prompt, **kwargs):
        roles_and_context.append((kwargs["role"], kwargs["context_ledger"]))
        if kwargs["role"] == "coder":
            (tmp_path / "hello.py").write_text("value = 42\n")
        return borrow.AgentResult("completed", {
            "explorer": "Use hello.py", "coder": "Wrote hello.py", "verifier": "Reviewed hello.py"
        }[kwargs["role"]])

    def review(plan, ledger, **kwargs):
        assert (tmp_path / "hello.py").read_text() == "value = 42\n"
        assert ledger.checks[0]["status"] == "passed"
        return borrow.AuditResult(True)

    monkeypatch.setattr(borrow, "run_agent", worker)
    monkeypatch.setattr(borrow, "run_capture", lambda command: (0, "1 test passed"))
    monkeypatch.setattr(borrow, "audit_plan", review)
    monkeypatch.setattr(borrow, "save_session", lambda: None)
    summary = borrow.run_orchestrator(plan, auto_approve=True)
    assert "completed (3/3 steps)" in summary
    assert [role for role, _ in roles_and_context] == ["explorer", "coder", "verifier"]
    assert "Use hello.py" in roles_and_context[1][1]
    assert "Wrote hello.py" in roles_and_context[2][1]
