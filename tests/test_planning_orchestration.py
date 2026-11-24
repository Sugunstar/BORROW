import json
import pytest
import borrow


def test_subtask_and_plan_dataclasses():
    st = borrow.SubTask(
        id=1,
        title="Create database model",
        description="Write User model in models.py",
        files=["models.py"],
        verification="pytest tests/test_models.py"
    )
    assert st.id == 1
    assert st.status == "pending"
    assert st.files == ["models.py"]
    assert st.summary is None
    assert st.executed_actions == []

    plan = borrow.Plan(goal="Refactor auth", subtasks=[st])
    assert plan.goal == "Refactor auth"
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].id == 1


def test_execution_ledger():
    ledger = borrow.ExecutionLedger()
    assert ledger.render() == "No previous steps executed yet."

    st1 = borrow.SubTask(id=1, title="Step 1", description="desc", files=["models.py"])
    ledger.record(st1, "Added User model", ["edit_file(models.py)"])

    assert "models.py" in ledger.files_modified
    assert "Step 1" in ledger.render()
    assert "Added User model" in ledger.render()


def test_agent_result_contract():
    result = borrow.AgentResult("completed", "done", ["edit_file(a.py)"])
    assert result.success is True
    assert tuple(result) == ("done", True, ["edit_file(a.py)"])
    assert borrow.as_agent_result(("stopped", False, [])).status == "incomplete"


def test_final_audit_uses_original_request_and_unplanned_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "server.py").write_text("def serve(): pass\n")
    (tmp_path / "integration_test.py").write_text("import requests\n")
    captured = []
    monkeypatch.setattr(borrow, "stream_chat", lambda messages, **kwargs: (
        captured.append(messages) or '{"passed": true, "findings": []}',
        "stop", []))
    plan = borrow.Plan(goal="Build API", request="Use only the Python standard library",
                       subtasks=[borrow.SubTask(id=1, title="Server", description="build", files=["server.py"])])

    result = borrow.audit_plan(plan, borrow.ExecutionLedger())

    assert not result.passed
    assert any("requests" in finding for finding in result.findings)
    prompt = captured[0][1]["content"]
    assert "Use only the Python standard library" in prompt
    assert "import requests" in prompt


def test_final_audit_rejects_unparseable_verdict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(borrow, "stream_chat", lambda *args, **kwargs: ("looks fine", "stop", []))
    result = borrow.audit_plan(borrow.Plan(goal="Build", request="Build"), borrow.ExecutionLedger())
    assert not result.passed


@pytest.mark.parametrize("status", ["interrupted", "error"])
def test_orchestrator_stops_on_nonrecoverable_agent_result(monkeypatch, status):
    plan = borrow.Plan(goal="Build", subtasks=[
        borrow.SubTask(id=1, title="First", description="Do first"),
        borrow.SubTask(id=2, title="Second", description="Do second"),
    ])
    calls = []
    monkeypatch.setattr(borrow, "run_agent", lambda *args, **kwargs: (
        calls.append(1) or borrow.AgentResult(status, "unavailable", [])))
    monkeypatch.setattr(borrow, "replan_tasks", lambda *args: pytest.fail("must not replan"))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(calls) == 1
    assert [step.status for step in plan.subtasks] == ["failed", "skipped"]
    assert "aborted" in summary


def test_parse_plan_json_markdown_block():
    raw = """
Here is the plan:
```json
{
  "goal": "Build REST API",
  "subtasks": [
    {
      "id": 1,
      "title": "Define endpoints",
      "description": "Add routes in app.py",
      "files": ["app.py"],
      "verification": "pytest"
    },
    {
      "id": 2,
      "title": "Add integration test",
      "description": "Write tests in test_app.py",
      "files": ["tests/test_app.py"],
      "verification": "pytest tests/test_app.py"
    }
  ]
}
```
Let me know if you want to proceed.
"""
    plan = borrow.parse_plan_json(raw, fallback_goal="Build REST API")
    assert plan.goal == "Build REST API"
    assert len(plan.subtasks) == 2
    assert plan.subtasks[0].title == "Define endpoints"
    assert plan.subtasks[0].files == ["app.py"]
    assert plan.subtasks[1].id == 2
    assert plan.subtasks[1].verification == "pytest tests/test_app.py"


def test_parse_plan_json_trailing_commas_and_text():
    raw = """
{
  "goal": "Fix auth bug",
  "subtasks": [
    {
      "id": 1,
      "title": "Patch token expiry",
      "description": "Update jwt.py",
      "files": ["jwt.py"],
    },
  ],
}
"""
    plan = borrow.parse_plan_json(raw, fallback_goal="Fix auth bug")
    assert plan.goal == "Fix auth bug"
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].title == "Patch token expiry"


def test_parse_plan_json_fallback_numbered_list():
    raw = """
1. Inspect the configuration in config.py
2. Implement redis connection in cache.py
3. Verify connection with pytest
"""
    plan = borrow.parse_plan_json(raw, fallback_goal="Add Redis cache")
    assert plan.goal == "Add Redis cache"
    assert len(plan.subtasks) == 3
    assert plan.subtasks[0].id == 1
    assert "config.py" in plan.subtasks[0].description
    assert plan.subtasks[1].id == 2


def test_parse_plan_json_empty_fallback():
    plan = borrow.parse_plan_json("", fallback_goal="Do quick task")
    assert plan.goal == "Do quick task"
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].id == 1
    assert plan.subtasks[0].description == "Do quick task"


def test_decompose_task_calls_stream_chat(monkeypatch):
    called = []

    def mock_stream_chat(messages, *args, **kwargs):
        called.append(messages)
        res_json = json.dumps({
            "goal": "Test decompose",
            "subtasks": [
                {"id": 1, "title": "Step 1", "description": "Do something", "role": "coder",
                 "depends_on": [], "acceptance": ["a.py exists"], "context_refs": [],
                 "files": ["a.py"], "verification": None}
            ]
        })
        return (res_json, "stop", [])

    monkeypatch.setattr(borrow, "stream_chat", mock_stream_chat)
    plan = borrow.decompose_task("Please build feature X")
    assert len(called) == 1
    assert plan.goal == "Test decompose"
    assert len(plan.subtasks) == 1
    assert plan.request == "Please build feature X"
    # Check that DECOMPOSE_SYSTEM was used
    sys_content = next(m["content"] for m in called[0] if m["role"] == "system")
    assert "decompose it into a crisp, minimal sequence" in sys_content


def test_parse_replan_json():
    raw = """
```json
{
  "revised_subtasks": [
    {
      "id": 2,
      "title": "Fix syntax error in models.py",
      "description": "Correct invalid indentation in User class",
      "files": ["models.py"],
      "verification": "pytest"
    }
  ]
}
```
"""
    revised = borrow.parse_replan_json(raw, start_id=2)
    assert len(revised) == 1
    assert revised[0].id == 2
    assert revised[0].title == "Fix syntax error in models.py"


def test_plan_prompt_can_contain_application_flags():
    args = borrow.parse_args("plan", "build a CLI with --data and --help options")
    assert "--data" in args["text"]
    assert "--help" in args["text"]


def test_verification_uses_available_python_command(monkeypatch):
    monkeypatch.setattr(borrow.shutil, "which", lambda name: "/usr/bin/python3" if name == "python3" else None)
    commands = []
    monkeypatch.setattr(borrow, "run_capture", lambda command: (commands.append(command) or 0, "ok"))
    step = borrow.SubTask(id=1, title="Check CLI", description="check", verification="python app.py --help")
    result = borrow.verify_subtask(step, borrow.Plan(goal="Check"), borrow.ExecutionLedger(), auto_approve=True)
    assert result.passed
    assert commands == ["python3 app.py --help"]


def test_model_plan_ids_are_normalized():
    raw = json.dumps({"subtasks": [
        {"id": "not a number", "title": "First", "description": "Do first"},
        {"id": 1, "title": "Second", "description": "Do second"},
    ]})
    assert [step.id for step in borrow.parse_plan_json(raw).subtasks] == [1, 2]
    assert [step.id for step in borrow.parse_replan_json(
        json.dumps({"revised_subtasks": json.loads(raw)["subtasks"]}), start_id=3
    )] == [3, 4]


def test_render_plan_checklist_output(capsys):
    plan = borrow.Plan(
        goal="Build feature",
        subtasks=[
            borrow.SubTask(id=1, title="Step 1", description="desc", status="completed"),
            borrow.SubTask(id=2, title="Step 2", description="desc", status="running"),
            borrow.SubTask(id=3, title="Step 3", description="desc", status="pending"),
        ]
    )
    borrow.render_plan_checklist(plan, current_id=2)
    captured = capsys.readouterr().out
    assert "Plan: Build feature" in captured
    assert "Step 1" in captured
    assert "Step 2" in captured
    assert "Step 3" in captured


def test_should_decompose_heuristics():
    assert not borrow.should_decompose("hello")
    assert not borrow.should_decompose("fix typo in line 2")
    assert borrow.should_decompose("first build the schema in models.py, then create api in app.py and write unit tests")
    assert borrow.should_decompose("1. refactor auth to use jwt 2. update tests in test_auth.py")
    assert borrow.should_decompose("implement payment service in payment.py and add invoice generator in invoice.py")


def test_run_agent_isolated_mode_does_not_pollute_history(monkeypatch):
    initial_history_len = len(borrow.STATE["history"])
    captured_messages = []

    def mock_stream_chat(messages, *args, **kwargs):
        captured_messages.extend(messages)
        return ("Subtask finished", "stop", [])

    monkeypatch.setattr(borrow, "stream_chat", mock_stream_chat)
    monkeypatch.setattr(borrow, "is_pure_greeting", lambda text: False)

    final_text, success, actions = borrow.run_agent(
        prompt="Execute subtask 1",
        isolated=True,
        context_ledger="Step 0 was done.",
        parent_goal="Overall Mission",
        target_files=["worker.py"],
        update_history=False,
        return_details=True
    )

    assert success is True
    assert "Subtask finished" in final_text
    # Global history should NOT be polluted
    assert len(borrow.STATE["history"]) == initial_history_len

    # Scoped system prompt should contain ledger and goal
    sys_content = next(m["content"] for m in captured_messages if m["role"] == "system")
    assert "Overall Mission" in sys_content
    assert "Step 0 was done." in sys_content
    assert "worker.py" in sys_content


def test_orchestrator_successful_two_step_plan(monkeypatch):
    plan = borrow.Plan(
        goal="Test two steps",
        subtasks=[
            borrow.SubTask(id=1, title="First step", description="Do first", files=["a.py"]),
            borrow.SubTask(id=2, title="Second step", description="Do second", files=["b.py"])
        ]
    )

    step_calls = []

    def mock_run_agent(prompt, *args, **kwargs):
        step_calls.append(prompt)
        return (f"Done: {prompt}", True, ["edit_file"])

    monkeypatch.setattr(borrow, "run_agent", mock_run_agent)
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(step_calls) == 2
    assert plan.subtasks[0].status == "completed"
    assert plan.subtasks[1].status == "completed"
    assert "Plan completed (2/2 steps)." in summary


def test_orchestrator_does_not_claim_completion_when_final_audit_fails(monkeypatch):
    plan = borrow.Plan(goal="Build API", request="Build a JSON API", subtasks=[
        borrow.SubTask(id=1, title="Implement", description="Implement API")
    ])
    monkeypatch.setattr(borrow, "run_agent", lambda *args, **kwargs: ("done", True, ["write_file(server.py)"]))
    monkeypatch.setattr(borrow, "audit_plan", lambda *args, **kwargs: borrow.AuditResult(False, ["Errors return HTML"] ))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert "Plan needs work" in summary
    assert "Errors return HTML" in summary


def test_final_audit_correction_can_recover(monkeypatch):
    plan = borrow.Plan(goal="Build API", request="Return JSON errors", subtasks=[
        borrow.SubTask(id=1, title="Implement", description="Implement API")
    ])
    reviews = iter([borrow.AuditResult(False, ["Errors return HTML"]), borrow.AuditResult(True)])
    prompts = []
    monkeypatch.setattr(borrow, "audit_plan", lambda *args, **kwargs: next(reviews))
    monkeypatch.setattr(borrow, "run_agent", lambda prompt, **kwargs: (
        prompts.append(prompt) or "done", True, []))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(prompts) == 2
    assert "Errors return HTML" in prompts[1]
    assert "Plan completed" in summary


def test_orchestrator_verification_retry_success(monkeypatch):
    plan = borrow.Plan(
        goal="Verify retry",
        subtasks=[
            borrow.SubTask(id=1, title="Coding step", description="Write code", verification="pytest")
        ]
    )

    capture_attempts = [0]

    def mock_run_capture(cmd, *args, **kwargs):
        capture_attempts[0] += 1
        if capture_attempts[0] == 1:
            return 1, "AssertionError: expected 5 got 4"
        return 0, "1 passed in 0.05s"

    monkeypatch.setattr(borrow, "run_capture", mock_run_capture)
    monkeypatch.setattr(borrow, "run_agent", lambda *a, **kw: ("Fixed", True, ["edit_file"]))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert capture_attempts[0] == 2
    assert plan.subtasks[0].status == "completed"
    assert "1/1 steps" in summary


def test_verification_can_correct_more_than_once(monkeypatch):
    plan = borrow.Plan(goal="Repair", subtasks=[
        borrow.SubTask(id=1, title="Implement", description="Implement", verification="pytest")
    ])
    checks = iter([(1, "first failure"), (1, "second failure"),
                   (1, "third failure"), (0, "passed")])
    calls = []
    monkeypatch.setattr(borrow, "run_capture", lambda *args: next(checks))
    monkeypatch.setattr(borrow, "run_agent", lambda prompt, **kwargs: (
        calls.append((prompt, kwargs)) or "done", True, []
    ))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(calls) == 4
    assert all("max_turns" not in kwargs for _, kwargs in calls)
    assert "completed (1/1 steps)" in summary


def test_repeated_verification_failure_stops_correction(monkeypatch):
    plan = borrow.Plan(goal="Repair", subtasks=[
        borrow.SubTask(id=1, title="Implement", description="Implement", verification="pytest")
    ])
    checks = []
    monkeypatch.setattr(borrow, "run_capture", lambda *args: (
        checks.append(1) or 1, "same failure"
    ))
    monkeypatch.setattr(borrow, "run_agent", lambda *args, **kwargs: ("done", True, []))
    monkeypatch.setattr(borrow, "replan_tasks", lambda *args: [])
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(checks) == 2
    assert "aborted" in summary


def test_correction_interruption_stops_plan(monkeypatch):
    plan = borrow.Plan(goal="Repair", subtasks=[
        borrow.SubTask(id=1, title="Implement", description="Implement", verification="pytest"),
        borrow.SubTask(id=2, title="Followup", description="Followup"),
    ])
    calls = []
    def run_agent(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return borrow.AgentResult("completed", "implemented")
        return borrow.AgentResult("interrupted", "user stopped correction")

    monkeypatch.setattr(borrow, "run_agent", run_agent)
    monkeypatch.setattr(borrow, "run_capture", lambda *args: (1, "failed"))
    monkeypatch.setattr(borrow, "replan_tasks", lambda *args: pytest.fail("must not replan"))
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert len(calls) == 2
    assert [step.status for step in plan.subtasks] == ["failed", "skipped"]
    assert "aborted" in summary


def test_orchestrator_dynamic_replan_on_failure(monkeypatch):
    plan = borrow.Plan(
        goal="Fail and replan",
        subtasks=[
            borrow.SubTask(id=1, title="Broken step", description="Will fail", verification="pytest")
        ]
    )

    # Verification persistently fails
    monkeypatch.setattr(borrow, "run_capture", lambda *a, **kw: (1, "Fatal test error"))
    monkeypatch.setattr(borrow, "run_agent", lambda *a, **kw: ("Attempted", True, []))

    replan_called = [0]

    def mock_replan(p, failed_st, err, ledger):
        replan_called[0] += 1
        return [borrow.SubTask(id=2, title="Revised fix step", description="Do fix")]

    monkeypatch.setattr(borrow, "replan_tasks", mock_replan)
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert replan_called[0] == 1
    assert plan.subtasks[0].status == "failed"
    assert plan.subtasks[1].status == "failed"
    assert "aborted" in summary


def test_replan_preserves_original_pending_steps(monkeypatch):
    plan = borrow.Plan(goal="Build feature", subtasks=[
        borrow.SubTask(id=1, title="Broken", description="First"),
        borrow.SubTask(id=2, title="Required followup", description="Second"),
    ])
    prompts = []

    def run_agent(prompt, **kwargs):
        prompts.append(prompt)
        return ("failed", False, []) if prompt == "First" else ("done", True, [])

    monkeypatch.setattr(borrow, "run_agent", run_agent)
    monkeypatch.setattr(borrow, "replan_tasks", lambda *args: [
        borrow.SubTask(id=2, title="Repair", description="Repair first")
    ])
    monkeypatch.setattr(borrow, "save_session", lambda: None)

    summary = borrow.run_orchestrator(plan, auto_approve=True)

    assert prompts == ["First", "Repair first", "Second"]
    assert [step.id for step in plan.subtasks] == [1, 3, 2]
    assert plan.subtasks[0].status == "recovered"
    assert "completed (3/3 steps)" in summary


def test_handle_plan_command(monkeypatch):
    orchestrator_calls = []

    def mock_run_orchestrator(prompt, auto_approve=False):
        orchestrator_calls.append(prompt)
        return "Orchestration done"

    monkeypatch.setattr(borrow, "run_orchestrator", mock_run_orchestrator)

    res = borrow.handle("/plan build a flask app with authentication and tests")
    assert res is True
    assert len(orchestrator_calls) == 1
    assert "build a flask app" in orchestrator_calls[0]


def test_handle_autoplan_toggle():
    borrow.handle("/autoplan on")
    assert borrow.STATE["autoplan_enabled"] is True

    borrow.handle("/autoplan off")
    assert borrow.STATE["autoplan_enabled"] is False
