# Borrow agent architecture

Borrow uses one remote model with separate logical roles. The terminal, network
client, and tool implementations remain in `borrow.py`; execution contracts and
state are in `borrow_engine/`. Workers run sequentially so a single Kaggle model
is not overloaded by simultaneous requests.

## Boundaries

| Component | Owns | Input | Output |
| --- | --- | --- | --- |
| Planner | Task decomposition | Exact request, workspace summary | Validated `Plan` with roles, dependencies, acceptance criteria, file hints, and checks |
| Scheduler | Dependency order | `Plan` task states | Next ready task or blocked state |
| Explorer | Investigation | Focused task and selected findings | `AgentResult`, read-only actions, concise finding |
| Coder | Implementation | Focused task and selected findings | `AgentResult`, file and command actions, concise change report |
| Verifier | Read-only review | Focused task, produced files | `AgentResult`; the orchestrator runs any verification command |
| Context store | Knowledge handoff | Worker result and file fingerprints | Named `task_<id>` finding, marked stale when source files change |
| Task store | Recovery | Plan, ledger, findings | Atomic `.borrow/active_plan.json` snapshot |
| Final reviewer | Original-request check | Request, source, tests, recorded checks | `AuditResult` with `passed`, findings, and verdict validity |

The model can suggest tasks and actions. Python code validates the plan, limits
worker tools, chooses ready tasks, runs verification, and decides whether a run
is complete. A worker's claim of completion is not a passing test.

## State transitions

`pending → running → completed` is the normal path. A failed task can gain
corrective tasks. The failed task becomes `recovered` only after the corrective
task finishes and the original verification passes again. Dependencies treat
`completed` and `recovered` as satisfied. An interruption leaves pending work
in the task store; the next identical `/plan` request reloads it and tells the
worker to inspect existing files before proceeding. `/clear` removes both the
conversation and saved plan.

After all tasks finish, the final reviewer checks the exact original request.
Its verdict must be valid JSON with a boolean `passed` and a list of findings.
Malformed verdicts are sent back to the reviewer for repair. Repeated invalid
replies produce a review error; they do not trigger a code edit. Repeated
unchanged tool or verification results stop their respective loops.

## Context and permissions

`explorer` and `verifier` receive only `read_file`, `list_directory`, and
`search_files`. The executor enforces the same allowlist even if a model emits
a textual tool call. `coder` can use the full tool suite, subject to Borrow's
existing path checks and edit/command approvals. Verification shell commands
are run by the orchestrator, with the existing approval prompt.

Each completed task contributes a short finding. The next worker receives
requested or dependency findings, with file hashes checked first. Findings are
observations, not instructions. The full tool transcript is not carried into
every worker's prompt; verification outcomes are retained in the execution
ledger for the final review and the user-facing summary.

## Files and compatibility

- `borrow_engine/contracts.py`: `Plan`, `SubTask`, `AgentResult`,
  `VerificationResult`, `AuditResult`, and `ExecutionLedger`.
- `borrow_engine/planner.py`: strict plan decoding and legacy-compatible parsing.
- `borrow_engine/scheduler.py`: dependency selection and stable-ID repairs.
- `borrow_engine/orchestrator.py`: task execution state machine with injected
  worker, verifier, replanner, storage, and UI ports.
- `borrow_engine/state.py`: context artifacts and resumable task snapshots.
- `borrow.py`: CLI presentation, model calls, tool adapters, planner/reviewer
  prompts, and injected engine ports.

`/plan` requests a visible plan. `/autoplan on` applies Borrow's complexity
heuristic to ordinary prompts. Existing session history stays in
`.borrow/session.json`; the task snapshot has a separate schema so older
session files remain readable. No additional runtime dependency is required.
