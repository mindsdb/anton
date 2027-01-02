---- MODULE ArtifactEditor ----
\* Formal model of `anton/core/artifact_editor/editor.py` (`ArtifactEditor`)
\* and `anton/core/artifact_editor/workspace.py` (`ArtifactWorkspace._commit`).
\*
\* Promise:
\*   1. CancelledEditLeavesDiskClean: Cancelling `editor.edit()` while a worker
\*      thread runs `asyncio.to_thread(_apply_diff)` never allows the worker thread
\*      to write after `_restore()` finishes, leaving a cancelled edit on disk.
\*   2. OutcomeNotOverridden: Once `_work()` returns `Outcome("answered")` or a
\*      check-passed `Outcome("applied")`, `_run()` never discards it to run `_rewrite_instead`.
\*   3. RollbackTruthful: `_commit` never claims "every file was put back" when a
\*      phase-2 rollback error left a modified file on disk.
EXTENDS Naturals

CONSTANTS
  DiffQuota,               \* `QUOTA[APPLY_DIFF]` (2 for compact model; 4 in code)
  FixCancelWorkerGuard,    \* FALSE = editor.py:337-340, 704 no lock/abandoned; TRUE = guard commit with lock+abandoned
  FixOutOfEditsStatusGate, \* FALSE = editor.py:440-444 ignores outcome.status; TRUE = respect answered/applied
  FixTruthfulRollback      \* FALSE = workspace.py:1495-1506 swallows errors under _quiet(); TRUE = report incomplete

VARIABLES
  diskState,          \* "orig" | "dirty" | "partial_corrupt"
  hasSnapshot,        \* BOOLEAN: `self._snapshots` non-empty
  abandoned,          \* BOOLEAN: cancellation guard (fixed mode)
  editorPC,           \* "working" | "thread_busy" | "post_work" | "cancelled" | "done" | "rollback_err"
  workerPC,           \* "idle" | "parsed" | "swapping" | "done"
  diffsUsed,          \* 0..DiffQuota
  attempted,          \* BOOLEAN (`self.attempted`)
  applied,            \* BOOLEAN (`self.applied` non-empty)
  unplaced,           \* BOOLEAN (`self.unplaced` non-empty)
  workOutcome,        \* "none" | "answered" | "applied_passed"
  overrodeOutcome,    \* BOOLEAN: latched TRUE if `_run()` overwrote answered/applied_passed with rewrite
  falseRestoreClaim   \* BOOLEAN: latched TRUE if `_commit` claimed restored while disk stayed dirty

vars == <<diskState, hasSnapshot, abandoned, editorPC, workerPC,
          diffsUsed, attempted, applied, unplaced, workOutcome,
          overrodeOutcome, falseRestoreClaim>>

Init ==
  /\ diskState = "orig"
  /\ hasSnapshot = FALSE
  /\ abandoned = FALSE
  /\ editorPC = "working"
  /\ workerPC = "idle"
  /\ diffsUsed = 0
  /\ attempted = FALSE
  /\ applied = FALSE
  /\ unplaced = FALSE
  /\ workOutcome = "none"
  /\ overrodeOutcome = FALSE
  /\ falseRestoreClaim = FALSE

\* `_run_tool` (`editor.py:704`): launches `asyncio.to_thread(self._apply_diff, ...)`.
StartApplyDiffThread ==
  /\ editorPC = "working"
  /\ workerPC = "idle"
  /\ diffsUsed < DiffQuota
  /\ editorPC' = "thread_busy"
  /\ workerPC' = "parsed"
  /\ diffsUsed' = diffsUsed + 1
  /\ attempted' = TRUE
  /\ UNCHANGED <<diskState, hasSnapshot, abandoned, applied, unplaced,
                 workOutcome, overrodeOutcome, falseRestoreClaim>>

\* `CancelledError` (`editor.py:337-340`): arrives on event loop while OS thread is still running!
CancelDuringThread ==
  /\ editorPC = "thread_busy"
  /\ editorPC' = "cancelled"
  /\ abandoned' = FixCancelWorkerGuard
  /\ diskState' = IF hasSnapshot THEN "orig" ELSE diskState
  /\ UNCHANGED <<hasSnapshot, workerPC, diffsUsed, attempted, applied, unplaced,
                 workOutcome, overrodeOutcome, falseRestoreClaim>>

\* Worker thread completes `self._snapshot(...)` + `self.ws.write(...)` (`editor.py:926-930`).
WorkerThreadCommitSuccess ==
  /\ workerPC = "parsed"
  /\ IF abandoned THEN
       \* Fixed: worker sees `abandoned` under lock and aborts before writing disk.
       /\ workerPC' = "done"
       /\ UNCHANGED <<diskState, hasSnapshot, editorPC, applied, unplaced>>
     ELSE
       /\ workerPC' = "idle"
       /\ hasSnapshot' = TRUE
       /\ diskState' = "dirty"
       /\ applied' = TRUE
       /\ unplaced' = TRUE  \* e.g. partial hunk placement (file A placed, file B unplaced)
       /\ editorPC' = IF editorPC = "thread_busy" THEN "working" ELSE editorPC
  /\ UNCHANGED <<abandoned, diffsUsed, attempted, workOutcome, overrodeOutcome, falseRestoreClaim>>

\* Worker thread fails `apply_diff` (refused / unplaced, no disk change).
WorkerThreadDiffFailed ==
  /\ editorPC = "thread_busy"
  /\ workerPC = "parsed"
  /\ workerPC' = "idle"
  /\ editorPC' = "working"
  /\ unplaced' = TRUE
  /\ UNCHANGED <<diskState, hasSnapshot, abandoned, diffsUsed, attempted, applied,
                 workOutcome, overrodeOutcome, falseRestoreClaim>>

\* `ArtifactWorkspace._commit` (`workspace.py:1495-1506`): phase-2 swap fails and rollback hits ENOSPC.
CommitPhase2RollbackFails ==
  /\ editorPC = "thread_busy"
  /\ workerPC = "parsed"
  /\ workerPC' = "idle"
  /\ diskState' = "partial_corrupt"
  /\ editorPC' = "rollback_err"
  /\ falseRestoreClaim' = ~FixTruthfulRollback
  /\ UNCHANGED <<hasSnapshot, abandoned, diffsUsed, attempted, applied, unplaced,
                 workOutcome, overrodeOutcome>>

\* `_work()` returns `Outcome("answered")` (`editor.py:538`) or check-passed `Outcome("applied")` (`L568`).
WorkReturnsTerminal(kind) ==
  /\ editorPC = "working"
  /\ kind \in {"answered", "applied_passed"}
  /\ (kind = "applied_passed" => applied)
  /\ editorPC' = "post_work"
  /\ workOutcome' = kind
  /\ UNCHANGED <<diskState, hasSnapshot, abandoned, workerPC, diffsUsed,
                 attempted, applied, unplaced, overrodeOutcome, falseRestoreClaim>>

\* `_run()` post-loop check (`editor.py:440-445`): checks `out_of_edits` and may call `_rewrite_instead`.
PostLoopRewriteCheck ==
  /\ editorPC = "post_work"
  /\ LET outOfEdits == (~applied \/ unplaced) /\ (diffsUsed >= DiffQuota)
         triggersRewrite ==
           IF FixOutOfEditsStatusGate
           THEN FALSE  \* Neither "answered" nor check-passed "applied" should be discarded for rewrite
           ELSE (attempted /\ outOfEdits)
     IN /\ editorPC' = "done"
        /\ overrodeOutcome' = (overrodeOutcome \/ triggersRewrite)
  /\ UNCHANGED <<diskState, hasSnapshot, abandoned, workerPC, diffsUsed,
                 attempted, applied, unplaced, workOutcome, falseRestoreClaim>>

Next ==
  \/ StartApplyDiffThread
  \/ CancelDuringThread
  \/ WorkerThreadCommitSuccess
  \/ WorkerThreadDiffFailed
  \/ CommitPhase2RollbackFails
  \/ WorkReturnsTerminal("answered")
  \/ WorkReturnsTerminal("applied_passed")
  \/ PostLoopRewriteCheck

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ diskState \in {"orig", "dirty", "partial_corrupt"}
  /\ hasSnapshot \in BOOLEAN
  /\ abandoned \in BOOLEAN
  /\ editorPC \in {"working", "thread_busy", "post_work", "cancelled", "done", "rollback_err"}
  /\ workerPC \in {"idle", "parsed", "done"}
  /\ diffsUsed \in 0..DiffQuota
  /\ attempted \in BOOLEAN
  /\ applied \in BOOLEAN
  /\ unplaced \in BOOLEAN
  /\ workOutcome \in {"none", "answered", "applied_passed"}
  /\ overrodeOutcome \in BOOLEAN
  /\ falseRestoreClaim \in BOOLEAN

CancelledEditLeavesDiskClean ==
  (editorPC = "cancelled" /\ workerPC \in {"idle", "done"}) => diskState = "orig"

OutcomeNotOverridden == ~overrodeOutcome
RollbackTruthful == ~falseRestoreClaim
====
