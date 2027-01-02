---- MODULE ArtifactPipeline ----
\* Formal model of `anton/core/tools/generate_artifact/`:
\*   `engine.py` (`generate`, `_run_loop`), `fast_static.py` (`fits`, `prepare`, `reset_discovery`),
\*   `orchestrator.py` (`_gen_verify_backend`, `_gen_verify_frontend`, `_run`), `spend.py` (`SpendGuard`).
\*
\* Promise:
\*   1. ResumePreservesCheckpoint: Resuming an `act_first` run at `ENTRY_SPEC` or `ENTRY_GENERATE`
\*      never enters `fast_static` and wipes restored checkpoint discovery state.
\*   2. PostCeilingBounded: Once `SpendGuard.winding_down` latches TRUE, a write/verify loop
\*      makes at most `WindDownRounds` (2) LLM calls and never starts a retry with a fresh budget.
\*   3. FinishRequiresValidWrite: `_run_loop` never reports `finished = TRUE` when a `write_file`
\*      call in the same finishing tool batch failed.
EXTENDS Naturals

CONSTANTS
  WindDownRounds,         \* `spend.WIND_DOWN_ROUNDS` (2)
  MaxAttempts,            \* verification retry attempts (2)
  FixFastStaticEntryGate, \* FALSE = engine.py:525 omits `entry == ENTRY_FULL`; TRUE = gate on ENTRY_FULL
  FixRetryChecksSpend,    \* FALSE = orchestrator.py:903-996/1116-1253 ignores winding_down; TRUE = stop retries
  FixFinishAfterWriteFail \* FALSE = engine.py:1176-1272 accepts finish despite failed write_file; TRUE = reject

VARIABLES
  entry,               \* "ENTRY_FULL" | "ENTRY_SPEC" | "ENTRY_GENERATE"
  checkpointIntact,    \* BOOLEAN: restored discovery checkpoint (`declared_sources`, `web_notes`, etc.)
  checkpointWiped,     \* BOOLEAN: latched TRUE if `fast_static.reset_discovery` wiped a restored checkpoint
  phase,               \* "init" | "restored" | "fast_static" | "gen_loop" | "verify" | "done"
  attempt,             \* 0..MaxAttempts
  spendLatched,        \* BOOLEAN: `SpendGuard.winding_down` sticky latch
  closingLeft,         \* 0..WindDownRounds: per-attempt `_run_loop` countdown
  postCeilingCalls,    \* 0..10: total LLM calls made after `spendLatched` flipped TRUE
  writeFailedInBatch,  \* BOOLEAN: whether a `write_file` in the current reply batch failed
  shippedPartial       \* BOOLEAN: latched TRUE if `_run_loop` returned finished=TRUE with failed write

vars == <<entry, checkpointIntact, checkpointWiped, phase, attempt,
          spendLatched, closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

Init ==
  /\ entry \in {"ENTRY_FULL", "ENTRY_SPEC", "ENTRY_GENERATE"}
  /\ checkpointIntact = (entry # "ENTRY_FULL")
  /\ checkpointWiped = FALSE
  /\ phase = "init"
  /\ attempt = 0
  /\ spendLatched = FALSE
  /\ closingLeft = WindDownRounds
  /\ postCeilingCalls = 0
  /\ writeFailedInBatch = FALSE
  /\ shippedPartial = FALSE

\* `engine.py:509-516`: `_restore(state, stored, entry=entry)` restores checkpoint for resumed calls.
RestoreOrStart ==
  /\ phase = "init"
  /\ phase' = "restored"
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt,
                 spendLatched, closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

\* `engine.py:525-531`: `act_first` checks `fast_static.fits(state)` and enters `fast_static`.
EnterFastStatic ==
  /\ phase = "restored"
  /\ (FixFastStaticEntryGate => entry = "ENTRY_FULL")
  /\ phase' = "fast_static"
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt,
                 spendLatched, closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

\* `engine.py:529-531` -> `fast_static.reset_discovery(state)` (`fast_static.py:39-48`):
\* fallback resets discovery fields even when `entry` was a resumed checkpoint!
FastStaticFallbackReset ==
  /\ phase = "fast_static"
  /\ phase' = "gen_loop"
  /\ checkpointWiped' = (checkpointWiped \/ checkpointIntact)
  /\ checkpointIntact' = FALSE
  /\ UNCHANGED <<entry, attempt, spendLatched, closingLeft, postCeilingCalls,
                 writeFailedInBatch, shippedPartial>>

\* Normal path into `orchestrator.run(state, entry=entry)` -> `_gen_verify_*`.
EnterGenLoop ==
  /\ phase = "restored"
  /\ phase' = "gen_loop"
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt,
                 spendLatched, closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

\* `SpendGuard.should_wind_down()` (`spend.py:49-68`): turn ceiling trips sticky latch.
TripSpendCeiling ==
  /\ phase = "gen_loop"
  /\ ~spendLatched
  /\ spendLatched' = TRUE
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, phase, attempt,
                 closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

\* `_run_loop` (`engine.py:994-1015`): executes one LLM write round and closes loop cleanly.
RunLoopWriteAndClose ==
  /\ phase = "gen_loop"
  /\ (~spendLatched \/ closingLeft > 0)
  /\ closingLeft' = IF spendLatched THEN closingLeft - 1 ELSE closingLeft
  /\ postCeilingCalls' = IF spendLatched /\ postCeilingCalls < 10 THEN postCeilingCalls + 1 ELSE postCeilingCalls
  /\ phase' = "verify"
  /\ writeFailedInBatch' = FALSE
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt, spendLatched, shippedPartial>>

\* `_run_loop` (`engine.py:1168-1272`): reply batch contains BOTH a failed `write_file` AND `finish`.
RunLoopFinishWithFailedWrite ==
  /\ phase = "gen_loop"
  /\ (~spendLatched \/ closingLeft > 0)
  /\ closingLeft' = IF spendLatched THEN closingLeft - 1 ELSE closingLeft
  /\ postCeilingCalls' = IF spendLatched /\ postCeilingCalls < 10 THEN postCeilingCalls + 1 ELSE postCeilingCalls
  /\ writeFailedInBatch' = TRUE
  /\ IF FixFinishAfterWriteFail THEN
       \* Refuses finish; stays in gen_loop to repair (or stops over budget).
       UNCHANGED <<phase, shippedPartial>>
     ELSE
       \* Current code sets finished_summary and breaks at L1271 with partial file on disk.
       /\ phase' = "done"
       /\ shippedPartial' = TRUE
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt, spendLatched>>

\* `_gen_verify_backend` / `_gen_verify_frontend` (`orchestrator.py:903-996, 1116-1253`):
\* verification fails and loop considers starting `attempt + 1`.
VerifyFailRetry ==
  /\ phase = "verify"
  /\ attempt + 1 < MaxAttempts
  /\ IF FixRetryChecksSpend /\ spendLatched THEN
       /\ phase' = "done"
       /\ UNCHANGED <<attempt, closingLeft>>
     ELSE
       \* Starts a new `_run_loop` with a FRESH `closing_rounds_left = WIND_DOWN_ROUNDS`!
       /\ attempt' = attempt + 1
       /\ closingLeft' = WindDownRounds
       /\ phase' = "gen_loop"
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, spendLatched,
                 postCeilingCalls, writeFailedInBatch, shippedPartial>>

VerifyPass ==
  /\ phase = "verify"
  /\ phase' = "done"
  /\ UNCHANGED <<entry, checkpointIntact, checkpointWiped, attempt, spendLatched,
                 closingLeft, postCeilingCalls, writeFailedInBatch, shippedPartial>>

Next ==
  \/ RestoreOrStart
  \/ EnterFastStatic
  \/ FastStaticFallbackReset
  \/ EnterGenLoop
  \/ TripSpendCeiling
  \/ RunLoopWriteAndClose
  \/ RunLoopFinishWithFailedWrite
  \/ VerifyFailRetry
  \/ VerifyPass

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ entry \in {"ENTRY_FULL", "ENTRY_SPEC", "ENTRY_GENERATE"}
  /\ checkpointIntact \in BOOLEAN
  /\ checkpointWiped \in BOOLEAN
  /\ phase \in {"init", "restored", "fast_static", "gen_loop", "verify", "done"}
  /\ attempt \in 0..MaxAttempts
  /\ spendLatched \in BOOLEAN
  /\ closingLeft \in 0..WindDownRounds
  /\ postCeilingCalls \in 0..10
  /\ writeFailedInBatch \in BOOLEAN
  /\ shippedPartial \in BOOLEAN

ResumePreservesCheckpoint == ~checkpointWiped
PostCeilingBounded == postCeilingCalls <= WindDownRounds
FinishRequiresValidWrite == ~shippedPartial
====
