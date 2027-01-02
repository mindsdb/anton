---- MODULE TurnLivenessAndHandback ----
\* Formal model of turn liveness, continuation/handback, shared verifier latch,
\* and overlapping-turn finalizers across:
\*   `anton/core/llm/liveness.py` (`ModelCallTracker`),
\*   `anton/core/session.py` (`_turn_stream_inner`, `_maybe_consolidate_scratchpads`, `_VerifierLatch`),
\*   `anton/core/turn_cost.py` (`TurnCost`).
\*
\* Promise:
\*   1. HandbackBeforeApology: When `_replacement_pending` is TRUE (a continuation
\*      boundary was emitted), `retry_exhausted` emits `phase="handback"` before apology
\*      text so the user's already-read answer is never overwritten.
\*   2. BackgroundDetachedFromTurn: Fire-and-forget `_consolidate` never runs while
\*      the turn's `ModelCallTracker` is still armed (`liveness.py:24-29`).
\*   3. LateFinalizerIsolated: An abandoned Turn 1's late `finally:` never clobbers
\*      active Turn 2's `browser.used` flag (`session.py:7216-7222`).
\*   4. VerifierLatchCleanReprobe: A concurrent re-probe on `_VerifierLatch` that fails
\*      after another re-probe cleared `latched` never runs a user-visible handback diagnosis.
EXTENDS Naturals

CONSTANTS
  FixHandbackOnRetryExhausted, \* FALSE = session.py:7080-7128 omits handback; TRUE = emit handback first
  FixSpawnConsolidateAfterClose, \* FALSE = session.py:9176-9188 spawns before finally closes tracker; TRUE = after
  FixLateFinalizerOwnership,   \* FALSE = session.py:7216-7222 ignores is_owner; TRUE = guard with is_owner
  FixVerifierLatchReprobeGuard \* FALSE = session.py:8686/8895 no reprobing guard; TRUE = single reprobe + local flag

VARIABLES
  trackerArmed,          \* BOOLEAN: Turn 1's `ModelCallTracker` is currently armed in ContextVar
  replacementPending,    \* BOOLEAN: `continuation` emitted, no replacement text yet
  overwroteUserAnswer,   \* BOOLEAN: latched TRUE if retry_exhausted apology emitted without handback
  consolidateSawTracker, \* BOOLEAN: latched TRUE if `_consolidate` started while tracker was still armed
  turn1State,            \* "running" | "abandoned_pending_finally" | "finalized"
  turn2BrowserUsed,      \* BOOLEAN: Turn 2 is active and using browser
  clobberedTurn2Browser, \* BOOLEAN: latched TRUE if Turn 1's late finalizer cleared Turn 2's browser.used
  latchLatched,          \* BOOLEAN: `_VerifierLatch.latched`
  reprobe1PC,            \* "idle" | "probing" | "done"
  reprobe2PC,            \* "idle" | "probing" | "done"
  spuriousHandback       \* BOOLEAN: latched TRUE if reprobe2 ran handback diagnosis after reprobe1 cleared latch

vars == <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
          turn1State, turn2BrowserUsed, clobberedTurn2Browser,
          latchLatched, reprobe1PC, reprobe2PC, spuriousHandback>>

Init ==
  /\ trackerArmed = TRUE
  /\ replacementPending = TRUE
  /\ overwroteUserAnswer = FALSE
  /\ consolidateSawTracker = FALSE
  /\ turn1State = "running"
  /\ turn2BrowserUsed = FALSE
  /\ clobberedTurn2Browser = FALSE
  /\ latchLatched = TRUE
  /\ reprobe1PC = "idle"
  /\ reprobe2PC = "idle"
  /\ spuriousHandback = FALSE

\* `session.py:7080-7128`: `retry_exhausted` streams apology while `_replacement_pending` is TRUE.
RetryExhaustedApology ==
  /\ turn1State = "running"
  /\ replacementPending
  /\ replacementPending' = FALSE
  /\ overwroteUserAnswer' = (overwroteUserAnswer \/ ~FixHandbackOnRetryExhausted)
  /\ UNCHANGED <<trackerArmed, consolidateSawTracker, turn1State, turn2BrowserUsed,
                 clobberedTurn2Browser, latchLatched, reprobe1PC, reprobe2PC, spuriousHandback>>

\* `session.py:9176-9188`: `_maybe_consolidate_scratchpads` spawns background `_consolidate` task.
SpawnConsolidate ==
  /\ ~consolidateSawTracker
  /\ (FixSpawnConsolidateAfterClose => ~trackerArmed)
  /\ consolidateSawTracker' = trackerArmed
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, turn1State, turn2BrowserUsed,
                 clobberedTurn2Browser, latchLatched, reprobe1PC, reprobe2PC, spuriousHandback>>

\* Turn 1 is abandoned before `finally:` runs; Turn 2 starts and uses the browser (`browser.used = True`).
Turn1AbandonAndTurn2Starts ==
  /\ turn1State = "running"
  /\ turn1State' = "abandoned_pending_finally"
  /\ turn2BrowserUsed' = TRUE
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 clobberedTurn2Browser, latchLatched, reprobe1PC, reprobe2PC, spuriousHandback>>

\* Turn 1's late `finally:` runs (`session.py:7193-7231`).
Turn1LateFinally ==
  /\ turn1State = "abandoned_pending_finally"
  /\ turn1State' = "finalized"
  /\ trackerArmed' = FALSE
  /\ IF turn2BrowserUsed /\ ~FixLateFinalizerOwnership THEN
       /\ turn2BrowserUsed' = FALSE
       /\ clobberedTurn2Browser' = TRUE
     ELSE
       UNCHANGED <<turn2BrowserUsed, clobberedTurn2Browser>>
  /\ UNCHANGED <<replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 latchLatched, reprobe1PC, reprobe2PC, spuriousHandback>>

\* Shared `_VerifierLatch`: Session 1 starts a re-probe (`session.py:8680-8686`).
StartReprobe1 ==
  /\ latchLatched
  /\ reprobe1PC = "idle"
  /\ reprobe1PC' = "probing"
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 turn1State, turn2BrowserUsed, clobberedTurn2Browser,
                 latchLatched, reprobe2PC, spuriousHandback>>

\* Shared `_VerifierLatch`: Session 2 concurrently starts a second re-probe while Session 1 awaits LLM.
StartReprobe2 ==
  /\ latchLatched
  /\ reprobe2PC = "idle"
  /\ (FixVerifierLatchReprobeGuard => reprobe1PC # "probing")
  /\ reprobe2PC' = "probing"
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 turn1State, turn2BrowserUsed, clobberedTurn2Browser,
                 latchLatched, reprobe1PC, spuriousHandback>>

\* Session 1's re-probe succeeds and clears `latch.latched = FALSE` (`session.py:8824`).
Reprobe1Succeeds ==
  /\ reprobe1PC = "probing"
  /\ reprobe1PC' = "done"
  /\ latchLatched' = FALSE
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 turn1State, turn2BrowserUsed, clobberedTurn2Browser,
                 reprobe2PC, spuriousHandback>>

\* Session 2's concurrent re-probe fails and checks `if self._verifier_latch.latched:` (`session.py:8895`).
Reprobe2Fails ==
  /\ reprobe2PC = "probing"
  /\ reprobe2PC' = "done"
  /\ IF ~latchLatched /\ ~FixVerifierLatchReprobeGuard THEN
       spuriousHandback' = TRUE
     ELSE
       UNCHANGED spuriousHandback
  /\ UNCHANGED <<trackerArmed, replacementPending, overwroteUserAnswer, consolidateSawTracker,
                 turn1State, turn2BrowserUsed, clobberedTurn2Browser, latchLatched, reprobe1PC>>

Next ==
  \/ RetryExhaustedApology
  \/ SpawnConsolidate
  \/ Turn1AbandonAndTurn2Starts
  \/ Turn1LateFinally
  \/ StartReprobe1
  \/ StartReprobe2
  \/ Reprobe1Succeeds
  \/ Reprobe2Fails

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ trackerArmed \in BOOLEAN
  /\ replacementPending \in BOOLEAN
  /\ overwroteUserAnswer \in BOOLEAN
  /\ consolidateSawTracker \in BOOLEAN
  /\ turn1State \in {"running", "abandoned_pending_finally", "finalized"}
  /\ turn2BrowserUsed \in BOOLEAN
  /\ clobberedTurn2Browser \in BOOLEAN
  /\ latchLatched \in BOOLEAN
  /\ reprobe1PC \in {"idle", "probing", "done"}
  /\ reprobe2PC \in {"idle", "probing", "done"}
  /\ spuriousHandback \in BOOLEAN

HandbackBeforeApology == ~overwroteUserAnswer
BackgroundDetachedFromTurn == ~consolidateSawTracker
LateFinalizerIsolated == ~clobberedTurn2Browser
VerifierLatchCleanReprobe == ~spuriousHandback
====
