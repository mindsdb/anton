---- MODULE LiveAppSlots ----
\* Formal model of `anton/core/artifacts/live_app_slots.py` (`launch_live_app`).
\*
\* Promise:
\*   1. NoOrphanedClaim: When no launch holds the lock, no slot is left in
\*      `hostRecord[s] = "claimed"` without a corresponding `launched` or `launch_failed`.
\*   2. NoUnapprovedClobber: A cold-start launch (`phase1Own = "none"`) never
\*      claims/overwrites a newer running build launched while its approval card waited.
\*   3. HostSlotAgreement: When no launch holds the lock, every slot with
\*      `hostRecord[s] = "launched"` is actually running an app in that slot (not wiped empty),
\*      and every slot running an anton-launched app has `hostRecord[s] = "launched"`.
EXTENDS Naturals

CONSTANTS
  FixOrphanClaimOnBusyRetry, \* FALSE = live_app_slots.py:1431-1466; TRUE = report launch_failed(claimedSlot) before retry
  FixPhase3OwnGuard,         \* FALSE = live_app_slots.py:1411 (`if own is not None`); TRUE = abort if app appeared since P1
  FixRecordLaunchedStop,     \* FALSE = live_app_slots.py:1587-1590 + 1468; TRUE = check commit / call launch_failed on Stop
  AllowBusy409,              \* enable 409 slot_busy race on POST /launch
  AllowStop                  \* enable Stop (CancelledError) racing with host.launched commit

Workers == {"w1", "w2"}
Slots == {"s1", "s2"}
BuildOf(w) == IF w = "w1" THEN 1 ELSE 2

VARIABLES
  lockHolder,     \* "none" | "w1" | "w2" (`host.launch_lock()`)
  slotState,      \* [Slots -> "empty" | "running"]
  slotOwner,      \* [Slots -> "none" | "ext" | "w1" | "w2"]
  slotBuild,      \* [Slots -> 0..2]
  hostRecord,     \* [Slots -> "empty" | "claimed" | "launched"]
  pc,             \* [Workers -> "idle"|"p1_locked"|"card_wait"|"p3_plan"|"p3_slot"|"claimed"|"reset_done"|"launched_slot"|"done"|"aborted"]
  phase1Own,      \* [Workers -> "none" | "s1" | "s2"]
  targetSlot,     \* [Workers -> "none" | "s1" | "s2"]
  claimedSlot,    \* [Workers -> "none" | "s1" | "s2"]
  busyLeft,       \* [Workers -> 0..1]
  clobberedNewer  \* BOOLEAN: latched TRUE if cold-start launch clobbered a newer build

vars == <<lockHolder, slotState, slotOwner, slotBuild, hostRecord,
          pc, phase1Own, targetSlot, claimedSlot, busyLeft, clobberedNewer>>

\* Mirrors `running_slot(statuses, app_id, launcher)` for this user's app.
RunningOwnSlot ==
  IF slotState["s1"] = "running" /\ slotOwner["s1"] \in Workers THEN "s1"
  ELSE IF slotState["s2"] = "running" /\ slotOwner["s2"] \in Workers THEN "s2"
  ELSE "none"

\* Mirrors `plan_slot(...)` picking own running slot if any, else first empty slot.
PlannedSlot ==
  IF RunningOwnSlot # "none" THEN RunningOwnSlot
  ELSE IF slotState["s1"] = "empty" THEN "s1"
  ELSE IF slotState["s2"] = "empty" THEN "s2"
  ELSE "none"

Init ==
  /\ lockHolder = "none"
  /\ slotState = [s \in Slots |-> "empty"]
  /\ slotOwner = [s \in Slots |-> "none"]
  /\ slotBuild = [s \in Slots |-> 0]
  /\ hostRecord = [s \in Slots |-> "empty"]
  /\ pc = [w \in Workers |-> "idle"]
  /\ phase1Own = [w \in Workers |-> "none"]
  /\ targetSlot = [w \in Workers |-> "none"]
  /\ claimedSlot = [w \in Workers |-> "none"]
  /\ busyLeft = [w \in Workers |-> 1]
  /\ clobberedNewer = FALSE

\* Phase 1 (`live_app_slots.py:1329-1337`): acquire launch_lock, read statuses, record `own`, release lock for card.
Phase1ReadAndCard(w) ==
  /\ pc[w] = "idle"
  /\ lockHolder = "none"
  /\ PlannedSlot # "none"
  /\ phase1Own' = [phase1Own EXCEPT ![w] = RunningOwnSlot]
  /\ pc' = [pc EXCEPT ![w] = "card_wait"]
  /\ UNCHANGED <<lockHolder, slotState, slotOwner, slotBuild, hostRecord,
                 targetSlot, claimedSlot, busyLeft, clobberedNewer>>

\* Phase 3 start (`live_app_slots.py:1394-1413`): user approved card; acquire launch_lock, re-plan slot.
Phase3AcquireAndPlan(w) ==
  /\ pc[w] = "card_wait"
  /\ lockHolder = "none"
  /\ LET ownNow == RunningOwnSlot
         chosen == PlannedSlot
     IN IF chosen = "none" THEN
          /\ pc' = [pc EXCEPT ![w] = "aborted"]
          /\ UNCHANGED <<lockHolder, targetSlot>>
        ELSE IF (phase1Own[w] # "none" /\ ownNow # phase1Own[w])
                \/ (FixPhase3OwnGuard /\ phase1Own[w] = "none" /\ ownNow # "none") THEN
          \* `_slots_changed()` aborts launch before touching any slot (`L1411-1412`).
          /\ pc' = [pc EXCEPT ![w] = "aborted"]
          /\ UNCHANGED <<lockHolder, targetSlot>>
        ELSE
          /\ lockHolder' = w
          /\ targetSlot' = [targetSlot EXCEPT ![w] = chosen]
          /\ pc' = [pc EXCEPT ![w] = "p3_slot"]
  /\ UNCHANGED <<slotState, slotOwner, slotBuild, hostRecord,
                 phase1Own, claimedSlot, busyLeft, clobberedNewer>>

\* `_claim` (`live_app_slots.py:1425-1432`): if target slot is running, claim it on host.
ClaimRunningSlot(w) ==
  /\ pc[w] = "p3_slot"
  /\ lockHolder = w
  /\ LET s == targetSlot[w]
     IN /\ slotState[s] = "running"
        /\ hostRecord' = [hostRecord EXCEPT ![s] = "claimed"]
        /\ claimedSlot' = [claimedSlot EXCEPT ![w] = s]
        /\ clobberedNewer' = (clobberedNewer \/ (phase1Own[w] = "none" /\ slotBuild[s] > BuildOf(w)))
        /\ pc' = [pc EXCEPT ![w] = "claimed"]
  /\ UNCHANGED <<lockHolder, slotState, slotOwner, slotBuild,
                 phase1Own, targetSlot, busyLeft>>

\* `_reset` + `_wait_for_restart` (`live_app_slots.py:1433-1435`): reset claimed slot back to empty.
ResetClaimedSlot(w) ==
  /\ pc[w] = "claimed"
  /\ lockHolder = w
  /\ LET s == targetSlot[w]
     IN /\ slotState' = [slotState EXCEPT ![s] = "empty"]
        /\ slotOwner' = [slotOwner EXCEPT ![s] = "none"]
        /\ slotBuild' = [slotBuild EXCEPT ![s] = 0]
        /\ pc' = [pc EXCEPT ![w] = "reset_done"]
  /\ UNCHANGED <<lockHolder, hostRecord, phase1Own, targetSlot, claimedSlot, busyLeft, clobberedNewer>>

\* `_send_launch` succeeds (`live_app_slots.py:1440-1443`): slot is empty (either directly or after reset).
SendLaunchSuccess(w) ==
  /\ pc[w] \in {"p3_slot", "reset_done"}
  /\ lockHolder = w
  /\ LET s == targetSlot[w]
     IN /\ slotState[s] = "empty"
        /\ slotState' = [slotState EXCEPT ![s] = "running"]
        /\ slotOwner' = [slotOwner EXCEPT ![s] = w]
        /\ slotBuild' = [slotBuild EXCEPT ![s] = BuildOf(w)]
        /\ pc' = [pc EXCEPT ![w] = "launched_slot"]
  /\ UNCHANGED <<lockHolder, hostRecord, phase1Own, targetSlot, claimedSlot, busyLeft, clobberedNewer>>

\* `_send_launch` receives 409 `slot_busy` (`live_app_slots.py:1448-1466`): another actor took `s`,
\* so worker retries once by re-planning into another free slot.
SendLaunchBusyRetry(w) ==
  /\ AllowBusy409
  /\ pc[w] \in {"p3_slot", "reset_done"}
  /\ lockHolder = w
  /\ busyLeft[w] > 0
  /\ LET s == targetSlot[w]
         \* Slot `s` was taken by an external actor (409 slot_busy).
         otherSlot == IF s = "s1" THEN "s2" ELSE "s1"
     IN /\ slotState[s] = "empty"
        /\ slotState[otherSlot] = "empty"
        /\ slotState' = [slotState EXCEPT ![s] = "running"]
        /\ slotOwner' = [slotOwner EXCEPT ![s] = "ext"]
        /\ slotBuild' = [slotBuild EXCEPT ![s] = 0]
        /\ busyLeft' = [busyLeft EXCEPT ![w] = busyLeft[w] - 1]
        /\ targetSlot' = [targetSlot EXCEPT ![w] = otherSlot]
        /\ pc' = [pc EXCEPT ![w] = "p3_slot"]
        /\ IF FixOrphanClaimOnBusyRetry /\ claimedSlot[w] # "none"
           THEN /\ hostRecord' = [hostRecord EXCEPT ![claimedSlot[w]] = "empty"]
                /\ claimedSlot' = [claimedSlot EXCEPT ![w] = "none"]
           ELSE UNCHANGED <<hostRecord, claimedSlot>>
  /\ UNCHANGED <<lockHolder, phase1Own, clobberedNewer>>

\* `_record_launched` normal completion (`live_app_slots.py:1444-1447, 1583-1590`).
RecordLaunchedSuccess(w) ==
  /\ pc[w] = "launched_slot"
  /\ lockHolder = w
  /\ LET s == targetSlot[w]
     IN /\ hostRecord' = [hostRecord EXCEPT ![s] = "launched"]
        /\ claimedSlot' = [claimedSlot EXCEPT ![w] = IF claimedSlot[w] = s THEN "none" ELSE claimedSlot[w]]
        /\ lockHolder' = "none"
        /\ pc' = [pc EXCEPT ![w] = "done"]
  /\ UNCHANGED <<slotState, slotOwner, slotBuild, phase1Own, targetSlot, busyLeft, clobberedNewer>>

\* `_record_launched` Stop race (`live_app_slots.py:1527-1550, 1587-1590, 1468-1470`):
\* `host.launched` commits right as `CancelledError` lands on `_finish_mutation(..., cancel_on_stop=True)`.
\* `_record_launched` resets the slot in `except BaseException:`; when `claimedSlot = "none"`,
\* `L1468` skips `_report_launch_failed`, leaving `hostRecord[s] = "launched"` for an empty slot!
RecordLaunchedCommitThenStop(w) ==
  /\ AllowStop
  /\ pc[w] = "launched_slot"
  /\ lockHolder = w
  /\ LET s == targetSlot[w]
     IN IF FixRecordLaunchedStop THEN
          \* Fixed: either recognize `host.launched` committed and keep slot, or call `launch_failed(s)` on reset.
          /\ slotState' = [slotState EXCEPT ![s] = "empty"]
          /\ slotOwner' = [slotOwner EXCEPT ![s] = "none"]
          /\ slotBuild' = [slotBuild EXCEPT ![s] = 0]
          /\ hostRecord' = [hostRecord EXCEPT ![s] = "empty"]
          /\ claimedSlot' = [claimedSlot EXCEPT ![w] = "none"]
          /\ lockHolder' = "none"
          /\ pc' = [pc EXCEPT ![w] = "aborted"]
        ELSE
          \* Current code: `host.launched` committed, `_finish_mutation` still raises CancelledError,
          \* `_record_launched` resets slot, and `L1468` only calls `launch_failed` if `claimedSlot # "none"`.
          /\ slotState' = [slotState EXCEPT ![s] = "empty"]
          /\ slotOwner' = [slotOwner EXCEPT ![s] = "none"]
          /\ slotBuild' = [slotBuild EXCEPT ![s] = 0]
          /\ hostRecord' =
               IF claimedSlot[w] = s THEN [hostRecord EXCEPT ![s] = "empty"]
               ELSE [hostRecord EXCEPT ![s] = "launched"]
          /\ claimedSlot' = [claimedSlot EXCEPT ![w] = "none"]
          /\ lockHolder' = "none"
          /\ pc' = [pc EXCEPT ![w] = "aborted"]
  /\ UNCHANGED <<phase1Own, targetSlot, busyLeft, clobberedNewer>>

Next ==
  \E w \in Workers:
    \/ Phase1ReadAndCard(w)
    \/ Phase3AcquireAndPlan(w)
    \/ ClaimRunningSlot(w)
    \/ ResetClaimedSlot(w)
    \/ SendLaunchSuccess(w)
    \/ SendLaunchBusyRetry(w)
    \/ RecordLaunchedSuccess(w)
    \/ RecordLaunchedCommitThenStop(w)

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ lockHolder \in {"none"} \cup Workers
  /\ slotState \in [Slots -> {"empty", "running"}]
  /\ slotOwner \in [Slots -> {"none", "ext"} \cup Workers]
  /\ slotBuild \in [Slots -> 0..2]
  /\ hostRecord \in [Slots -> {"empty", "claimed", "launched"}]
  /\ pc \in [Workers -> {"idle", "card_wait", "p3_slot", "claimed", "reset_done", "launched_slot", "done", "aborted"}]
  /\ phase1Own \in [Workers -> {"none"} \cup Slots]
  /\ targetSlot \in [Workers -> {"none"} \cup Slots]
  /\ claimedSlot \in [Workers -> {"none"} \cup Slots]
  /\ busyLeft \in [Workers -> 0..1]
  /\ clobberedNewer \in BOOLEAN

NoOrphanedClaim ==
  (lockHolder = "none") => \A s \in Slots: hostRecord[s] # "claimed"

NoUnapprovedClobber == ~clobberedNewer

HostSlotAgreement ==
  (lockHolder = "none") =>
    \A s \in Slots:
      /\ (hostRecord[s] = "launched" => slotState[s] = "running" /\ slotOwner[s] \in Workers)
      /\ (slotState[s] = "running" /\ slotOwner[s] \in Workers => hostRecord[s] = "launched")
====
