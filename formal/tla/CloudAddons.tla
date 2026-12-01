---- MODULE CloudAddons ----
\* Formal model of mid-turn user addons (`anton/cloud_turn/addons.py` + `anton/core/session.py`).
\*
\* Promise:
\*   1. NoContradictoryDisposition: An addon for which `already_read` was emitted
\*      is never subsequently emitted as `returned` (re-running a withdrawn message).
\*   2. NoReadWithoutRealCompletion: An addon is never emitted as `read` unless a
\*      real (non-apology) model call completed after seeing it.
\*   3. NoAlreadyReadOnRefusedOrWithdrawn: Withdrawing a refused or already-withdrawn
\*      addon never emits `already_read`.
\*   4. AllAcceptedResolvedAtEnd: When the turn ends, every accepted addon has
\*      reached a terminal state (`read`, `withdrawn`, or `returned`).
EXTENDS FiniteSets

CONSTANTS
  Addons,               \* e.g. {a1, a2}
  FixWithdrawInFlight,  \* FALSE = addons.py:159 + session.py:6178; TRUE = track in-flight withdraw
  FixApologyRead,       \* FALSE = session.py:7080-7128 -> 5885; TRUE = apology skips confirm_read
  FixWithdrawTerminal   \* FALSE = addons.py:153-160 (refused/withdrawn -> already_read); TRUE = keep terminal state

VARIABLES
  turnState,           \* "before", "running", "ended"
  qState,              \* [Addons -> "none"|"queued"|"in_flight"|"seen"|"withdrawn"|"returned"|"refused"]
  addonState,          \* [Addons -> "none"|"added"|"read"|"withdrawn"|"returned"|"refused"]
  withdrawPending,     \* [Addons -> BOOLEAN] withdraw arrived while addon was in_flight (fixed mode)
  emittedAlreadyRead,  \* [Addons -> BOOLEAN]
  emittedReturned,     \* [Addons -> BOOLEAN]
  emittedRead,         \* [Addons -> BOOLEAN]
  realModelSaw,        \* [Addons -> BOOLEAN]
  alreadyReadOnWithdrawn \* [Addons -> BOOLEAN]: duplicate withdraw on already-withdrawn emitted already_read

vars == <<turnState, qState, addonState, withdrawPending,
          emittedAlreadyRead, emittedReturned, emittedRead, realModelSaw, alreadyReadOnWithdrawn>>

Init ==
  /\ turnState = "before"
  /\ qState = [a \in Addons |-> "none"]
  /\ addonState = [a \in Addons |-> "none"]
  /\ withdrawPending = [a \in Addons |-> FALSE]
  /\ emittedAlreadyRead = [a \in Addons |-> FALSE]
  /\ emittedReturned = [a \in Addons |-> FALSE]
  /\ emittedRead = [a \in Addons |-> FALSE]
  /\ realModelSaw = [a \in Addons |-> FALSE]
  /\ alreadyReadOnWithdrawn = [a \in Addons |-> FALSE]

\* `ChatSession._turn_stream_inner` (session.py:6634): marks turn running & announces ready.
TurnStart ==
  /\ turnState = "before"
  /\ turnState' = "running"
  /\ UNCHANGED <<qState, addonState, withdrawPending,
                 emittedAlreadyRead, emittedReturned, emittedRead, realModelSaw, alreadyReadOnWithdrawn>>

\* `CloudAddons._add` (addons.py:108-142) -> `ChatSession.add_user_input` (session.py:6154-6173).
DeliverAdd(a) ==
  /\ addonState[a] = "none"
  /\ IF turnState = "running"
     THEN /\ qState' = [qState EXCEPT ![a] = "queued"]
          /\ addonState' = [addonState EXCEPT ![a] = "added"]
     ELSE /\ qState' = [qState EXCEPT ![a] = "refused"]
          /\ addonState' = [addonState EXCEPT ![a] = "refused"]
  /\ UNCHANGED <<turnState, withdrawPending,
                 emittedAlreadyRead, emittedReturned, emittedRead, realModelSaw, alreadyReadOnWithdrawn>>

\* `ChatSession._take_user_input_block` (session.py:6208-6236): moves queued addon to in_flight.
TakeBlock(a) ==
  /\ turnState = "running"
  /\ qState[a] = "queued"
  /\ qState' = [qState EXCEPT ![a] = "in_flight"]
  /\ UNCHANGED <<turnState, addonState, withdrawPending,
                 emittedAlreadyRead, emittedReturned, emittedRead, realModelSaw, alreadyReadOnWithdrawn>>

\* `ChatSession._confirm_user_inputs_read` (session.py:6238-6253) -> `CloudAddons.mark_read` (addons.py:81-87).
ModelComplete ==
  /\ turnState = "running"
  /\ \E a \in Addons: qState[a] = "in_flight"
  /\ qState' = [a \in Addons |-> IF qState[a] = "in_flight" THEN "seen" ELSE qState[a]]
  /\ addonState' = [a \in Addons |-> IF qState[a] = "in_flight" THEN "read" ELSE addonState[a]]
  /\ emittedRead' = [a \in Addons |-> emittedRead[a] \/ qState[a] = "in_flight"]
  /\ realModelSaw' = [a \in Addons |-> realModelSaw[a] \/ qState[a] = "in_flight"]
  /\ withdrawPending' = [a \in Addons |->
        IF qState[a] = "in_flight" THEN FALSE ELSE withdrawPending[a]]
  /\ UNCHANGED <<turnState, emittedAlreadyRead, emittedReturned, alreadyReadOnWithdrawn>>

\* `ChatSession._turn_stream_inner` (session.py:7080-7128) -> `plan_stream_with_recovery` (session.py:5885):
\* retry-exhausted apology call completes while an unread addon is still in `_user_inputs_in_flight`.
RetryExhaustedApology ==
  /\ turnState = "running"
  /\ \E a \in Addons: qState[a] = "in_flight"
  /\ IF FixApologyRead
     THEN UNCHANGED <<qState, addonState, emittedRead>>
     ELSE /\ qState' = [a \in Addons |-> IF qState[a] = "in_flight" THEN "seen" ELSE qState[a]]
          /\ addonState' = [a \in Addons |-> IF qState[a] = "in_flight" THEN "read" ELSE addonState[a]]
          /\ emittedRead' = [a \in Addons |-> emittedRead[a] \/ qState[a] = "in_flight"]
  /\ UNCHANGED <<turnState, withdrawPending, emittedAlreadyRead, emittedReturned, realModelSaw, alreadyReadOnWithdrawn>>

\* `CloudAddons._withdraw` (addons.py:144-164) -> `ChatSession.withdraw_user_input` (session.py:6175-6183).
\* Per `contract.py:106-109`, unknown or refused ids intentionally answer `already_read`;
\* withdrawing an already-`withdrawn` addon must stay `withdrawn` (idempotent), and
\* withdrawing an `in_flight` addon marks `withdrawPending` so `take_unread_user_inputs`
\* drops it instead of contradicting `already_read` with `returned`.
DeliverWithdraw(a) ==
  /\ addonState[a] # "none"
  /\ IF qState[a] = "queued" THEN
       /\ qState' = [qState EXCEPT ![a] = "withdrawn"]
       /\ addonState' = [addonState EXCEPT ![a] = "withdrawn"]
       /\ UNCHANGED <<withdrawPending, emittedAlreadyRead, emittedReturned, alreadyReadOnWithdrawn>>
     ELSE IF addonState[a] = "returned" THEN
       /\ emittedReturned' = [emittedReturned EXCEPT ![a] = TRUE]
       /\ UNCHANGED <<qState, addonState, withdrawPending, emittedAlreadyRead, alreadyReadOnWithdrawn>>
     ELSE IF addonState[a] = "withdrawn" THEN
       IF FixWithdrawTerminal THEN
         UNCHANGED <<qState, addonState, withdrawPending, emittedAlreadyRead, emittedReturned, alreadyReadOnWithdrawn>>
       ELSE
         /\ emittedAlreadyRead' = [emittedAlreadyRead EXCEPT ![a] = TRUE]
         /\ alreadyReadOnWithdrawn' = [alreadyReadOnWithdrawn EXCEPT ![a] = TRUE]
         /\ UNCHANGED <<qState, addonState, withdrawPending, emittedReturned>>
     ELSE IF qState[a] = "in_flight" /\ FixWithdrawInFlight THEN
       /\ withdrawPending' = [withdrawPending EXCEPT ![a] = TRUE]
       /\ emittedAlreadyRead' = [emittedAlreadyRead EXCEPT ![a] = TRUE]
       /\ UNCHANGED <<qState, addonState, emittedReturned, alreadyReadOnWithdrawn>>
     ELSE
       /\ emittedAlreadyRead' = [emittedAlreadyRead EXCEPT ![a] = TRUE]
       /\ UNCHANGED <<qState, addonState, withdrawPending, emittedReturned, alreadyReadOnWithdrawn>>
  /\ UNCHANGED <<turnState, emittedRead, realModelSaw>>

\* `CloudAddons.return_unread` (addons.py:89-106) -> `ChatSession.take_unread_user_inputs` (session.py:6185-6196).
TurnEndReturnUnread ==
  /\ turnState = "running"
  /\ turnState' = "ended"
  /\ qState' = [a \in Addons |->
        IF qState[a] \in {"queued", "in_flight"} THEN
          IF FixWithdrawInFlight /\ withdrawPending[a] THEN "withdrawn" ELSE "returned"
        ELSE qState[a]]
  /\ addonState' = [a \in Addons |->
        IF qState[a] \in {"queued", "in_flight"} THEN
          IF FixWithdrawInFlight /\ withdrawPending[a] THEN "withdrawn" ELSE "returned"
        ELSE addonState[a]]
  /\ emittedReturned' = [a \in Addons |->
        emittedReturned[a] \/ (qState[a] \in {"queued", "in_flight"} /\ ~(FixWithdrawInFlight /\ withdrawPending[a]))]
  /\ withdrawPending' = [a \in Addons |-> FALSE]
  /\ UNCHANGED <<emittedAlreadyRead, emittedRead, realModelSaw, alreadyReadOnWithdrawn>>

Next ==
  \/ TurnStart
  \/ \E a \in Addons: DeliverAdd(a)
  \/ \E a \in Addons: TakeBlock(a)
  \/ ModelComplete
  \/ RetryExhaustedApology
  \/ \E a \in Addons: DeliverWithdraw(a)
  \/ TurnEndReturnUnread

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ turnState \in {"before", "running", "ended"}
  /\ qState \in [Addons -> {"none", "queued", "in_flight", "seen", "withdrawn", "returned", "refused"}]
  /\ addonState \in [Addons -> {"none", "added", "read", "withdrawn", "returned", "refused"}]
  /\ withdrawPending \in [Addons -> BOOLEAN]
  /\ emittedAlreadyRead \in [Addons -> BOOLEAN]
  /\ emittedReturned \in [Addons -> BOOLEAN]
  /\ emittedRead \in [Addons -> BOOLEAN]
  /\ realModelSaw \in [Addons -> BOOLEAN]
  /\ alreadyReadOnWithdrawn \in [Addons -> BOOLEAN]

NoContradictoryDisposition ==
  \A a \in Addons: ~(emittedAlreadyRead[a] /\ emittedReturned[a])

NoReadWithoutRealCompletion ==
  \A a \in Addons: emittedRead[a] => realModelSaw[a]

NoAlreadyReadOnRefusedOrWithdrawn ==
  \A a \in Addons: ~alreadyReadOnWithdrawn[a]

AllAcceptedResolvedAtEnd ==
  (turnState = "ended") => \A a \in Addons: addonState[a] # "added"
====
