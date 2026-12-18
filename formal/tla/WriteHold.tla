---- MODULE WriteHold ----
\* Formal model of the 4-party write-relay approval protocol:
\*   `anton/core/utils/write_hold.py` (`approve_held_write`, `_drop_unapproved`, `_await_send`)
\*   + `anton/core/utils/scratchpad.py` (`ask_approval_choice`, `WriteGate.unanswered`)
\*   + Cowork / Recording Proxy (signed approval valid 120s) + Write Relay.
\*
\* Promise:
\*   1. AtMostOnceSent: A held write request is sent to the upstream host at most once.
\*   2. NoFalseNothingSent: Anton never returns `_refusal` ("Nothing was sent") if the
\*      request was already sent OR a signed approval is still in flight that can send it.
\*   3. NoPostStopSend: If the user hits Stop during `_await_send`, the pending request
\*      is cancelled so a delayed proxy approval does not execute the write after Stop.
EXTENDS Naturals

CONSTANTS
  MaxCalls,           \* max invocations of `approve_held_write(pending_id)` (e.g. 2)
  FixTrackStreamed,   \* FALSE = write_hold.py:378 (`cause in ("error", "timeout")`); TRUE = check cardEverStreamed
  FixCancelOnPollStop \* FALSE = write_hold.py:414-440 (no CancelledError handler); TRUE = cancel on Stop

VARIABLES
  relayState,          \* "pending" | "sent" | "cancelled" | "expired"
  approvalInFlight,    \* BOOLEAN: recording proxy holds a signed approval for this pending_id
  cardEverStreamed,    \* BOOLEAN: any earlier call streamed an approval card for this pending_id
  gateUnanswered,      \* BOOLEAN: `WriteGate.unanswered` set on timeout (scratchpad.py:577)
  antonPC,             \* "idle" | "eliciting" | "dropping" | "polling" | "stopped" | "done"
  dropCause,           \* "none" | "cancelled" | "timeout" | "error" | "unanswered_earlier"
  calls,               \* 0..MaxCalls
  sentCount,           \* 0..MaxCalls
  reportedNothingSent, \* BOOLEAN: latched TRUE when `_refusal` ("Nothing was sent") is returned
  stoppedDuringPoll,   \* BOOLEAN: latched TRUE when Stop hit during `_await_send`
  sentAfterStop        \* BOOLEAN: latched TRUE when relay sends after Stop during `_await_send`

vars == <<relayState, approvalInFlight, cardEverStreamed, gateUnanswered,
          antonPC, dropCause, calls, sentCount,
          reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

Init ==
  /\ relayState = "pending"
  /\ approvalInFlight = FALSE
  /\ cardEverStreamed = FALSE
  /\ gateUnanswered = FALSE
  /\ antonPC = "idle"
  /\ dropCause = "none"
  /\ calls = 0
  /\ sentCount = 0
  /\ reportedNothingSent = FALSE
  /\ stoppedDuringPoll = FALSE
  /\ sentAfterStop = FALSE

\* `approve_held_write` (write_hold.py:287-334) -> `ask_approval_choice` (scratchpad.py:538-580).
StartCall ==
  /\ antonPC = "idle"
  /\ relayState = "pending"
  /\ calls < MaxCalls
  /\ calls' = calls + 1
  /\ IF gateUnanswered
     THEN \* `scratchpad.py:557-558`: immediately returns cause="unanswered_earlier" without streaming card.
          /\ antonPC' = "dropping"
          /\ dropCause' = "unanswered_earlier"
          /\ UNCHANGED cardEverStreamed
     ELSE /\ antonPC' = "eliciting"
          /\ dropCause' = "none"
          /\ cardEverStreamed' = TRUE
  /\ UNCHANGED <<relayState, approvalInFlight, gateUnanswered,
                 sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* User clicks Approve on Cowork card -> recording proxy signs approval; anton enters `_await_send`.
UserApprove ==
  /\ antonPC = "eliciting"
  /\ approvalInFlight' = TRUE
  /\ antonPC' = "polling"
  /\ UNCHANGED <<relayState, cardEverStreamed, gateUnanswered, dropCause,
                 calls, sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* Elicitor times out (`scratchpad.py:577` sets `gate.unanswered = True`) right as Cowork accepts
\* Approve (documented at `write_hold.py:367, 374-376`).
ElicitTimeoutRacingApprove ==
  /\ antonPC = "eliciting"
  /\ gateUnanswered' = TRUE
  /\ approvalInFlight' = TRUE
  /\ antonPC' = "dropping"
  /\ dropCause' = "timeout"
  /\ UNCHANGED <<relayState, cardEverStreamed, calls, sentCount,
                 reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* User explicitly clicks Cancel on the card (no approval signed).
ElicitCancel ==
  /\ antonPC = "eliciting"
  /\ antonPC' = "dropping"
  /\ dropCause' = "cancelled"
  /\ UNCHANGED <<relayState, approvalInFlight, cardEverStreamed, gateUnanswered,
                 calls, sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* `_drop_unapproved` (write_hold.py:365-383) -> `relay.cancel` succeeds on pending request.
DropCancelConfirmed ==
  /\ antonPC = "dropping"
  /\ relayState = "pending"
  /\ relayState' = "cancelled"
  /\ approvalInFlight' = FALSE
  /\ reportedNothingSent' = TRUE
  /\ antonPC' = "done"
  /\ dropCause' = "none"
  /\ UNCHANGED <<cardEverStreamed, gateUnanswered, calls, sentCount,
                 stoppedDuringPoll, sentAfterStop>>

\* `_drop_unapproved` (write_hold.py:373-378) -> `relay.cancel` returns `_UNCONFIRMED` (RelayUnavailable).
DropCancelUnconfirmed ==
  /\ antonPC = "dropping"
  /\ antonPC' = "idle"
  /\ dropCause' = "none"
  /\ LET treatUncertain ==
           IF FixTrackStreamed
           THEN (dropCause \in {"error", "timeout"} \/ cardEverStreamed)
           ELSE (dropCause \in {"error", "timeout"})
     IN reportedNothingSent' = (reportedNothingSent \/ ~treatUncertain)
  /\ UNCHANGED <<relayState, approvalInFlight, cardEverStreamed, gateUnanswered,
                 calls, sentCount, stoppedDuringPoll, sentAfterStop>>

\* `_drop_unapproved` (write_hold.py:379-383) -> relay already moved past pending -> `_moved_on`.
DropMovedOn ==
  /\ antonPC = "dropping"
  /\ relayState = "sent"
  /\ antonPC' = "done"
  /\ dropCause' = "none"
  /\ UNCHANGED <<relayState, approvalInFlight, cardEverStreamed, gateUnanswered,
                 calls, sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* `_await_send` (write_hold.py:414-440) polls and sees `relayState = "sent"`.
PollSeeSent ==
  /\ antonPC = "polling"
  /\ relayState = "sent"
  /\ antonPC' = "done"
  /\ UNCHANGED <<relayState, approvalInFlight, cardEverStreamed, gateUnanswered,
                 dropCause, calls, sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* `_await_send` (write_hold.py:436-463) hits 90s deadline while still pending -> `_cancel_unapproved`.
PollDeadlineCancel ==
  /\ antonPC = "polling"
  /\ relayState = "pending"
  /\ relayState' = "cancelled"
  /\ approvalInFlight' = FALSE
  /\ antonPC' = "done"
  /\ UNCHANGED <<cardEverStreamed, gateUnanswered, dropCause, calls, sentCount,
                 reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

\* User hits Stop (`asyncio.CancelledError`) while anton is inside `_await_send` (write_hold.py:414-440).
StopDuringPoll ==
  /\ antonPC = "polling"
  /\ antonPC' = "stopped"
  /\ stoppedDuringPoll' = TRUE
  /\ IF FixCancelOnPollStop /\ relayState = "pending"
     THEN /\ relayState' = "cancelled"
          /\ approvalInFlight' = FALSE
     ELSE UNCHANGED <<relayState, approvalInFlight>>
  /\ UNCHANGED <<cardEverStreamed, gateUnanswered, dropCause, calls, sentCount,
                 reportedNothingSent, sentAfterStop>>

\* Recording proxy asynchronously delivers its signed approval (valid 120s) to the relay.
ProxyDeliversApproval ==
  /\ approvalInFlight
  /\ relayState = "pending"
  /\ relayState' = "sent"
  /\ approvalInFlight' = FALSE
  /\ sentCount' = sentCount + 1
  /\ sentAfterStop' = (sentAfterStop \/ stoppedDuringPoll)
  /\ UNCHANGED <<cardEverStreamed, gateUnanswered, antonPC, dropCause, calls,
                 reportedNothingSent, stoppedDuringPoll>>

\* Relay expires an unapproved pending request.
RelayExpires ==
  /\ relayState = "pending"
  /\ relayState' = "expired"
  /\ approvalInFlight' = FALSE
  /\ UNCHANGED <<cardEverStreamed, gateUnanswered, antonPC, dropCause, calls,
                 sentCount, reportedNothingSent, stoppedDuringPoll, sentAfterStop>>

Next ==
  \/ StartCall
  \/ UserApprove
  \/ ElicitTimeoutRacingApprove
  \/ ElicitCancel
  \/ DropCancelConfirmed
  \/ DropCancelUnconfirmed
  \/ DropMovedOn
  \/ PollSeeSent
  \/ PollDeadlineCancel
  \/ StopDuringPoll
  \/ ProxyDeliversApproval
  \/ RelayExpires

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ relayState \in {"pending", "sent", "cancelled", "expired"}
  /\ approvalInFlight \in BOOLEAN
  /\ cardEverStreamed \in BOOLEAN
  /\ gateUnanswered \in BOOLEAN
  /\ antonPC \in {"idle", "eliciting", "dropping", "polling", "stopped", "done"}
  /\ dropCause \in {"none", "cancelled", "timeout", "error", "unanswered_earlier"}
  /\ calls \in 0..MaxCalls
  /\ sentCount \in 0..MaxCalls
  /\ reportedNothingSent \in BOOLEAN
  /\ stoppedDuringPoll \in BOOLEAN
  /\ sentAfterStop \in BOOLEAN

AtMostOnceSent == sentCount <= 1
NoFalseNothingSent == ~(reportedNothingSent /\ (sentCount > 0 \/ approvalInFlight))
NoPostStopSend == ~sentAfterStop
====
