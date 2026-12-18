---- MODULE CloudInteractive ----
\* Formal model of interactive stdin-multiplexed bridges:
\*   `anton/cloud_turn/elicitor.py` (`CloudElicitor`),
\*   `anton/cloud_turn/host_tools.py` (`CloudHostTools`),
\*   `anton/cloud_turn/__main__.py` (`start_answer_reader` `on_close`),
\*   `anton/core/interaction/elicit.py` (`elicit`).
\*
\* Promise:
\*   1. WireOrderConsistent: `ask_user_answer_rejected` is never emitted on stdout
\*      before the `ask_user_answered` event that closed the question.
\*   2. NoDroppedHostToolResult: A `host_tool_result` arriving while `CloudHostTools.call`
\*      suspends on a timed-out `yield ToolProgress(...)` is never silently dropped.
\*   3. EofEventuallyWakesQuestion (Liveness): When stdin hits EOF while an `ask_user`
\*      question is open, `CloudElicitor` eventually wakes and closes the question
\*      instead of hanging until the 300s timeout.
EXTENDS Naturals

CONSTANTS
  FixElicitorCloseOnEof,    \* FALSE = cloud_turn/__main__.py:356-367 omits CloudElicitor; TRUE = close wakes question
  FixHostToolDrainAfterYield, \* FALSE = host_tools.py:124-138 breaks on timed_out without re-draining; TRUE = re-drain
  FixRejectWireOrdering     \* FALSE = elicitor.py:119 writes stdout synchronously before TurnEmitter drains; TRUE = queue

VARIABLES
  stdinClosed,        \* BOOLEAN: stdin pipe reached EOF
  qState,             \* "open" | "answered_queued" | "closed"
  wireAnsweredEmitted,\* BOOLEAN: `ask_user_answered` written to stdout
  wireRejectEmitted,  \* BOOLEAN: `ask_user_answer_rejected` written to stdout
  rejectBeforeAnswer, \* BOOLEAN: latched TRUE if reject hit stdout before answered
  htState,            \* "waiting" | "yielding_progress_timed_out" | "done"
  htResultArrived,    \* BOOLEAN: final `host_tool_result` arrived in queue during progress yield
  htDroppedResult     \* BOOLEAN: latched TRUE if `CloudHostTools.call` returned NO_ANSWER_TEXT despite arrived result

vars == <<stdinClosed, qState, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
          htState, htResultArrived, htDroppedResult>>

Init ==
  /\ stdinClosed = FALSE
  /\ qState = "open"
  /\ wireAnsweredEmitted = FALSE
  /\ wireRejectEmitted = FALSE
  /\ rejectBeforeAnswer = FALSE
  /\ htState = "waiting"
  /\ htResultArrived = FALSE
  /\ htDroppedResult = FALSE

\* `CloudElicitor.deliver` (`elicitor.py:91-112`) accepts first answer; `elicit()` enqueues
\* `StreamAskUserAnswered` onto `TurnEmitter._queue` (`elicit.py:349`).
AnswerAccepted ==
  /\ ~stdinClosed
  /\ qState = "open"
  /\ qState' = "answered_queued"
  /\ UNCHANGED <<stdinClosed, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
                 htState, htResultArrived, htDroppedResult>>

\* `TurnEmitter` drain writes `ask_user_answered` to protocol stdout.
DrainAnsweredToWire ==
  /\ qState = "answered_queued"
  /\ qState' = "closed"
  /\ wireAnsweredEmitted' = TRUE
  /\ UNCHANGED <<stdinClosed, wireRejectEmitted, rejectBeforeAnswer,
                 htState, htResultArrived, htDroppedResult>>

\* Second answer arrives while `StreamAskUserAnswered` is still queued in `TurnEmitter` (`elicitor.py:99-124`).
SecondAnswerRejected ==
  /\ ~stdinClosed
  /\ qState = "answered_queued"
  /\ ~wireRejectEmitted
  /\ IF FixRejectWireOrdering THEN
       \* Queued behind `StreamAskUserAnswered` on the same emitter -> never overtakes it.
       UNCHANGED <<wireRejectEmitted, rejectBeforeAnswer>>
     ELSE
       /\ wireRejectEmitted' = TRUE
       /\ rejectBeforeAnswer' = ~wireAnsweredEmitted
  /\ UNCHANGED <<stdinClosed, qState, wireAnsweredEmitted,
                 htState, htResultArrived, htDroppedResult>>

\* Stdin hits EOF (`cloud_turn/stdin.py:217-220` invokes `on_close`).
StdinEOF ==
  /\ ~stdinClosed
  /\ stdinClosed' = TRUE
  /\ UNCHANGED <<qState, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
                 htState, htResultArrived, htDroppedResult>>

\* `CloudElicitor.close()` on stdin EOF (missing in current code `cloud_turn/__main__.py:356-367`!).
ElicitorWakeOnEof ==
  /\ stdinClosed
  /\ qState = "open"
  /\ FixElicitorCloseOnEof
  /\ qState' = "closed"
  /\ wireAnsweredEmitted' = TRUE
  /\ UNCHANGED <<stdinClosed, wireRejectEmitted, rejectBeforeAnswer,
                 htState, htResultArrived, htDroppedResult>>

\* `CloudHostTools.call` (`host_tools.py:113-130`): timeout fires with a progress line in queue;
\* generator suspends at `yield ToolProgress(...)` with `timed_out = True`.
HostToolTimeoutYieldProgress ==
  /\ htState = "waiting"
  /\ htState' = "yielding_progress_timed_out"
  /\ UNCHANGED <<stdinClosed, qState, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
                 htResultArrived, htDroppedResult>>

\* Final `host_tool_result` arrives into `queue` while generator is suspended at `yield ToolProgress`.
HostToolResultArrivesDuringYield ==
  /\ htState = "yielding_progress_timed_out"
  /\ ~htResultArrived
  /\ htResultArrived' = TRUE
  /\ UNCHANGED <<stdinClosed, qState, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
                 htState, htDroppedResult>>

\* Generator resumes after `yield ToolProgress` (`host_tools.py:137-138`): `if timed_out: break`.
HostToolResumeAfterYield ==
  /\ htState = "yielding_progress_timed_out"
  /\ htState' = "done"
  /\ htDroppedResult' = (htDroppedResult \/ (htResultArrived /\ ~FixHostToolDrainAfterYield))
  /\ UNCHANGED <<stdinClosed, qState, wireAnsweredEmitted, wireRejectEmitted, rejectBeforeAnswer,
                 htResultArrived>>

Next ==
  \/ AnswerAccepted
  \/ DrainAnsweredToWire
  \/ SecondAnswerRejected
  \/ StdinEOF
  \/ ElicitorWakeOnEof
  \/ HostToolTimeoutYieldProgress
  \/ HostToolResultArrivesDuringYield
  \/ HostToolResumeAfterYield

Spec ==
  /\ Init
  /\ [][Next]_vars
  /\ WF_vars(DrainAnsweredToWire)
  /\ WF_vars(ElicitorWakeOnEof)

TypeOK ==
  /\ stdinClosed \in BOOLEAN
  /\ qState \in {"open", "answered_queued", "closed"}
  /\ wireAnsweredEmitted \in BOOLEAN
  /\ wireRejectEmitted \in BOOLEAN
  /\ rejectBeforeAnswer \in BOOLEAN
  /\ htState \in {"waiting", "yielding_progress_timed_out", "done"}
  /\ htResultArrived \in BOOLEAN
  /\ htDroppedResult \in BOOLEAN

WireOrderConsistent == ~rejectBeforeAnswer
NoDroppedHostToolResult == ~htDroppedResult
EofEventuallyWakesQuestion == [](stdinClosed => <>(qState = "closed"))
====
