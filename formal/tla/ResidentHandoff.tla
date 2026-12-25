---- MODULE ResidentHandoff ----
\* Formal model of `anton/cloud_turn/resident.py` (`_Resident`)
\* and `anton/cloud_turn/launcher.py` (`connect_to_resident`, `hand_off`, `run_turn_directly`).
\*
\* Promise:
\*   1. TurnAtMostOnce: A turn runs at most once (never both forked by the resident
\*      and exec'd directly by the launcher).
\*   2. NoPendingCrashOnSigterm: If `SIGTERM` arrives while a launcher was already
\*      told `READY` (in `_pending`), the resident drains/rejects cleanly without
\*      exiting immediately and crashing `launcher.hand_off` (`BrokenPipeError`).
\*   3. NoOrphanedFork: If a launcher is killed while waiting on its forked turn,
\*      the resident detects the socket HUP and terminates the forked turn instead
\*      of leaving it orphaned.
EXTENDS Naturals

CONSTANTS
  FixSigtermDrainsPending, \* FALSE = resident.py:182 exits when `not self._turns` dropping `_pending`
  FixPropagateLauncherKill \* FALSE = resident.py:259 never watches `_turns` sockets for HUP; TRUE = terminate fork

VARIABLES
  residentState,     \* "serving" | "stopping" | "exited"
  launcherPC,        \* "init" | "got_ready" | "handed_off" | "direct_exec" | "crashed_handoff" | "killed" | "done"
  inPending,         \* BOOLEAN: launcher conn is in `resident._pending`
  forkAlive,         \* BOOLEAN: forked turn child process is alive
  execCount,         \* 0..2: total times this turn started executing (forked + direct)
  orphanedFork       \* BOOLEAN: latched TRUE if launcher died while forked turn keeps running unmonitored

vars == <<residentState, launcherPC, inPending, forkAlive, execCount, orphanedFork>>

Init ==
  /\ residentState = "serving"
  /\ launcherPC = "init"
  /\ inPending = FALSE
  /\ forkAlive = FALSE
  /\ execCount = 0
  /\ orphanedFork = FALSE

\* `_Resident._accept()` (`resident.py:199-216`) + `launcher.connect_to_resident()` (`launcher.py:53-93`):
\* accepts launcher while serving, sends READY, inserts conn into `_pending`.
AcceptReady ==
  /\ residentState = "serving"
  /\ launcherPC = "init"
  /\ launcherPC' = "got_ready"
  /\ inPending' = TRUE
  /\ UNCHANGED <<residentState, forkAlive, execCount, orphanedFork>>

\* `_Resident._accept()` while stopping (or unreachable): sends NOT_READY -> launcher runs directly.
AcceptNotReadyFallback ==
  /\ residentState \in {"stopping", "exited"}
  /\ launcherPC = "init"
  /\ launcherPC' = "direct_exec"
  /\ execCount' = execCount + 1
  /\ UNCHANGED <<residentState, inPending, forkAlive, orphanedFork>>

\* `SIGTERM` arrives at PID 1 (`_Resident._on_sigterm`, `resident.py:173-177`).
ReceiveSigterm ==
  /\ residentState = "serving"
  /\ residentState' = "stopping"
  /\ UNCHANGED <<launcherPC, inPending, forkAlive, execCount, orphanedFork>>

\* `_Resident._should_exit()` (`resident.py:179-182`): exits once stopping and no active turns.
\* Bug: ignores `inPending` (`_pending`), dropping launchers that were just told `READY`!
ResidentExitOnStop ==
  /\ residentState = "stopping"
  /\ ~forkAlive
  /\ (FixSigtermDrainsPending => ~inPending)
  /\ residentState' = "exited"
  /\ inPending' = FALSE
  /\ UNCHANGED <<launcherPC, forkAlive, execCount, orphanedFork>>

\* `launcher.hand_off()` (`launcher.py:96-113`) sends `HANDOFF` + FDs:
\* - If resident already exited -> unhandled `BrokenPipeError` (`crashed_handoff`)!
\* - If resident is still serving -> `_Resident._receive()` + `_fork()` forks the turn.
\* - If resident is stopping (still alive) -> `_receive()` closes conn cleanly (no fork).
LauncherSendHandoff ==
  /\ launcherPC = "got_ready"
  /\ IF residentState = "exited" THEN
       /\ launcherPC' = "crashed_handoff"
       /\ inPending' = FALSE
       /\ UNCHANGED <<forkAlive, execCount>>
     ELSE IF residentState = "stopping" THEN
       \* Resident rejects handoff after SIGTERM (`resident.py:235-239`); fixed launcher handles cleanly.
       /\ inPending' = FALSE
       /\ launcherPC' = IF FixSigtermDrainsPending THEN "done" ELSE "crashed_handoff"
       /\ UNCHANGED <<forkAlive, execCount>>
     ELSE
       /\ inPending' = FALSE
       /\ launcherPC' = "handed_off"
       /\ forkAlive' = TRUE
       /\ execCount' = execCount + 1
  /\ UNCHANGED <<residentState, orphanedFork>>

\* Forked turn exits normally -> `_Resident._reap()` sends exit code to launcher (`resident.py:288-307`).
ForkExitsNormally ==
  /\ forkAlive
  /\ launcherPC = "handed_off"
  /\ forkAlive' = FALSE
  /\ launcherPC' = "done"
  /\ UNCHANGED <<residentState, inPending, execCount, orphanedFork>>

\* Controller kills the exec'd launcher process while the forked turn is still running.
LauncherKilledDuringTurn ==
  /\ launcherPC = "handed_off"
  /\ forkAlive
  /\ launcherPC' = "killed"
  /\ IF FixPropagateLauncherKill THEN
       /\ forkAlive' = FALSE
       /\ UNCHANGED orphanedFork
     ELSE
       \* Resident never monitors `_turns` sockets for EOF/HUP -> forked turn runs orphaned!
       /\ orphanedFork' = TRUE
       /\ UNCHANGED forkAlive
  /\ UNCHANGED <<residentState, inPending, execCount>>

Next ==
  \/ AcceptReady
  \/ AcceptNotReadyFallback
  \/ ReceiveSigterm
  \/ ResidentExitOnStop
  \/ LauncherSendHandoff
  \/ ForkExitsNormally
  \/ LauncherKilledDuringTurn

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ residentState \in {"serving", "stopping", "exited"}
  /\ launcherPC \in {"init", "got_ready", "handed_off", "direct_exec", "crashed_handoff", "killed", "done"}
  /\ inPending \in BOOLEAN
  /\ forkAlive \in BOOLEAN
  /\ execCount \in 0..2
  /\ orphanedFork \in BOOLEAN

TurnAtMostOnce == execCount <= 1
NoPendingCrashOnSigterm == launcherPC # "crashed_handoff"
NoOrphanedFork == ~orphanedFork
====
