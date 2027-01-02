---- MODULE ScratchpadLifecycle ----
\* Formal model of `anton/core/backends/local.py` (`LocalScratchpadRuntime`)
\* and `anton/core/backends/manager.py` (`ScratchpadManager`).
\*
\* Promise:
\*   1. NoLeakedSubprocess: Neither `GeneratorExit` in `execute_streaming`, nor
\*      concurrent `ScratchpadManager.get_or_create` calls leak a live subprocess.
\*   2. CancelNeverKillsNewProc: When `cancel()` kills an old process and restarts
\*      a fresh `_proc`, a racing `execute_streaming` EOF on the old pipe never
\*      kills the newly restarted `_proc`.
\*   3. CrashLoopEventuallyResets (Liveness): When a corrupt snapshot causes
\*      every `resume()` child to die asynchronously during boot, `_auto_resume`
\*      eventually escalates to `reset()` instead of looping forever.
EXTENDS Naturals

CONSTANTS
  MaxResumes,                 \* `_MAX_CONSECUTIVE_AUTO_RESUMES` (2)
  MaxProcGen,                 \* bound on process generations (e.g. 4)
  FixResetCounterAfterBoot,   \* FALSE = local.py:1630 zeroes counter right after exec; TRUE = zero on boot-ready
  FixGeneratorExitCleanup,    \* FALSE = local.py:1786-1855 misses GeneratorExit; TRUE = finally kills & clears
  FixCancelProcIdentity,      \* FALSE = local.py:1913 checks self._proc without identity; TRUE = check proc gen
  FixGetOrCreateLock          \* FALSE = manager.py:356-410 unlocked TOCTOU; TRUE = serialize per pad name

VARIABLES
  corruptSnapshot,    \* BOOLEAN: on-disk snapshot crashes boot until reset()
  procAlive,          \* BOOLEAN: whether current `self._proc` is running
  bootPending,        \* BOOLEAN: child has exec'd but not finished loading snapshot
  procGen,            \* 0..MaxProcGen: identity of current `self._proc`
  consecutiveDeaths,  \* 0..MaxResumes (`self._consecutive_deaths`)
  resetRecovered,     \* BOOLEAN: `_auto_resume` escalated to `reset()`
  execActive,         \* BOOLEAN: `execute_streaming()` is awaiting `_read_result`
  execProcGen,        \* 0..MaxProcGen: which `_proc` generation `execute_streaming` started on
  execSawOldEOF,      \* BOOLEAN: `_read_result` read EOF from killed old pipe
  managerCallersInInit, \* 0..2: concurrent `get_or_create("main")` awaiting `pad.start()`
  leakedProcs,        \* 0..2: live subprocesses no longer referenced by `self._proc` / `_pads`
  killedNewProc       \* BOOLEAN: latched TRUE if `execute_streaming` killed a newer `self._proc`

vars == <<corruptSnapshot, procAlive, bootPending, procGen, consecutiveDeaths,
          resetRecovered, execActive, execProcGen, execSawOldEOF,
          managerCallersInInit, leakedProcs, killedNewProc>>

Init ==
  /\ corruptSnapshot = TRUE
  /\ procAlive = FALSE
  /\ bootPending = FALSE
  /\ procGen = 0
  /\ consecutiveDeaths = 0
  /\ resetRecovered = FALSE
  /\ execActive = FALSE
  /\ execProcGen = 0
  /\ execSawOldEOF = FALSE
  /\ managerCallersInInit = 0
  /\ leakedProcs = 0
  /\ killedNewProc = FALSE

\* `LocalScratchpadRuntime._auto_resume()` (`local.py:1570-1631`):
\* tries `resume()` until `consecutiveDeaths >= MaxResumes`, then escalates to `reset()`.
AutoResumeAttempt ==
  /\ corruptSnapshot
  /\ ~procAlive
  /\ IF consecutiveDeaths >= MaxResumes THEN
       /\ corruptSnapshot' = FALSE
       /\ procAlive' = TRUE
       /\ bootPending' = FALSE
       /\ procGen' = IF procGen < MaxProcGen THEN procGen + 1 ELSE procGen
       /\ consecutiveDeaths' = 0
       /\ resetRecovered' = TRUE
     ELSE
       /\ procAlive' = TRUE
       /\ bootPending' = TRUE
       /\ consecutiveDeaths' = IF FixResetCounterAfterBoot THEN consecutiveDeaths + 1 ELSE 0
       /\ UNCHANGED <<corruptSnapshot, procGen, resetRecovered>>
  /\ UNCHANGED <<execActive, execProcGen, execSawOldEOF, managerCallersInInit, leakedProcs, killedNewProc>>

\* Child process dies asynchronously while loading the corrupt snapshot after `exec`.
SnapshotBootCrash ==
  /\ corruptSnapshot
  /\ procAlive
  /\ bootPending
  /\ procAlive' = FALSE
  /\ bootPending' = FALSE
  /\ UNCHANGED <<corruptSnapshot, procGen, consecutiveDeaths, resetRecovered,
                 execActive, execProcGen, execSawOldEOF, managerCallersInInit, leakedProcs, killedNewProc>>

\* `execute_streaming()` (`local.py:1685-1790`): starts executing a cell on current `self._proc`.
StartExec ==
  /\ ~corruptSnapshot
  /\ procAlive
  /\ ~execActive
  /\ execActive' = TRUE
  /\ execProcGen' = procGen
  /\ execSawOldEOF' = FALSE
  /\ UNCHANGED <<corruptSnapshot, procAlive, bootPending, procGen, consecutiveDeaths,
                 resetRecovered, managerCallersInInit, leakedProcs, killedNewProc>>

\* `cancel()` (`local.py:1644-1670`): kills old `_proc` and immediately restarts a fresh `_proc`.
CancelAndRestart ==
  /\ ~corruptSnapshot
  /\ execActive
  /\ procAlive
  /\ procGen < MaxProcGen
  /\ procGen' = procGen + 1
  /\ execSawOldEOF' = TRUE
  /\ UNCHANGED <<corruptSnapshot, procAlive, bootPending, consecutiveDeaths, resetRecovered,
                 execActive, execProcGen, managerCallersInInit, leakedProcs, killedNewProc>>

\* `execute_streaming()` (`local.py:1912-1923`): `_read_result` returns EOF (`ended_process=True`),
\* checks `self._proc is not None and self._proc.returncode is None`, and calls `_stop_process()`.
ExecHandlesOldEOF ==
  /\ execActive
  /\ execSawOldEOF
  /\ execActive' = FALSE
  /\ execSawOldEOF' = FALSE
  /\ IF procAlive /\ (execProcGen # procGen) THEN
       IF FixCancelProcIdentity THEN
         UNCHANGED <<procAlive, killedNewProc>>
       ELSE
         /\ procAlive' = FALSE
         /\ killedNewProc' = TRUE
     ELSE
       UNCHANGED <<procAlive, killedNewProc>>
  /\ UNCHANGED <<corruptSnapshot, bootPending, procGen, consecutiveDeaths, resetRecovered,
                 execProcGen, managerCallersInInit, leakedProcs>>

\* Consumer closes async generator (`await run.aclose()` at `session.py:7902-7923`) -> `GeneratorExit`.
ExecGeneratorExit ==
  /\ execActive
  /\ ~execSawOldEOF
  /\ execActive' = FALSE
  /\ IF FixGeneratorExitCleanup THEN
       /\ procAlive' = FALSE
       /\ UNCHANGED leakedProcs
     ELSE
       \* `local.py:1786-1855` catches only (TimeoutError, CancelledError) & Exception: live child leaks!
       /\ leakedProcs' = IF leakedProcs < 2 THEN leakedProcs + 1 ELSE leakedProcs
       /\ UNCHANGED procAlive
  /\ UNCHANGED <<corruptSnapshot, bootPending, procGen, consecutiveDeaths, resetRecovered,
                 execProcGen, execSawOldEOF, managerCallersInInit, killedNewProc>>

\* `ScratchpadManager.get_or_create("main")` (`manager.py:352-413`): two concurrent callers
\* race past `if name not in self._pads:` before either completes `await pad.start()`.
ManagerConcurrentStart ==
  /\ ~corruptSnapshot
  /\ managerCallersInInit < 2
  /\ (FixGetOrCreateLock => managerCallersInInit = 0)
  /\ managerCallersInInit' = managerCallersInInit + 1
  /\ UNCHANGED <<corruptSnapshot, procAlive, bootPending, procGen, consecutiveDeaths,
                 resetRecovered, execActive, execProcGen, execSawOldEOF, leakedProcs, killedNewProc>>

ManagerStartFinish ==
  /\ managerCallersInInit > 0
  /\ managerCallersInInit' = managerCallersInInit - 1
  /\ IF managerCallersInInit = 2 /\ ~FixGetOrCreateLock THEN
       \* Second completion overwrites `self._pads[name]`, leaking the first started runtime.
       leakedProcs' = IF leakedProcs < 2 THEN leakedProcs + 1 ELSE leakedProcs
     ELSE
       UNCHANGED leakedProcs
  /\ UNCHANGED <<corruptSnapshot, procAlive, bootPending, procGen, consecutiveDeaths,
                 resetRecovered, execActive, execProcGen, execSawOldEOF, killedNewProc>>

Next ==
  \/ AutoResumeAttempt
  \/ SnapshotBootCrash
  \/ StartExec
  \/ CancelAndRestart
  \/ ExecHandlesOldEOF
  \/ ExecGeneratorExit
  \/ ManagerConcurrentStart
  \/ ManagerStartFinish

Spec ==
  /\ Init
  /\ [][Next]_vars
  /\ WF_vars(AutoResumeAttempt)
  /\ WF_vars(SnapshotBootCrash)

TypeOK ==
  /\ corruptSnapshot \in BOOLEAN
  /\ procAlive \in BOOLEAN
  /\ bootPending \in BOOLEAN
  /\ procGen \in 0..MaxProcGen
  /\ consecutiveDeaths \in 0..MaxResumes
  /\ resetRecovered \in BOOLEAN
  /\ execActive \in BOOLEAN
  /\ execProcGen \in 0..MaxProcGen
  /\ execSawOldEOF \in BOOLEAN
  /\ managerCallersInInit \in 0..2
  /\ leakedProcs \in 0..2
  /\ killedNewProc \in BOOLEAN

NoLeakedSubprocess == leakedProcs = 0
CancelNeverKillsNewProc == ~killedNewProc
CrashLoopEventuallyResets == <>resetRecovered
====
