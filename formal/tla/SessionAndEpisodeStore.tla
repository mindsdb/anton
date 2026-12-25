---- MODULE SessionAndEpisodeStore ----
\* Formal model of `anton/core/memory/episodes.py` (`EpisodicMemory`)
\* and `anton/memory/store.py` (`SessionStore`).
\*
\* Promise:
\*   1. EpisodeFlushUnderLock: `EpisodicMemory.log()` flushes its write buffer before
\*      releasing `flock(LOCK_EX)`, never allowing concurrent buffered writes to
\*      interleave/tear outside the lock.
\*   2. SessionIndexNoLostUpdate: Concurrent `SessionStore.start_session()` calls never
\*      lose a started session from `index.json` due to unlocked read-modify-write.
EXTENDS FiniteSets

CONSTANTS
  FixFlushBeforeUnlock,  \* FALSE = episodes.py:77-84 unlocks flock before f.close() flush; TRUE = f.flush() under lock
  FixSessionIndexLock    \* FALSE = store.py:17-54 unlocked read-modify-write across await; TRUE = locked RMW

Writers == {"w1", "w2"}

VARIABLES
  flockOwner,        \* "none" | "w1" | "w2"
  epPC,              \* [Writers -> "idle" | "locked" | "buffered_unlocked" | "done"]
  concurrentFlush,   \* BOOLEAN: latched TRUE if a writer flushes to disk without holding flock while another writes
  indexSet,          \* SUBSET Writers: sessions currently present in `index.json`
  startedSessions,   \* SUBSET Writers: sessions whose `start_session` has completed
  ssPC,              \* [Writers -> "idle" | "read_index" | "done"]
  ssLocalIndex,      \* [Writers -> SUBSET Writers]
  ssLockOwner        \* "none" | "w1" | "w2"

vars == <<flockOwner, epPC, concurrentFlush, indexSet, startedSessions, ssPC, ssLocalIndex, ssLockOwner>>

Init ==
  /\ flockOwner = "none"
  /\ epPC = [w \in Writers |-> "idle"]
  /\ concurrentFlush = FALSE
  /\ indexSet = {}
  /\ startedSessions = {}
  /\ ssPC = [w \in Writers |-> "idle"]
  /\ ssLocalIndex = [w \in Writers |-> {}]
  /\ ssLockOwner = "none"

\* `EpisodicMemory.log()` (`episodes.py:78-83`): acquires `flock(LOCK_EX)`.
EpisodeAcquireLock(w) ==
  /\ epPC[w] = "idle"
  /\ flockOwner = "none"
  /\ flockOwner' = w
  /\ epPC' = [epPC EXCEPT ![w] = "locked"]
  /\ UNCHANGED <<concurrentFlush, indexSet, startedSessions, ssPC, ssLocalIndex, ssLockOwner>>

\* `EpisodicMemory.log()` (`episodes.py:80-83`): writes line to Python TextIOWrapper buffer and unlocks.
EpisodeWriteAndUnlock(w) ==
  /\ epPC[w] = "locked"
  /\ flockOwner = w
  /\ flockOwner' = "none"
  /\ IF FixFlushBeforeUnlock THEN
       \* Flushed while holding lock -> done cleanly.
       epPC' = [epPC EXCEPT ![w] = "done"]
     ELSE
       \* Current code: `f.write(line)` buffered in user space, `LOCK_UN` called BEFORE `f.close()` flushes!
       epPC' = [epPC EXCEPT ![w] = "buffered_unlocked"]
  /\ UNCHANGED <<concurrentFlush, indexSet, startedSessions, ssPC, ssLocalIndex, ssLockOwner>>

\* `f.__exit__()` closes TextIOWrapper and triggers kernel `write(2)` AFTER `LOCK_UN`!
EpisodeCloseFlush(w) ==
  /\ epPC[w] = "buffered_unlocked"
  /\ epPC' = [epPC EXCEPT ![w] = "done"]
  /\ concurrentFlush' = (concurrentFlush \/ flockOwner # "none" \/ \E u \in Writers \ {w}: epPC[u] = "buffered_unlocked")
  /\ UNCHANGED <<flockOwner, indexSet, startedSessions, ssPC, ssLocalIndex, ssLockOwner>>

\* `SessionStore.start_session()` step 1 (`store.py:42`): reads `index.json` (unlocked in current code).
SessionStoreReadIndex(w) ==
  /\ ssPC[w] = "idle"
  /\ (FixSessionIndexLock => ssLockOwner = "none")
  /\ ssLockOwner' = IF FixSessionIndexLock THEN w ELSE "none"
  /\ ssLocalIndex' = [ssLocalIndex EXCEPT ![w] = indexSet]
  /\ ssPC' = [ssPC EXCEPT ![w] = "read_index"]
  /\ UNCHANGED <<flockOwner, epPC, concurrentFlush, indexSet, startedSessions>>

\* `SessionStore.start_session()` step 2 (`store.py:53`): writes `localIndex \cup {w}` back to `index.json`.
SessionStoreWriteIndex(w) ==
  /\ ssPC[w] = "read_index"
  /\ indexSet' = ssLocalIndex[w] \cup {w}
  /\ startedSessions' = startedSessions \cup {w}
  /\ ssPC' = [ssPC EXCEPT ![w] = "done"]
  /\ ssLockOwner' = IF ssLockOwner = w THEN "none" ELSE ssLockOwner
  /\ UNCHANGED <<flockOwner, epPC, concurrentFlush, ssLocalIndex>>

Next ==
  \E w \in Writers:
    \/ EpisodeAcquireLock(w)
    \/ EpisodeWriteAndUnlock(w)
    \/ EpisodeCloseFlush(w)
    \/ SessionStoreReadIndex(w)
    \/ SessionStoreWriteIndex(w)

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ flockOwner \in {"none"} \cup Writers
  /\ epPC \in [Writers -> {"idle", "locked", "buffered_unlocked", "done"}]
  /\ concurrentFlush \in BOOLEAN
  /\ indexSet \subseteq Writers
  /\ startedSessions \subseteq Writers
  /\ ssPC \in [Writers -> {"idle", "read_index", "done"}]
  /\ ssLocalIndex \in [Writers -> SUBSET Writers]
  /\ ssLockOwner \in {"none"} \cup Writers

EpisodeFlushUnderLock == ~concurrentFlush
SessionIndexNoLostUpdate == startedSessions \subseteq indexSet
====
