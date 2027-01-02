---- MODULE LocalBackendAndVault ----
\* Formal model of local subprocess backend launching (`anton/core/artifacts/backend_launcher.py`)
\* and credential vault persistence / caching (`anton/core/datasources/data_vault.py`).
\*
\* Promise:
\*   1. NoOrphanLocalBackend: Cancelling `launch_artifact_backend` during its readiness
\*      probe or running two concurrent relaunches never leaves an untracked live subprocess.
\*   2. VaultNoTempCollision: Concurrent `LocalDataVault.save` calls never collide on a
\*      shared deterministic `.tmp` file.
\*   3. TurnKeyNoPermNegCache: A transient fetch failure in `TurnKeyDataVault._fetch`
\*      does not permanently cache `None` and block recovery once the auth server recovers.
EXTENDS Naturals

CONSTANTS
  FixBackendCancelAndLock, \* FALSE = backend_launcher.py:315-443 no lock/CancelledError reaper; TRUE = lock+reap
  FixVaultUniqueTemp,      \* FALSE = data_vault.py:272 fixed `path.with_suffix(".tmp")`; TRUE = unique temp file
  FixTurnKeyNegCache       \* FALSE = data_vault.py:537 caches `None` permanently; TRUE = skip caching None

VARIABLES
  launchersActive,     \* 0..2: concurrent `launch_artifact_backend(slug)` calls
  procSpawned,         \* 0..2: live subprocesses spawned for `slug`
  trackedCount,        \* 0..1: live subprocesses registered in `tracked_backends[slug]`
  orphanBackend,       \* BOOLEAN: latched TRUE if an untracked backend subprocess leaked
  vaultWritersInTmp,   \* 0..2: concurrent `LocalDataVault.save()` writing temp file
  vaultTmpCollision,   \* BOOLEAN: latched TRUE if two writers wrote the same `.tmp` file concurrently
  authServerUp,        \* BOOLEAN: auth server currently healthy
  turnKeyCache,        \* "empty" | "none_cached" | "token"
  blockedAfterRecovery \* BOOLEAN: latched TRUE if `_fetch` returned None after auth server recovered

vars == <<launchersActive, procSpawned, trackedCount, orphanBackend,
          vaultWritersInTmp, vaultTmpCollision, authServerUp, turnKeyCache, blockedAfterRecovery>>

Init ==
  /\ launchersActive = 0
  /\ procSpawned = 0
  /\ trackedCount = 0
  /\ orphanBackend = FALSE
  /\ vaultWritersInTmp = 0
  /\ vaultTmpCollision = FALSE
  /\ authServerUp = FALSE
  /\ turnKeyCache = "empty"
  /\ blockedAfterRecovery = FALSE

\* `launch_artifact_backend()` (`backend_launcher.py:356-416`): spawns subprocess and enters readiness probe.
BackendSpawn ==
  /\ launchersActive < 2
  /\ (FixBackendCancelAndLock => launchersActive = 0)
  /\ procSpawned < 2
  /\ launchersActive' = launchersActive + 1
  /\ procSpawned' = procSpawned + 1
  /\ UNCHANGED <<trackedCount, orphanBackend, vaultWritersInTmp, vaultTmpCollision,
                 authServerUp, turnKeyCache, blockedAfterRecovery>>

\* `CancelledError` arrives during readiness probe (`backend_launcher.py:376-437`) before L438 tracking.
BackendCancelDuringProbe ==
  /\ launchersActive > 0
  /\ procSpawned > trackedCount
  /\ launchersActive' = launchersActive - 1
  /\ IF FixBackendCancelAndLock THEN
       /\ procSpawned' = procSpawned - 1
       /\ UNCHANGED orphanBackend
     ELSE
       \* Unfixed: no try/except BaseException -> subprocess leaks untracked!
       /\ orphanBackend' = TRUE
       /\ UNCHANGED procSpawned
  /\ UNCHANGED <<trackedCount, vaultWritersInTmp, vaultTmpCollision,
                 authServerUp, turnKeyCache, blockedAfterRecovery>>

\* `launch_artifact_backend()` finishes readiness probe and assigns `tracked_backends[slug]` (`L438`).
BackendTrackFinish ==
  /\ launchersActive > 0
  /\ launchersActive' = launchersActive - 1
  /\ IF trackedCount = 1 /\ ~FixBackendCancelAndLock THEN
       \* Overwrites previous `tracked_backends[slug]` entry without killing it -> orphan!
       /\ orphanBackend' = TRUE
       /\ UNCHANGED trackedCount
     ELSE
       /\ trackedCount' = 1
       /\ UNCHANGED orphanBackend
  /\ UNCHANGED <<procSpawned, vaultWritersInTmp, vaultTmpCollision,
                 authServerUp, turnKeyCache, blockedAfterRecovery>>

\* `LocalDataVault.save()` (`data_vault.py:272-275`): writes to `.tmp` before `replace()`.
VaultEnterTempWrite ==
  /\ vaultWritersInTmp < 2
  /\ vaultWritersInTmp' = vaultWritersInTmp + 1
  /\ vaultTmpCollision' = (vaultTmpCollision \/ (vaultWritersInTmp = 1 /\ ~FixVaultUniqueTemp))
  /\ UNCHANGED <<launchersActive, procSpawned, trackedCount, orphanBackend,
                 authServerUp, turnKeyCache, blockedAfterRecovery>>

VaultExitTempWrite ==
  /\ vaultWritersInTmp > 0
  /\ vaultWritersInTmp' = vaultWritersInTmp - 1
  /\ UNCHANGED <<launchersActive, procSpawned, trackedCount, orphanBackend,
                 vaultTmpCollision, authServerUp, turnKeyCache, blockedAfterRecovery>>

\* `TurnKeyDataVault._fetch()` (`data_vault.py:532-538`): hits transient 5xx when auth server is down.
TurnKeyFetchTransientFail ==
  /\ ~authServerUp
  /\ turnKeyCache = "empty"
  /\ turnKeyCache' = IF FixTurnKeyNegCache THEN "empty" ELSE "none_cached"
  /\ UNCHANGED <<launchersActive, procSpawned, trackedCount, orphanBackend,
                 vaultWritersInTmp, vaultTmpCollision, authServerUp, blockedAfterRecovery>>

\* Auth server recovers after transient outage.
AuthServerRecovers ==
  /\ ~authServerUp
  /\ authServerUp' = TRUE
  /\ UNCHANGED <<launchersActive, procSpawned, trackedCount, orphanBackend,
                 vaultWritersInTmp, vaultTmpCollision, turnKeyCache, blockedAfterRecovery>>

\* Subsequent `TurnKeyDataVault._fetch()` after recovery.
TurnKeyFetchAfterRecovery ==
  /\ authServerUp
  /\ turnKeyCache # "token"
  /\ IF turnKeyCache = "none_cached" THEN
       /\ blockedAfterRecovery' = TRUE
       /\ UNCHANGED turnKeyCache
     ELSE
       /\ turnKeyCache' = "token"
       /\ UNCHANGED blockedAfterRecovery
  /\ UNCHANGED <<launchersActive, procSpawned, trackedCount, orphanBackend,
                 vaultWritersInTmp, vaultTmpCollision, authServerUp>>

Next ==
  \/ BackendSpawn
  \/ BackendCancelDuringProbe
  \/ BackendTrackFinish
  \/ VaultEnterTempWrite
  \/ VaultExitTempWrite
  \/ TurnKeyFetchTransientFail
  \/ AuthServerRecovers
  \/ TurnKeyFetchAfterRecovery

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ launchersActive \in 0..2
  /\ procSpawned \in 0..2
  /\ trackedCount \in 0..1
  /\ orphanBackend \in BOOLEAN
  /\ vaultWritersInTmp \in 0..2
  /\ vaultTmpCollision \in BOOLEAN
  /\ authServerUp \in BOOLEAN
  /\ turnKeyCache \in {"empty", "none_cached", "token"}
  /\ blockedAfterRecovery \in BOOLEAN

NoOrphanLocalBackend == ~orphanBackend
VaultNoTempCollision == ~vaultTmpCollision
TurnKeyNoPermNegCache == ~blockedAfterRecovery
====
