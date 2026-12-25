---- MODULE MemoryMigrationAndCompaction ----
\* Formal model of legacy memory migration (`anton/memory/reconsolidator.py`)
\* and identity migration / CAS compaction (`anton/core/memory/cortex.py`, `hippocampus.py`).
\*
\* Promise:
\*   1. MigrationCrashSafe: If `reconsolidate()` crashes after writing line 1 (creating
\*      `lessons.md`), a restarted session still detects incomplete migration instead of
\*      permanently abandoning all remaining legacy entries.
\*   2. GlobalIdentityWins: `Cortex._move_project_identity()` never overwrites a newer
\*      global identity key written concurrently between reading global and writing.
EXTENDS Naturals

CONSTANTS
  TotalLegacyEntries,     \* e.g. 2 legacy entries to migrate
  FixMigrationSentinel,   \* FALSE = reconsolidator.py:42-45 checks `lessons.md` existence; TRUE = atomic marker
  FixIdentityMigrationCAS \* FALSE = cortex.py:521-540 unlocked read-then-rewrite; TRUE = atomic merge under lock

VARIABLES
  migratedCount,        \* 0..TotalLegacyEntries: entries written to `lessons.md`
  lessonsFileExists,    \* BOOLEAN: `memory/lessons.md` exists on disk
  migrationDoneMarker,  \* BOOLEAN: atomic completion sentinel written after ALL legacy files finish
  migPC,                \* "idle" | "running" | "crashed" | "abandoned" | "complete"
  globalIdVal,          \* "none" | "stale_project" | "fresh_global"
  movePC,               \* "idle" | "read_global_none" | "done"
  overwroteFreshGlobal  \* BOOLEAN: latched TRUE if `_move_project_identity` clobbered `fresh_global`

vars == <<migratedCount, lessonsFileExists, migrationDoneMarker, migPC,
          globalIdVal, movePC, overwroteFreshGlobal>>

Init ==
  /\ migratedCount = 0
  /\ lessonsFileExists = FALSE
  /\ migrationDoneMarker = FALSE
  /\ migPC = "idle"
  /\ globalIdVal = "none"
  /\ movePC = "idle"
  /\ overwroteFreshGlobal = FALSE

\* `needs_reconsolidation()` (`reconsolidator.py:25-47`): decides whether to start migration.
CheckNeedsMigration ==
  /\ migPC \in {"idle", "crashed"}
  /\ LET needs == IF FixMigrationSentinel
                  THEN ~migrationDoneMarker
                  ELSE ~lessonsFileExists
     IN IF needs THEN
          migPC' = "running"
        ELSE IF migratedCount < TotalLegacyEntries THEN
          \* Process restarted, saw `lessons.md`, and permanently skipped remaining legacy entries!
          migPC' = "abandoned"
        ELSE
          migPC' = "complete"
  /\ UNCHANGED <<migratedCount, lessonsFileExists, migrationDoneMarker,
                 globalIdVal, movePC, overwroteFreshGlobal>>

\* `reconsolidate()` (`reconsolidator.py:99, 145`): migrates one entry via `hc.encode_lesson()`.
MigrateOneEntry ==
  /\ migPC = "running"
  /\ migratedCount < TotalLegacyEntries
  /\ migratedCount' = migratedCount + 1
  /\ lessonsFileExists' = TRUE
  /\ IF migratedCount + 1 = TotalLegacyEntries THEN
       /\ migrationDoneMarker' = TRUE
       /\ migPC' = "complete"
     ELSE
       UNCHANGED <<migrationDoneMarker, migPC>>
  /\ UNCHANGED <<globalIdVal, movePC, overwroteFreshGlobal>>

\* Process crash / SIGINT mid-`reconsolidate()` (after writing at least 1 entry).
CrashMidMigration ==
  /\ migPC = "running"
  /\ migratedCount > 0
  /\ migratedCount < TotalLegacyEntries
  /\ migPC' = "crashed"
  /\ UNCHANGED <<migratedCount, lessonsFileExists, migrationDoneMarker,
                 globalIdVal, movePC, overwroteFreshGlobal>>

\* `Cortex._move_project_identity()` step 1 (`cortex.py:521-526`): unlocked read sees key missing in global.
MoveIdentityReadGlobal ==
  /\ movePC = "idle"
  /\ globalIdVal = "none"
  /\ movePC' = "read_global_none"
  /\ UNCHANGED <<migratedCount, lessonsFileExists, migrationDoneMarker, migPC,
                 globalIdVal, overwroteFreshGlobal>>

\* Concurrent session writes a fresher global identity key (`Name: Alice`).
ConcurrentWriteFreshGlobal ==
  /\ globalIdVal = "none"
  /\ globalIdVal' = "fresh_global"
  /\ UNCHANGED <<migratedCount, lessonsFileExists, migrationDoneMarker, migPC,
                 movePC, overwroteFreshGlobal>>

\* `Cortex._move_project_identity()` step 2 (`cortex.py:539`): calls `global_hc.rewrite_identity(to_migrate)`.
MoveIdentityWriteGlobal ==
  /\ movePC = "read_global_none"
  /\ movePC' = "done"
  /\ IF globalIdVal = "fresh_global" THEN
       IF FixIdentityMigrationCAS THEN
         \* Re-checks under lock: global wins on key conflicts!
         UNCHANGED <<globalIdVal, overwroteFreshGlobal>>
       ELSE
         \* Unfixed: `rewrite_identity` overwrites fresher global key with stale project value!
         /\ globalIdVal' = "stale_project"
         /\ overwroteFreshGlobal' = TRUE
     ELSE
       /\ globalIdVal' = "stale_project"
       /\ UNCHANGED overwroteFreshGlobal
  /\ UNCHANGED <<migratedCount, lessonsFileExists, migrationDoneMarker, migPC>>

Next ==
  \/ CheckNeedsMigration
  \/ MigrateOneEntry
  \/ CrashMidMigration
  \/ MoveIdentityReadGlobal
  \/ ConcurrentWriteFreshGlobal
  \/ MoveIdentityWriteGlobal

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ migratedCount \in 0..TotalLegacyEntries
  /\ lessonsFileExists \in BOOLEAN
  /\ migrationDoneMarker \in BOOLEAN
  /\ migPC \in {"idle", "running", "crashed", "abandoned", "complete"}
  /\ globalIdVal \in {"none", "stale_project", "fresh_global"}
  /\ movePC \in {"idle", "read_global_none", "done"}
  /\ overwroteFreshGlobal \in BOOLEAN

MigrationCrashSafe == migPC # "abandoned"
GlobalIdentityWins == ~overwroteFreshGlobal
====
