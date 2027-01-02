---- MODULE StateStore ----
\* Formal model of `anton_state/sqlite_driver.py` (`SQLiteDriver`).
\*
\* Promise:
\*   1. NoABALostUpdate: An optimistic-lock write (`put(..., if_version=v)` or
\*      `update(..., if_version=v)`) never succeeds if another committed write
\*      modified the item since the caller read version `v` — even within the
\*      same millisecond or when monotonic `if_version + 1` catches up to clock.
\*   2. UpdateIfVersionRequiresExisting: `update(..., if_version=0)` never
\*      creates a row when the item is absent or expired (matching `put` and `delete`).
\*   3. ConsistentZombieConditionals: An expired ("zombie") row invisible to
\*      `get()` and `update()` is not accepted by `put(..., if_version=v)`.
EXTENDS Naturals

CONSTANTS
  MaxClock,                  \* upper bound on discrete wall-clock ms (e.g. 3)
  MaxVer,                    \* upper bound on stored `_v` (e.g. 6)
  MaxOps,                    \* bound on total client operations (e.g. 5)
  FixMonotonicPutVer,        \* FALSE = sqlite_driver.py:100 (`int(time.time()*1000)`); TRUE = max(prev+1, clock)
  FixUpdateIfVersionExists,  \* FALSE = sqlite_driver.py:245 (`item.get("_v", 0) != if_version`); TRUE = require existing
  FixZombiePutTTL            \* FALSE = sqlite_driver.py:83-93 (ignores expires_at); TRUE = expired counts as absent

VARIABLES
  clock,             \* current wall-clock ms (1..MaxClock); multiple ops may occur at same ms
  rowExists,         \* whether a physical SQLite row exists for (pk, sk)
  rowVal,            \* logical writer tag: "none", "A", "B"
  rowVer,            \* stored `_v` integer (0 when absent)
  rowExp,            \* 0 = no TTL; >0 = expires when clock > rowExp
  maxAssignedVer,    \* highest `_v` ever assigned to this key (for fixed monotonic version)
  writeGen,          \* ground-truth mutation counter (ghost variable to detect ABA)
  clientHasRead,     \* whether Client A holds a read snapshot
  clientReadVer,     \* `_v` Client A read via `get()`
  clientReadGen,     \* `writeGen` at the moment Client A read
  ops,               \* total operations taken (bounds state space)
  abaLostUpdate,     \* latched TRUE if Client A's conditional write overwrote a concurrent write
  createdFromV0,     \* latched TRUE if `update(..., if_version=0)` created an absent/expired item
  zombiePutAccepted  \* latched TRUE if `put(..., if_version=v)` succeeded on an expired zombie

vars == <<clock, rowExists, rowVal, rowVer, rowExp, maxAssignedVer, writeGen,
          clientHasRead, clientReadVer, clientReadGen, ops,
          abaLostUpdate, createdFromV0, zombiePutAccepted>>

Max(a, b) == IF a >= b THEN a ELSE b
IsExpired == rowExists /\ rowExp > 0 /\ clock > rowExp
IsLive == rowExists /\ ~IsExpired

Init ==
  /\ clock = 1
  /\ rowExists = FALSE
  /\ rowVal = "none"
  /\ rowVer = 0
  /\ rowExp = 0
  /\ maxAssignedVer = 0
  /\ writeGen = 0
  /\ clientHasRead = FALSE
  /\ clientReadVer = 0
  /\ clientReadGen = 0
  /\ ops = 0
  /\ abaLostUpdate = FALSE
  /\ createdFromV0 = FALSE
  /\ zombiePutAccepted = FALSE

\* Wall-clock advances by 1ms (not required between ops: same-ms ops occur without Tick).
Tick ==
  /\ clock < MaxClock
  /\ clock' = clock + 1
  /\ UNCHANGED <<rowExists, rowVal, rowVer, rowExp, maxAssignedVer, writeGen,
                 clientHasRead, clientReadVer, clientReadGen, ops,
                 abaLostUpdate, createdFromV0, zombiePutAccepted>>

\* `SQLiteDriver.sweep_expired()` (sqlite_driver.py:255-262): lazy physical delete of expired row.
SweepExpired ==
  /\ IsExpired
  /\ rowExists' = FALSE
  /\ rowVal' = "none"
  /\ rowVer' = 0
  /\ rowExp' = 0
  /\ UNCHANGED <<clock, maxAssignedVer, writeGen, clientHasRead, clientReadVer, clientReadGen,
                 ops, abaLostUpdate, createdFromV0, zombiePutAccepted>>

\* `SQLiteDriver.get()` (sqlite_driver.py:62-74): Client A reads live item (filters expired rows).
ClientAGet ==
  /\ ops < MaxOps
  /\ IsLive
  /\ clientHasRead' = TRUE
  /\ clientReadVer' = rowVer
  /\ clientReadGen' = writeGen
  /\ ops' = ops + 1
  /\ UNCHANGED <<clock, rowExists, rowVal, rowVer, rowExp, maxAssignedVer, writeGen,
                 abaLostUpdate, createdFromV0, zombiePutAccepted>>

\* `SQLiteDriver.put(item, if_not_exists=FALSE, if_version=None)` (sqlite_driver.py:76-116)
\* by Client B (unconditional overwrite, with optional TTL = clock so it expires on next Tick).
ClientBPutUnconditional(withTTL) ==
  /\ ops < MaxOps
  /\ LET nextV == IF FixMonotonicPutVer
                  THEN Max(maxAssignedVer + 1, clock)
                  ELSE clock
     IN /\ nextV <= MaxVer
        /\ rowExists' = TRUE
        /\ rowVal' = "B"
        /\ rowVer' = nextV
        /\ rowExp' = IF withTTL THEN clock ELSE 0
        /\ maxAssignedVer' = Max(maxAssignedVer, nextV)
        /\ writeGen' = writeGen + 1
        /\ ops' = ops + 1
        /\ UNCHANGED <<clock, clientHasRead, clientReadVer, clientReadGen,
                       abaLostUpdate, createdFromV0, zombiePutAccepted>>

\* `SQLiteDriver.put(item, if_not_exists=FALSE, if_version=clientReadVer)` (sqlite_driver.py:76-116)
\* by Client A using the `_v` it read earlier.
ClientAPutIfVersion ==
  /\ ops < MaxOps
  /\ clientHasRead
  /\ LET visible == IF FixZombiePutTTL THEN IsLive ELSE rowExists
         verOk   == visible /\ rowVer = clientReadVer
         nextV   == clientReadVer + 1
     IN /\ verOk
        /\ nextV <= MaxVer
        /\ rowExists' = TRUE
        /\ rowVal' = "A"
        /\ rowVer' = nextV
        /\ rowExp' = 0
        /\ maxAssignedVer' = Max(maxAssignedVer, nextV)
        /\ writeGen' = writeGen + 1
        /\ clientHasRead' = FALSE
        /\ ops' = ops + 1
        /\ abaLostUpdate' = (abaLostUpdate \/ (writeGen # clientReadGen))
        /\ zombiePutAccepted' = (zombiePutAccepted \/ IsExpired)
        /\ UNCHANGED <<clock, clientReadVer, clientReadGen, createdFromV0>>

\* `SQLiteDriver.update(..., if_version=0)` (sqlite_driver.py:204-209, 237-253)
\* on an absent or expired row (`_rmw` resets absent/expired row to `{}` so `item.get("_v", 0) == 0`).
ClientAUpdateIfVersionZero ==
  /\ ops < MaxOps
  /\ ~IsLive
  /\ ~FixUpdateIfVersionExists
  /\ rowExists' = TRUE
  /\ rowVal' = "A"
  /\ rowVer' = 1
  /\ rowExp' = 0
  /\ maxAssignedVer' = Max(maxAssignedVer, 1)
  /\ writeGen' = writeGen + 1
  /\ ops' = ops + 1
  /\ createdFromV0' = TRUE
  /\ UNCHANGED <<clock, clientHasRead, clientReadVer, clientReadGen,
                 abaLostUpdate, zombiePutAccepted>>

\* `SQLiteDriver.update(..., if_version=clientReadVer)` (sqlite_driver.py:204-209, 237-253)
\* on a live row (`_rmw` increments `_v` by 1).
ClientAUpdateIfVersion ==
  /\ ops < MaxOps
  /\ clientHasRead
  /\ IsLive
  /\ rowVer = clientReadVer
  /\ rowVer + 1 <= MaxVer
  /\ rowVal' = "A"
  /\ rowVer' = rowVer + 1
  /\ maxAssignedVer' = Max(maxAssignedVer, rowVer + 1)
  /\ writeGen' = writeGen + 1
  /\ clientHasRead' = FALSE
  /\ ops' = ops + 1
  /\ abaLostUpdate' = (abaLostUpdate \/ (writeGen # clientReadGen))
  /\ UNCHANGED <<clock, rowExists, rowExp, clientReadVer, clientReadGen,
                 createdFromV0, zombiePutAccepted>>

Next ==
  \/ Tick
  \/ SweepExpired
  \/ ClientAGet
  \/ ClientBPutUnconditional(FALSE)
  \/ ClientBPutUnconditional(TRUE)
  \/ ClientAPutIfVersion
  \/ ClientAUpdateIfVersionZero
  \/ ClientAUpdateIfVersion

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ clock \in 1..MaxClock
  /\ rowExists \in BOOLEAN
  /\ rowVal \in {"none", "A", "B"}
  /\ rowVer \in 0..MaxVer
  /\ rowExp \in 0..MaxClock
  /\ maxAssignedVer \in 0..MaxVer
  /\ writeGen \in 0..MaxOps
  /\ clientHasRead \in BOOLEAN
  /\ clientReadVer \in 0..MaxVer
  /\ clientReadGen \in 0..MaxOps
  /\ ops \in 0..MaxOps
  /\ abaLostUpdate \in BOOLEAN
  /\ createdFromV0 \in BOOLEAN
  /\ zombiePutAccepted \in BOOLEAN

NoABALostUpdate == ~abaLostUpdate
UpdateIfVersionRequiresExisting == ~createdFromV0
ConsistentZombieConditionals == ~zombiePutAccepted
====
